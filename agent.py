"""SplatLab-on-Runpod: an autonomous research agent for 2D Gaussian splatting.

Loop (each round):
  1. PLAN    - an LLM served on Runpod Public Endpoints (GLM-5.3) reads the research
               question, the search space and every result so far, then proposes K new
               experiments, each with an explicit hypothesis.
  2. RUN     - all K experiments fan out in parallel to the `run_experiment` Runpod
               Serverless endpoint (Runpod SDK app in app.py), which autoscales GPU
               workers from 0 and back to 0.
  3. ANALYSE - results go back into the history; the LLM states which hypotheses held.
After the last round the best recipe is re-tested on held-out images (generalisation
check) and the LLM writes a short paper-style report grounded in the measured numbers.

Usage:
    export RUNPOD_API_KEY=...
    rp flash deploy                 # once, deploys app.py
    python agent.py --rounds 4 --per-round 4
    python agent.py --backend local # same loop on a local GPU, no Runpod (for debugging)
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import json
import os
import random
import re
import time
from pathlib import Path

import requests

import gs2d

HERE = Path(__file__).resolve().parent
KODAK = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
LLM_URL = os.environ.get("SPLATLAB_LLM_URL", "https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1/chat/completions")
LLM_MODEL = os.environ.get("SPLATLAB_LLM_MODEL", "glm-5.3")

QUESTION = (
    "GaussianImage (Zhang et al., ECCV 2024) represents an image as a sum of N anisotropic 2D "
    "Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation. "
    "Research question: under a FIXED budget of {N} Gaussians and {T} Adam steps (so the "
    "representation size and training compute are held constant), which training recipe "
    "(learning rates, initialisation, schedule, loss, error-guided respawning of weak Gaussians, "
    "colour activation) maximises reconstruction PSNR on natural images? You may NOT change "
    "num_gaussians or steps."
)

SPACE_DOC = """Knobs (anything else is ignored; numeric values are clipped to the range):
- lr_xy [1e-4, 3e-2]: Adam lr of Gaussian means (atanh space, image spans [-1,1])
- lr_chol [1e-4, 5e-2]: Adam lr of the log-scale Cholesky factor of the precision matrix
- lr_color [1e-4, 5e-2]: Adam lr of RGB colours
- init in {random, grid, image_color, gradient}: means uniform / on a grid / uniform with colour sampled from the image / sampled proportional to image-gradient magnitude (colour from image)
- init_scale [0.25, 4.0]: multiplier on the initial Gaussian footprint (1.0 tiles the image)
- schedule in {constant, cosine, step}; warmup_steps [0, 500]
- loss in {l2, l1, l1_ssim}; ssim_weight [0, 0.9] (only for l1_ssim)
- respawn_every [0, 1000] (0 = off): every k steps move the respawn_frac weakest Gaussians onto the highest-error pixels
- respawn_frac [0, 0.3]
- color_activation in {none, sigmoid}
The metric is mean PSNR (dB) over the search images. Higher is better."""


# ----------------------------------------------------------------------------- LLM
def llm(messages, max_tokens=2500, temperature=0.6):
    key = os.environ["RUNPOD_API_KEY"]
    for attempt in range(4):
        try:
            r = requests.post(LLM_URL, headers={"Authorization": f"Bearer {key}"}, timeout=240, json={
                "model": LLM_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature})
            j = r.json()
            msg = j["choices"][0]["message"]
            return (msg.get("content") or "").strip(), float(j.get("cost") or 0.0)
        except Exception as e:  # noqa: BLE001
            print(f"  [llm] attempt {attempt + 1} failed: {e}")
            time.sleep(3 * (attempt + 1))
    return "", 0.0


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def diff_cfg(cfg):
    return {k: v for k, v in cfg.items() if gs2d.DEFAULT_CONFIG.get(k) != v and k not in ("seed",)}


def history_table(hist, limit=40):
    rows = sorted(hist, key=lambda h: -h["mean_psnr"])[:limit]
    lines = ["rank | round | name | mean PSNR | mean SSIM | changes vs baseline | hypothesis"]
    for i, h in enumerate(rows, 1):
        lines.append(f"{i} | {h['round']} | {h['name']} | {h['mean_psnr']:.3f} | {h['mean_ssim']:.4f} | "
                     f"{json.dumps(diff_cfg(h['config']))} | {h['hypothesis'][:160]}")
    return "\n".join(lines)


def propose(hist, k, budget, rnd, rounds):
    sys = ("You are an autonomous ML research scientist running controlled experiments. "
           "Reply with ONE JSON object only, no prose outside it.")
    user = f"""{QUESTION.format(**budget)}

{SPACE_DOC}

Round {rnd} of {rounds}. Results so far (sorted by PSNR):
{history_table(hist)}

Propose exactly {k} NEW experiments (do not repeat a config already tested). Mix exploitation
(refine the current best) and exploration (test an untested mechanism). Each must test one clear
hypothesis. Changing one or two knobs relative to a parent run makes the result interpretable.
Return JSON:
{{"analysis": "2-4 sentences: what the evidence so far says",
  "experiments": [{{"name": "short_snake_case", "parent": "name of run it modifies or baseline",
                   "hypothesis": "one sentence, falsifiable", "config": {{"knob": value, ...full or partial config...}}}}]}}"""
    text, cost = llm([{"role": "system", "content": sys}, {"role": "user", "content": user}])
    obj = parse_json(text) or {}
    exps = []
    seen = {json.dumps(gs2d.sanitize(h["config"]), sort_keys=True) for h in hist}
    by_name = {h["name"]: h for h in hist}
    for e in obj.get("experiments", [])[: k]:
        parent = by_name.get(e.get("parent"), {}).get("config", gs2d.DEFAULT_CONFIG)
        cfg = gs2d.sanitize({**parent, **(e.get("config") or {})})
        cfg["num_gaussians"], cfg["steps"] = budget["N"], budget["T"]
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        exps.append({"name": str(e.get("name", f"exp{len(exps)}"))[:40], "hypothesis": str(e.get("hypothesis", "")),
                     "parent": e.get("parent", "baseline"), "config": cfg})
    # fallback: random local mutations of the best config if the LLM under-delivers
    best = max(hist, key=lambda h: h["mean_psnr"])["config"] if hist else gs2d.DEFAULT_CONFIG
    while len(exps) < k:
        cfg = dict(best)
        knob = random.choice(list(gs2d.KNOB_SPACE))
        sp = gs2d.KNOB_SPACE[knob]
        cfg[knob] = random.choice(sp) if isinstance(sp[0], str) else (
            cfg[knob] * random.choice([0.5, 2.0]) if cfg[knob] else sp[1] / 4)
        cfg = gs2d.sanitize(cfg)
        cfg["num_gaussians"], cfg["steps"] = budget["N"], budget["T"]
        if json.dumps(cfg, sort_keys=True) in seen:
            continue
        seen.add(json.dumps(cfg, sort_keys=True))
        exps.append({"name": f"mutate_{knob}_{len(exps)}", "hypothesis": f"(fallback mutation of {knob})",
                     "parent": "best", "config": cfg})
    return obj.get("analysis", ""), exps, cost


def random_propose(hist, k, budget, rnd, rounds):
    """Control condition: standard random search over the same space and budget (no LLM)."""
    import math
    exps, seen = [], {json.dumps(gs2d.sanitize(h["config"]), sort_keys=True) for h in hist}
    while len(exps) < k:
        cfg = {}
        for knob, sp in gs2d.KNOB_SPACE.items():
            if isinstance(sp[0], str):
                cfg[knob] = random.choice(sp)
            elif knob.startswith("lr_"):
                cfg[knob] = math.exp(random.uniform(math.log(sp[0]), math.log(sp[1])))
            elif knob == "respawn_every":
                cfg[knob] = 0 if random.random() < 0.5 else random.randint(100, 1000)
            else:
                cfg[knob] = random.uniform(*sp)
        cfg = gs2d.sanitize(cfg)
        cfg["num_gaussians"], cfg["steps"] = budget["N"], budget["T"]
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        exps.append({"name": f"random_{rnd}_{len(exps)}", "hypothesis": "(random search)", "parent": None, "config": cfg})
    return "random search control (no LLM)", exps, 0.0


# ----------------------------------------------------------------------------- executors
class RunpodExecutor:
    def __init__(self, app="splatlab", name="run_experiment"):
        import runpod
        self.q = runpod.Queue(app=app, name=name)
        self.src = (HERE / "gs2d.py").read_text()

    def __call__(self, job):
        return self.q.remote(job={**job, "gs2d_src": self.src})


class LocalExecutor:
    def __call__(self, job):
        per = []
        for url in job["images"]:
            img = gs2d.load_image(url, max_side=job["config"].get("max_side", 384))
            r = gs2d.fit(job["config"], img, return_image=job.get("return_images", True))
            r["image"] = url.rsplit("/", 1)[-1]
            per.append(r)
        return {"id": job["id"], "mean_psnr": round(sum(p["psnr"] for p in per) / len(per), 3),
                "mean_ssim": round(sum(p["ssim"] for p in per) / len(per), 4), "per_image": per,
                "worker_seconds": round(sum(p["train_seconds"] for p in per), 2), "worker_id": "local",
                "gpu": per[0]["device"]}


def run_batch(executor, exps, images, rnd, out_dir, parallel):
    jobs = [{"id": f"r{rnd}_{i}_{e['name']}", "config": e["config"], "images": images} for i, e in enumerate(exps)]
    t0 = time.time()
    results = []
    with cf.ThreadPoolExecutor(max_workers=parallel) as pool:
        futs = {pool.submit(executor, j): (j, e) for j, e in zip(jobs, exps)}
        for f in cf.as_completed(futs):
            j, e = futs[f]
            try:
                r = f.result()
            except Exception as ex:  # noqa: BLE001
                print(f"  ✗ {e['name']}: {ex}")
                continue
            imgs_dir = out_dir / "renders" / j["id"]
            imgs_dir.mkdir(parents=True, exist_ok=True)
            for p in r["per_image"]:
                b = p.pop("recon_jpeg_b64", None)
                if b:
                    (imgs_dir / p["image"].replace(".png", ".jpg")).write_bytes(base64.b64decode(b))
            rec = {**e, "round": rnd, "id": j["id"], "mean_psnr": r["mean_psnr"], "mean_ssim": r["mean_ssim"],
                   "worker_seconds": r["worker_seconds"], "worker_id": r["worker_id"], "gpu": r["gpu"],
                   "per_image": [{k: p[k] for k in ("image", "psnr", "ssim", "train_seconds", "render_ms", "curve")}
                                 for p in r["per_image"]]}
            results.append(rec)
            print(f"  ✓ {e['name']:<34} PSNR {r['mean_psnr']:.3f}  SSIM {r['mean_ssim']:.4f}  "
                  f"[{r['gpu'].replace('NVIDIA ', '')[:28]} {r['worker_id'][:8]} {r['worker_seconds']:.1f}s]")
    return results, time.time() - t0


# ----------------------------------------------------------------------------- report
def make_figures(hist, heldout, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rounds = sorted({h["round"] for h in hist})
    best = -1
    bx, by = [], []
    for r in rounds:
        ps = [h["mean_psnr"] for h in hist if h["round"] == r]
        ax[0].scatter([r + 1] * len(ps), ps, color="tab:blue", alpha=0.6)
        best = max(best, max(ps))
        bx.append(r + 1)
        by.append(best)
    base = next((h["mean_psnr"] for h in hist if h["name"] == "baseline"), None)
    ax[0].plot(bx, by, "-o", color="tab:red", label="best so far")
    if base:
        ax[0].axhline(base, ls="--", color="gray", label="baseline (GaussianImage-style)")
    ax[0].set_xlabel("agent round")
    ax[0].set_xticks(bx)
    ax[0].set_ylabel("mean PSNR on search images (dB)")
    ax[0].set_title("Autonomous search progress")
    ax[0].legend()
    # convergence curves of baseline vs best on the first image
    b = max(hist, key=lambda h: h["mean_psnr"])
    for h, lab, c in [(next(x for x in hist if x["name"] == "baseline"), "baseline", "gray"), (b, f"best: {b['name']}", "tab:red")]:
        cv = h["per_image"][0]["curve"]
        ax[1].plot([p[0] for p in cv], [p[1] for p in cv], label=lab, color=c)
    ax[1].set_xlabel("Adam step")
    ax[1].set_ylabel(f"PSNR on {b['per_image'][0]['image']} (dB)")
    ax[1].set_title("Training curves, same Gaussian budget")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "progress.png", dpi=130)
    plt.close(fig)


def make_compare(heldout, out_dir):
    """GT | baseline | agent-best strip for each held-out image -> compare.jpg"""
    import io
    from PIL import Image, ImageDraw
    hb, hs = heldout[0], heldout[-1]
    rows = []
    for pb, ps in zip(hb["per_image"], hs["per_image"]):
        name = pb["image"]
        gt = Image.fromarray((gs2d.load_image(KODAK.format(int(name[5:7])), max_side=384) * 255).astype("uint8"))
        a = Image.open(out_dir / "renders" / hb["id"] / name.replace(".png", ".jpg")).convert("RGB")
        b = Image.open(out_dir / "renders" / hs["id"] / name.replace(".png", ".jpg")).convert("RGB")
        w, h = gt.size
        row = Image.new("RGB", (3 * w + 8, h + 22), "white")
        d = ImageDraw.Draw(row)
        for i, (im, lab) in enumerate([(gt, f"{name} ground truth"), (a, f"baseline {pb['psnr']:.2f} dB"),
                                       (b, f"agent recipe {ps['psnr']:.2f} dB")]):
            row.paste(im.resize((w, h)), (i * (w + 4), 22))
            d.text((i * (w + 4) + 4, 5), lab, fill="black")
        rows.append(row)
    W = max(r.size[0] for r in rows)
    out = Image.new("RGB", (W, sum(r.size[1] for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.size[1]
    out.save(out_dir / "compare.jpg", quality=88)


def write_report(hist, analyses, heldout, budget, out_dir, stats):
    best = max(hist, key=lambda h: h["mean_psnr"])
    base = next(h for h in hist if h["name"] == "baseline")
    lb = ["| rank | round | experiment | mean PSNR | Δ vs baseline | changes vs baseline |", "|---|---|---|---|---|---|"]
    for i, h in enumerate(sorted(hist, key=lambda h: -h["mean_psnr"]), 1):
        lb.append(f"| {i} | {h['round']} | `{h['name']}` | {h['mean_psnr']:.2f} | {h['mean_psnr'] - base['mean_psnr']:+.2f} | "
                  f"`{json.dumps(diff_cfg(h['config']))}` |")
    (out_dir / "leaderboard.md").write_text("\n".join(lb) + "\n")
    ho = ""
    if heldout:
        ho_rows = ["| recipe | " + " | ".join(p["image"] for p in heldout[0]["per_image"]) + " | mean |",
                   "|---|" + "---|" * (len(heldout[0]["per_image"]) + 1)]
        for h in heldout:
            ho_rows.append(f"| {h['name']} | " + " | ".join(f"{p['psnr']:.2f}" for p in h["per_image"]) + f" | **{h['mean_psnr']:.2f}** |")
        ho = "\n".join(ho_rows)
    facts = {
        "budget": budget, "baseline_psnr": base["mean_psnr"], "best": {k: best[k] for k in ("name", "hypothesis", "mean_psnr", "round")},
        "best_changes": diff_cfg(best["config"]), "heldout": [{"name": h["name"], "mean_psnr": h["mean_psnr"]} for h in heldout],
        "round_analyses": analyses, "leaderboard_top10": history_table(hist, 10),
    }
    text, cost = llm([
        {"role": "system", "content": "You write concise, honest ML research notes. Use only the numbers given. No hype."},
        {"role": "user", "content": "Write the 'Findings' section (markdown, <= 300 words, 3-6 bullet points plus one "
                                    "paragraph on limitations) of an automated study. Facts as JSON:\n" + json.dumps(facts, indent=1)}],
        max_tokens=1500, temperature=0.3)
    stats["llm_cost_usd"] += cost
    md = f"""# SplatLab-on-Runpod study report

**Question.** {QUESTION.format(**budget)}

**Setup.** {len(hist)} experiments over {max(h['round'] for h in hist) + 1} rounds, each evaluated on {len(base['per_image'])} Kodak
images ({', '.join(p['image'] for p in base['per_image'])}) at 384 px long side; budget N={budget['N']} Gaussians, T={budget['T']} steps.
Planner: `{LLM_MODEL}` on Runpod Public Endpoints. Executor: Runpod Serverless queue endpoint (Runpod SDK app),
autoscaling 0→N GPU workers. Total GPU worker time {stats['gpu_seconds']:.0f} s across {len(stats['workers'])} distinct workers
on {', '.join(sorted(stats['gpus']))}; LLM spend ${stats['llm_cost_usd']:.3f}; wall clock {stats['wall_seconds'] / 60:.1f} min.

**Result.** Baseline (GaussianImage-style recipe) {base['mean_psnr']:.2f} dB → best `{best['name']}` {best['mean_psnr']:.2f} dB
(**{best['mean_psnr'] - base['mean_psnr']:+.2f} dB** at identical Gaussian count and step budget).
Best recipe changes vs baseline: `{json.dumps(diff_cfg(best['config']))}`.

## Held-out generalisation check
Images never seen during the search:

{ho}

## Findings (written by the agent from the numbers above)
{text}

## Agent's per-round analysis
""" + "\n".join(f"- **Round {i + 1} plan:** {a}" for i, a in enumerate(analyses) if a) + f"""

## Leaderboard
See [leaderboard.md](leaderboard.md). Progress plot: ![progress](progress.png)\n\nHeld-out reconstructions (same 2000 Gaussians): ![compare](compare.jpg)
"""
    (out_dir / "report.md").write_text(md)
    return md


def make_gallery(hist, heldout, out_dir, images):
    best = max(hist, key=lambda h: h["mean_psnr"])
    base = next(h for h in hist if h["name"] == "baseline")
    rows = []
    for rec_list, label in ((heldout, "held-out"),):
        if not rec_list:
            continue
        hb = next((h for h in rec_list if h["name"].startswith("baseline")), None)
        hs = next((h for h in rec_list if h["name"].startswith("best")), None)
        for i, p in enumerate(hs["per_image"] if hs else []):
            rows.append((p["image"], hb["per_image"][i]["psnr"], p["psnr"], hb["id"], hs["id"], label))
    for i, p in enumerate(best["per_image"]):
        rows.append((p["image"], base["per_image"][i]["psnr"], p["psnr"], base["id"], best["id"], "search"))
    html = ["<html><head><meta charset='utf-8'><title>SplatLab-on-Runpod</title><style>body{font-family:sans-serif;margin:24px}"
            "img{width:32%;margin:2px}td{vertical-align:top}</style></head><body>",
            f"<h2>Ground truth | baseline | agent's best recipe ({best['name']})</h2>"]
    for img, pb, ps, bid, sid, label in rows:
        url = images.get(img, KODAK.format(int(img[5:7])))
        html.append(f"<p><b>{img}</b> ({label}): baseline {pb:.2f} dB → best {ps:.2f} dB ({ps - pb:+.2f})</p>"
                    f"<img src='{url}'><img src='renders/{bid}/{img.replace('.png', '.jpg')}'>"
                    f"<img src='renders/{sid}/{img.replace('.png', '.jpg')}'>")
    html.append("</body></html>")
    (out_dir / "gallery.html").write_text("\n".join(html))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per-round", type=int, default=4)
    ap.add_argument("--gaussians", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--search-images", default="1,5,13,23")
    ap.add_argument("--heldout-images", default="3,8,15,19")
    ap.add_argument("--backend", choices=["runpod", "local"], default="runpod")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planner", choices=["llm", "random"], default="llm",
                    help="llm = GLM-5.3 research agent; random = random-search control at the same budget")
    a = ap.parse_args()
    random.seed(a.seed)

    budget = {"N": a.gaussians, "T": a.steps}
    search = [KODAK.format(int(i)) for i in a.search_images.split(",")]
    held = [KODAK.format(int(i)) for i in a.heldout_images.split(",")]
    out_dir = Path(a.out or HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = RunpodExecutor() if a.backend == "runpod" else LocalExecutor()
    stats = {"gpu_seconds": 0.0, "workers": set(), "gpus": set(), "llm_cost_usd": 0.0, "wall_seconds": 0.0}
    t_start = time.time()
    hist, analyses = [], []
    plan = propose if a.planner == "llm" else random_propose

    def absorb(res):
        for r in res:
            stats["gpu_seconds"] += r["worker_seconds"]
            stats["workers"].add(r["worker_id"])
            stats["gpus"].add(r["gpu"].replace("NVIDIA ", ""))

    print(f"== SplatLab-on-Runpod | backend={a.backend} | N={a.gaussians} T={a.steps} | out={out_dir}")
    for rnd in range(a.rounds):
        if rnd == 0:
            base = gs2d.sanitize({"num_gaussians": a.gaussians, "steps": a.steps})
            seed_exps = [{"name": "baseline", "hypothesis": "GaussianImage-style default recipe (reference point).",
                          "parent": None, "config": base}]
            analysis, more, cost = plan([], a.per_round - 1, budget, rnd + 1, a.rounds) if a.per_round > 1 else ("", [], 0)
            exps = seed_exps + more
        else:
            analysis, exps, cost = plan(hist, a.per_round, budget, rnd + 1, a.rounds)
        stats["llm_cost_usd"] += cost
        analyses.append(analysis)
        print(f"\n-- round {rnd + 1}/{a.rounds} plan: {analysis[:300]}")
        for e in exps:
            print(f"   · {e['name']}: {e['hypothesis'][:110]}")
        res, dt = run_batch(ex, exps, search, rnd, out_dir, a.parallel)
        absorb(res)
        hist += res
        b = max(hist, key=lambda h: h["mean_psnr"])
        print(f"   round wall {dt:.1f}s | best so far {b['name']} {b['mean_psnr']:.3f} dB")
        (out_dir / "history.json").write_text(json.dumps(hist, indent=1))

    # held-out check: baseline vs best (fresh seeds, unseen images)
    best = max(hist, key=lambda h: h["mean_psnr"])
    base = next(h for h in hist if h["name"] == "baseline")
    print("\n-- held-out generalisation check")
    ho_exps = [{"name": "baseline_heldout", "hypothesis": "", "parent": None, "config": {**base["config"], "seed": 1}},
               {"name": f"best_heldout({best['name']})", "hypothesis": "", "parent": best["name"], "config": {**best["config"], "seed": 1}}]
    heldout, _ = run_batch(ex, ho_exps, held, a.rounds, out_dir, a.parallel)
    absorb(heldout)
    heldout.sort(key=lambda h: 0 if h["name"].startswith("baseline") else 1)
    stats["wall_seconds"] = time.time() - t_start
    make_figures(hist, heldout, out_dir)
    write_report(hist, analyses, heldout, budget, out_dir, stats)
    make_gallery(hist, heldout, out_dir, {})
    make_compare(heldout, out_dir)
    (out_dir / "heldout.json").write_text(json.dumps(heldout, indent=1))
    (out_dir / "stats.json").write_text(json.dumps({**stats, "workers": sorted(stats["workers"]), "gpus": sorted(stats["gpus"])}, indent=1))
    print(f"\n== done in {stats['wall_seconds'] / 60:.1f} min | GPU {stats['gpu_seconds']:.0f}s on {len(stats['workers'])} workers"
          f" | LLM ${stats['llm_cost_usd']:.3f}\n   report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
