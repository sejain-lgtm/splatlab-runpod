"""Agent vs random-search control at the same budget: best-so-far PSNR vs experiments run.
    python compare_planners.py runs/showcase runs/agent_seed1 runs/random_seed0 runs/random_seed1"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    rows, fig = [], plt.figure(figsize=(6.4, 4))
    for d in map(Path, sys.argv[1:]):
        h = json.loads((d / "history.json").read_text())
        h.sort(key=lambda r: (r["round"], r["id"]))
        best, xs, ys = -1, [], []
        for i, r in enumerate(h, 1):
            best = max(best, r["mean_psnr"])
            xs.append(i)
            ys.append(best)
        ho = json.loads((d / "heldout.json").read_text()) if (d / "heldout.json").exists() else []
        hb = next((x["mean_psnr"] for x in ho if x["name"].startswith("baseline")), float("nan"))
        hs = next((x["mean_psnr"] for x in ho if x["name"].startswith("best")), float("nan"))
        st = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
        is_rand = any(r["name"].startswith("random_") for r in h)
        plt.plot(xs, ys, ("--" if is_rand else "-"), color=("gray" if is_rand else "tab:red"), alpha=0.9,
                 label=f"{'random search' if is_rand else 'LLM agent'} ({d.name})")
        rows.append((d.name, "random search" if is_rand else "LLM agent (GLM-5.3)", len(h), ys[-1], hb, hs,
                     st.get("llm_cost_usd", 0.0), st.get("wall_seconds", 0) / 60))
    plt.axhline(25.875, color="k", lw=0.8, ls=":", label="baseline recipe")
    plt.xlabel("experiments run (same 2000-Gaussian / 1500-step budget each)")
    plt.ylabel("best mean PSNR so far (dB)")
    plt.title("LLM research agent vs random search")
    plt.legend(fontsize=8)
    plt.tight_layout()
    Path("docs").mkdir(exist_ok=True)
    plt.savefig("docs/agent_vs_random.png", dpi=130)
    print("| run | planner | experiments | best search PSNR | held-out baseline → best | LLM cost | wall clock |")
    print("|---|---|---|---|---|---|---|")
    for n, p, k, b, hb, hs, c, w in rows:
        print(f"| `{n}` | {p} | {k} | {b:.2f} | {hb:.2f} → {hs:.2f} ({hs - hb:+.2f}) | ${c:.3f} | {w:.1f} min |")


if __name__ == "__main__":
    main()
