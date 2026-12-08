# SplatLab-on-Runpod: an autonomous research agent for Gaussian splatting, from paper to endpoint

An LLM research agent that runs real controlled ML experiments on Runpod. It turns a paper into an endpoint in two steps:

1. **Research.** The agent studies a paper's method on Runpod Serverless GPUs. Each round it states hypotheses, runs 6
   experiments in parallel, reads the results and plans the next round. The question here: **with the number of 2D Gaussians
   and training steps held fixed, how far can the agent push image quality just by finding a better training recipe?**
2. **Serve.** The recipe it discovers is served as an `encode` endpoint on Runpod. You send any image and get back its compact
   Gaussian representation (about 29 KB for 2000 Gaussians), which a short pure-numpy decoder renders on any CPU.

![training: ground truth | GaussianImage-style baseline | agent-discovered recipe](docs/training.gif)

*Same 2000 Gaussians, same 1500 steps, on a held-out image. Only the training recipe differs, and the agent found it on its own.*

- **Paper it builds on:** *SplatLab: Autonomous Scientific Discovery for 3DGS Research* (Jain et al., NeurIPS 2026),
  our paper on agents that run Gaussian-splatting research end to end. This project packages the SplatLab loop
  as a lightweight, Runpod-native system anyone can run in minutes.
- **Paper it experiments on:** *GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting*
  (Zhang et al., ECCV 2024). `gs2d.py` is a from-scratch, pure-PyTorch reproduction of its representation:
  N anisotropic 2D Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation.
  We wrote our own sparse windowed rasterizer, so no CUDA extension is needed.

```
          ┌───────────────────────── agent.py (laptop) ─────────────────────────┐
          │  PLAN: GLM-5.3 on Runpod Public Endpoint ── proposes K hypotheses    │
          │        + configs, given every result so far                         │
          │  RUN:  K jobs fan out in parallel ──────────────┐                    │
          │  ANALYSE: results → history → next round       │                    │
          │  FINISH: held-out check, report, plots, gallery │                    │
          └─────────────────────────────────────────────────┼────────────────────┘
                                                            ▼
             Runpod Serverless queue endpoint `run_experiment` (Runpod SDK app, app.py)
             autoscaling 0 → 6 GPU workers (RTX 4090 / A-series 24 GB / Ada 48 GB / RTX PRO 6000),
             each fits a 2D Gaussian image representation (gs2d.py) and returns metrics + renders,
             then scales back to 0 (no idle cost)
                                                            │ best recipe (gs2d.AGENT_RECIPE)
                                                            ▼
             Runpod Serverless queue endpoint `encode` (same app): image in →
             PSNR/SSIM + reconstruction + compact .npz of Gaussians out; `gs2d.decode()` renders it on CPU
```

## How Runpod is used
| Piece | Runpod product |
|---|---|
| GPU experiment runner (`app.py`) | **Runpod SDK app** (`runpod.App`, `@app.queue`) deployed with `rp flash deploy` as a **Serverless queue endpoint**. It autoscales `workers=(0, 6)` across several GPU pools and scales to zero after 90 s idle. |
| User-facing endpoint (`app.py: encode`) | A second `@app.queue` endpoint in the same app, deployed by the same `rp flash deploy`. It serves the agent's discovered recipe as an image-to-Gaussians encoder, with `workers=(0, 3)`. Client: `encode.py`. |
| Parallel fan-out | `runpod.Queue(app="splatlab", name="run_experiment").remote(job=...)`, called from a thread pool. Each agent round's K experiments run on K workers at once. |
| Research planner + report writer | **Runpod Public Endpoint** `glm-5.3` (OpenAI-compatible API). It costs fractions of a cent per round, and its cost is logged in `stats.json`. |
| Dev loop | `rp flash dev app.py --once` runs the same function on real Runpod GPUs before deploying. |

No servers are managed and nothing stays running. A full 5-round, 30-experiment study runs end to end on Runpod GPUs in about 5 minutes for well under a dollar.

## Results (the committed run in [`runs/showcase/`](runs/showcase))
One command, `python agent.py --rounds 5 --per-round 6`, produced everything below with no human in the loop:

| | value |
|---|---|
| Experiments run | 30 (5 agent rounds × 6 parallel GPU jobs) + held-out check |
| Wall clock | **5.4 min** |
| Runpod GPU workers used | 6 distinct workers (RTX 4090 + RTX PRO 6000 Blackwell MIG), autoscaled from 0 |
| GPU worker time | 354 s |
| LLM planner cost (GLM-5.3, Runpod Public Endpoint) | **$0.018** |
| Search images (Kodak 01/05/13/23), baseline → agent recipe | 25.88 → **27.78 dB (+1.90 dB)** |
| **Held-out images** (Kodak 03/08/15/19, new seed), baseline → agent recipe | 28.17 → **30.51 dB (+2.34 dB)** |

All numbers are at an identical budget: 2000 Gaussians and 1500 Adam steps. The agent's recipe, found without any human tuning,
is grid initialisation, lr_xy 0.005, Cholesky/colour lr 0.02, and error-guided respawning of the weakest 10% of Gaussians
every 600 steps. The agent's own findings and the reasoning behind each round are in [`runs/showcase/report.md`](runs/showcase/report.md).
Every experiment is listed in [`leaderboard.md`](runs/showcase/leaderboard.md).

![search progress](runs/showcase/progress.png)

Held-out images the agent never saw (ground truth | GaussianImage-style baseline | agent's recipe, same 2000 Gaussians):

![held-out comparison](runs/showcase/compare.jpg)

### Does the agent actually help? The control experiment
A recipe search can look good just because the baseline is weak. So we ran the standard control: **random search over
the same knob space, with the same budget of 30 experiments on the same images and the same held-out check**
(`python agent.py --planner random`). We also repeated the agent with a different seed to check that its result reproduces.

| run | planner | experiments | best search PSNR | held-out baseline → best | LLM cost | wall clock |
|---|---|---|---|---|---|---|
| `showcase` | LLM agent (GLM-5.3) | 30 | 27.78 | 28.17 → 30.51 (+2.34) | $0.018 | 5.4 min |
| `agent_seed1` | LLM agent (GLM-5.3) | 30 | 27.80 | 28.17 → 30.79 (+2.62) | $0.020 | 9.0 min |
| `random_seed0` | random search | 30 | 26.09 | 28.17 → 28.27 (+0.09) | $0.003 | 5.3 min |
| `random_seed1` | random search | 30 | 25.88 | 28.17 → 28.17 (+0.00) | $0.003 | 5.4 min |

![agent vs random](docs/agent_vs_random.png)

Both agent runs reach about 27.8 dB and improve held-out PSNR by +2.3 to +2.6 dB. Random search with the same budget gets at
most +0.09 dB on held-out images. Most random configurations combine settings that each hurt (for example a high position
learning rate with an L1 loss and sigmoid colour). The agent changes one or two knobs at a time from its best run and drops
mechanisms that failed, so it reaches the good part of the space within the first 2 rounds. The two agent runs converge
on the same core recipe: grid initialisation, lr_xy 0.005, a higher covariance/colour learning rate, and error-guided
respawning. The second run also found that an L1+SSIM loss with weight 0.3 helps once respawning is on (held-out SSIM
0.81 → 0.89). Caveat: 2 seeds per arm is a small sample, and random search would do better with a much larger budget.

What the agent learned, condensed from its showcase report:
- Grid initialisation beat random, gradient-weighted and image-colour initialisation, and every top-10 run used it.
- The covariance (Cholesky) learning rate was the biggest single lever. Higher position learning rates hurt, and halving lr_xy gave the final gain.
- Gentle error-guided respawning (5-10% every 400-600 steps) adds on top of good learning rates. Aggressive respawning lowers SSIM.
- Cosine schedules, L1 / L1+SSIM losses, sigmoid colour and larger initial footprints did not help at this budget.

## Build and run
```bash
git clone https://github.com/sejain-lgtm/splatlab-runpod && cd splatlab-runpod
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-client.txt   # light: runpod, numpy, pillow, requests, matplotlib (no torch needed locally)
export RUNPOD_API_KEY=...            # Runpod API key with GraphQL read/write access (needed by `rp flash`)

rp flash deploy                      # deploys both endpoints (run_experiment, encode) in app "splatlab", ~30 s

# 1) use the served recipe: encode any image (URL or local file) into 2000 Gaussians
python encode.py https://r0k.us/graphics/kodak/kodak/kodim19.png
#   kodim19: 256x384, 2000 Gaussians, recipe=agent
#     GPU fit 4.96s on NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb (round trip 23.0s, cold start)
#     PSNR 29.616 dB, SSIM 0.8376
#     compact file 28.9 KB (2.40 bits/pixel), decoded locally on CPU: 29.61 dB

# 2) run your own autonomous study (about 5 minutes, well under $1)
python agent.py --rounds 5 --per-round 6 --out runs/my_study
open runs/my_study/report.md runs/my_study/gallery.html

# 3) the control: random search with the same budget (no LLM)
python agent.py --planner random --rounds 5 --per-round 6 --out runs/my_random
```
`rp flash dev app.py --once` runs a one-off smoke test of the GPU function on Runpod without deploying anything.
Requirements on the Runpod side come from the Runpod SDK app definition itself (`dependencies=[...]` in `app.py`).
Useful flags: `--gaussians 2000 --steps 1500` (the fixed budget), `--search-images 1,5,13,23`,
`--heldout-images 3,8,15,19` (Kodak indices), `--parallel 8`, `--backend local` (runs the same loop on a local GPU
for debugging). Set `SPLATLAB_MAX_WORKERS` before deploying to change the autoscaling ceiling.
Clean up with `rp flash undeploy --app splatlab` (it scales to zero anyway).

Each study writes these outputs:
- `report.md`: setup, result, held-out table, the agent's findings and its per-round reasoning.
- `leaderboard.md`: every experiment, ranked.
- `progress.png`: best-so-far PSNR per round, plus training curves.
- `gallery.html`: ground truth vs baseline vs best reconstructions.
- `history.json`, `heldout.json`, `stats.json` (GPU seconds, workers, GPU types, LLM cost) and `renders/`.

## Files
- `gs2d.py`: GaussianImage-style 2D Gaussian splatting in pure PyTorch. It has a sparse windowed rasterizer, four
  initialisations, LR schedules, L2/L1/L1+SSIM losses, error-guided respawning of weak Gaussians, and the search space with sanitisation.
- `app.py`: the Runpod SDK app with two Serverless GPU endpoints, `run_experiment` (for the agent) and `encode` (for users).
- `agent.py`: the autonomous research loop (plan, fan out, analyse, held-out check, report). `--planner random` gives the control.
- `encode.py`: client for the `encode` endpoint. It saves the `.npz` Gaussians, the GPU render and a CPU re-decode.
- `make_gif.py`: makes the training animation at the top of this README.

## Honest notes
- All code here was written during the hackathon. The SplatLab paper is prior work by the author. The code is a
  new, minimal, Runpod-native reimplementation of the idea, not the paper's code release.
- Images are Kodak (downsampled to 384 px long side). PSNR is not comparable to GaussianImage's full-resolution
  CUDA numbers. The comparison that matters is baseline vs agent recipe at an identical budget, inside this codebase.
- The search optimises on 4 images. The winning recipe is then re-run with a new seed on 4 unseen images to check that it generalises.

## Team
- Seemandhar Jain (sejain@ucsd.edu), PhD student, UC San Diego

License: MIT.
