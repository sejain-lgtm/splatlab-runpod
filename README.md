# SplatLab-on-Runpod: an autonomous research agent for Gaussian splatting, from paper to endpoint

An LLM research agent that runs real controlled ML experiments on Runpod. The question it studies:
**with the number of 2D Gaussians and training steps held fixed, how far can an agent push image
reconstruction quality just by finding a better training recipe?**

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
```

## How Runpod is used
| Piece | Runpod product |
|---|---|
| GPU experiment runner (`app.py`) | **Runpod SDK app** (`runpod.App`, `@app.queue`) deployed with `rp flash deploy` as a **Serverless queue endpoint**. It autoscales `workers=(0, 6)` across several GPU pools and scales to zero after 90 s idle. |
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

What the agent learned, condensed from its report:
- Grid initialisation beat random, gradient-weighted and image-colour initialisation, and every top-10 run used it.
- The covariance (Cholesky) learning rate was the biggest single lever. Higher position learning rates hurt, and halving lr_xy gave the final gain.
- Gentle error-guided respawning (5-10% every 400-600 steps) adds on top of good learning rates. Aggressive respawning lowers SSIM.
- Cosine schedules, L1 / L1+SSIM losses, sigmoid colour and larger initial footprints did not help at this budget.

## Build and run
```bash
git clone https://github.com/sejain-lgtm/splatlab-runpod && cd splatlab-runpod
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export RUNPOD_API_KEY=...            # Runpod API key (needs GraphQL access for `rp flash`)

rp flash dev app.py --once           # optional: smoke-test the GPU function on Runpod
rp flash deploy                      # deploy the autoscaling Serverless endpoint (app "splatlab")
python agent.py --rounds 5 --per-round 6 --out runs/my_study
open runs/my_study/report.md runs/my_study/gallery.html
```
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
- `app.py`: the Runpod SDK app, i.e. the Serverless GPU endpoint.
- `agent.py`: the autonomous research loop (plan, fan out, analyse, held-out check, report).

## Honest notes
- All code here was written during the hackathon. The SplatLab paper is prior work by the author. The code is a
  new, minimal, Runpod-native reimplementation of the idea, not the paper's code release.
- Images are Kodak (downsampled to 384 px long side). PSNR is not comparable to GaussianImage's full-resolution
  CUDA numbers. The comparison that matters is baseline vs agent recipe at an identical budget, inside this codebase.
- The search optimises on 4 images. The winning recipe is then re-run with a new seed on 4 unseen images to check that it generalises.

## Team
- Seemandhar Jain (sejain@ucsd.edu), PhD student, UC San Diego

License: MIT.
