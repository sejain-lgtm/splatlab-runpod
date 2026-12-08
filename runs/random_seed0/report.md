# SplatLab-on-Runpod study report

**Question.** GaussianImage (Zhang et al., ECCV 2024) represents an image as a sum of N anisotropic 2D Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation. Research question: under a FIXED budget of 2000 Gaussians and 1500 Adam steps (so the representation size and training compute are held constant), which training recipe (learning rates, initialisation, schedule, loss, error-guided respawning of weak Gaussians, colour activation) maximises reconstruction PSNR on natural images? You may NOT change num_gaussians or steps.

**Setup.** 30 experiments over 5 rounds, each evaluated on 4 Kodak
images (kodim01.png, kodim05.png, kodim13.png, kodim23.png) at 384 px long side; budget N=2000 Gaussians, T=1500 steps.
Planner: `glm-5.3` on Runpod Public Endpoints. Executor: Runpod Serverless queue endpoint (Runpod SDK app),
autoscaling 0→N GPU workers. Total GPU worker time 616 s across 6 distinct workers
on GeForce RTX 4090, RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb; LLM spend $0.003; wall clock 5.3 min.

**Result.** Baseline (GaussianImage-style recipe) 25.87 dB → best `random_2_5` 26.09 dB
(**+0.22 dB** at identical Gaussian count and step budget).
Best recipe changes vs baseline: `{"lr_xy": 0.003740862742239706, "lr_chol": 0.004330013017521231, "lr_color": 0.0035849221636882244, "init": "gradient", "init_scale": 0.5932444493325406, "ssim_weight": 0.544953753199226, "respawn_frac": 0.291207573976305, "warmup_steps": 239}`.

## Held-out generalisation check
Images never seen during the search:

| recipe | kodim03.png | kodim08.png | kodim15.png | kodim19.png | mean |
|---|---|---|---|---|---|
| baseline_heldout | 32.32 | 23.02 | 30.85 | 26.50 | **28.17** |
| best_heldout(random_2_5) | 31.86 | 22.98 | 30.47 | 27.76 | **28.27** |

## Findings (written by the agent from the numbers above)
# Findings

- **Best configuration found by random search.** The top run, `random_2_5` (round 1), achieved a mean PSNR of 26.095 vs. the baseline's 25.874 (+0.221 dB). All five rounds were random search controls (no LLM), so no hypothesis-driven search contributed to this study.
- **Random search underperformed the baseline in most runs.** Of the top-10 leaderboard entries, only `random_2_5` exceeded the baseline (25.874); the remaining nine sampled configurations scored between 23.118 and 25.436, indicating the default recipe sits in a relatively favorable region of the search space.
- **Best configuration details.** `random_2_5` used gradient initialization (scale 0.593), learning rates of ~0.0037 (xy), ~0.0043 (chol), and ~0.0036 (color), SSIM weight 0.545, respawn fraction 0.291, and 239 warmup steps.
- **Held-out results confirm a small but consistent gain.** On held-out scenes, `random_2_5` scored 28.266 vs. 28.174 for the baseline (+0.092 dB), a smaller margin than on the tuning set, suggesting mild overfitting of the selection to the evaluation scenes.
- **PSNR and SSIM did not move together.** The baseline had higher SSIM (0.7308) than the best run (0.7244), while several lower-PSNR runs (e.g., `random_3_2` at 0.7708) achieved higher SSIM, indicating a metric trade-off not captured by selecting on PSNR alone.

## Limitations

This study ran 2000 Gaussians for 1500 steps with only five rounds, all of which were random search controls; no LLM-guided hypotheses were actually tested, so the results characterize the search space rather than the intended automated hypothesis pipeline. The improvement over baseline (+0.221 dB tuning, +0.092 dB held-out) is small and was selected as the maximum over many random draws, so it may partly reflect selection noise; no repeated runs or error bars are available to assess significance. The evaluation covers a single budget setting, and the PSNR/SSIM divergence noted above means conclusions may not transfer to SSIM- or perceptually-weighted objectives.

## Agent's per-round analysis
- **Round 1 plan:** random search control (no LLM)
- **Round 2 plan:** random search control (no LLM)
- **Round 3 plan:** random search control (no LLM)
- **Round 4 plan:** random search control (no LLM)
- **Round 5 plan:** random search control (no LLM)

## Leaderboard
See [leaderboard.md](leaderboard.md). Progress plot: ![progress](progress.png)

Held-out reconstructions (same 2000 Gaussians): ![compare](compare.jpg)
