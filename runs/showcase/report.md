# SplatLab-on-Runpod study report

**Question.** GaussianImage (Zhang et al., ECCV 2024) represents an image as a sum of N anisotropic 2D Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation. Research question: under a FIXED budget of 2000 Gaussians and 1500 Adam steps (so the representation size and training compute are held constant), which training recipe (learning rates, initialisation, schedule, loss, error-guided respawning of weak Gaussians, colour activation) maximises reconstruction PSNR on natural images? You may NOT change num_gaussians or steps.

**Setup.** 30 experiments over 5 rounds, each evaluated on 4 Kodak
images (kodim01.png, kodim05.png, kodim13.png, kodim23.png) at 384 px long side; budget N=2000 Gaussians, T=1500 steps.
Planner: `glm-5.3` on Runpod Public Endpoints. Executor: Runpod Serverless queue endpoint (Runpod SDK app),
autoscaling 0→N GPU workers. Total GPU worker time 354 s across 6 distinct workers
on GeForce RTX 4090, RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb; LLM spend $0.018; wall clock 5.4 min.

**Result.** Baseline (GaussianImage-style recipe) 25.88 dB → best `lrxy005_respawn10_600` 27.78 dB
(**+1.90 dB** at identical Gaussian count and step budget).
Best recipe changes vs baseline: `{"lr_xy": 0.005, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "respawn_frac": 0.1}`.

## Held-out generalisation check
Images never seen during the search:

| recipe | kodim03.png | kodim08.png | kodim15.png | kodim19.png | mean |
|---|---|---|---|---|---|
| baseline_heldout | 32.32 | 23.02 | 30.85 | 26.50 | **28.17** |
| best_heldout(lrxy005_respawn10_600) | 34.48 | 25.02 | 33.11 | 29.42 | **30.51** |

## Findings (written by the agent from the numbers above)


- **Best configuration.** Over 5 rounds (N=2000 Gaussians, T=1500 steps), the top run `lrxy005_respawn10_600` reached a mean PSNR of 27.776 dB vs. the baseline of 25.875 dB (+1.901 dB). It uses grid init, lr_xy=0.005, lr_chol=0.02, lr_color=0.02, and respawning 10% of Gaussians every 600 steps.

- **Grid initialisation dominates.** Grid init consistently outperformed random and gradient-based init across all rounds, and became the foundation of every top-10 configuration.

- **Cholesky learning rate is the strongest single lever.** Raising lr_chol from the baseline to 0.02–0.03 was the largest early gain (27.2–27.3 dB by round 3). Raising lr_xy above 0.01 consistently hurt; halving it to 0.005 produced the final best result.

- **Gentle respawning stacks additively.** Error-guided respawning at 5–10% every 400–600 steps added small gains on top of the best learning-rate recipes. More aggressive settings (e.g., 10%/300) were roughly neutral and tended to lower SSIM.

- **Several mechanisms underperformed.** Cosine schedules, L1 losses, SSIM-augmented loss, sigmoid colour activation, larger init_scale, and image-colour init all hurt or were neutral and were dropped.

- **Held-out confirmation.** On held-out scenes, the best config scored 30.508 dB vs. 28.173 dB for the baseline held-out run, a +2.335 dB gap consistent with the tuning-set gain.

## Limitations

The search was restricted to a single budget (N=2000, T=1500); the optimal learning rates and respawn cadence may shift at other budgets, and several levers (respawn cadence finer than 400 steps, lr_xy below 0.005, init_scale between 0.5 and 1.0, lr_chol 0.03 combined with 10% respawn) were never tested on the top configuration. SSIM was not directly optimised and mildly degrades with more aggressive respawning, suggesting a PSNR/SSIM trade-off not fully explored. All conclusions rest on mean metrics over a limited set of scenes; per-scene variance was not analysed, and the held-out evaluation covers only the baseline and best configurations.

## Agent's per-round analysis
- **Round 1 plan:** This is round 1 with no prior results, so the baseline must be established alongside first explorations of the most promising mechanisms. Key uncertainties: whether error-guided respawning helps under a fixed budget, whether gradient-based initialisation beats grid, and whether SSIM-augmented loss improves PSNR. I will define a sensible default baseline and vary one or two knobs per experiment.
- **Round 2 plan:** Grid init dominates random and gradient init; respawn at 10%/300 steps matches the best PSNR but slightly lowers SSIM, suggesting it is roughly neutral-to-positive. Sigmoid colour activation and cosine+l1_ssim underperformed, so the strongest direction is refining the grid baseline with better-tuned learning rates, init_scale, and mild respawning.
- **Round 3 plan:** Grid init with lr_xy=0.01, lr_chol=0.02, lr_color=0.02 is the best recipe (27.15 dB); raising lr_chol helped while raising lr_xy hurt. Mild respawning (5%/600 or 10%/500) adds a small gain over the grid baseline, but aggressive respawning hurts SSIM. Untested: combining the best lr_chol with respawning, l1 loss, sigmoid activation, and init_scale tuning above 1.0.
- **Round 4 plan:** Higher Cholesky lr (0.02-0.03) with grid init is the strongest lever (27.2-27.3 dB), and gentle respawning (5%/600) stacks additively. lr_xy above 0.01, cosine schedules, L1 losses, and larger init_scale all hurt; sigmoid activation and image_color init gave small mixed effects. Untested: combining lr_chol 0.03 with respawning, warmup alone, respawn timing variations, and moderate init_scale reductions.
- **Round 5 plan:** Best results come from grid init with lr_chol/lr_color ~0.02-0.03 and gentle respawning (5-10% every 400-600 steps); the top run uses 10% respawn fraction every 600 steps. Untested levers include respawn cadence finer than 400, lr_xy variation below 0.01, init_scale between 0.5 and 1.0, and combining lr_chol 0.03 with 10% respawn. Schedules, warmup, sigmoid, and alternative losses have all underperformed or not been tested on the top config.

## Leaderboard
See [leaderboard.md](leaderboard.md). Progress plot: ![progress](progress.png)

Held-out reconstructions (same 2000 Gaussians): ![compare](compare.jpg)
