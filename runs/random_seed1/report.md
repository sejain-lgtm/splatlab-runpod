# SplatLab-on-Runpod study report

**Question.** GaussianImage (Zhang et al., ECCV 2024) represents an image as a sum of N anisotropic 2D Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation. Research question: under a FIXED budget of 2000 Gaussians and 1500 Adam steps (so the representation size and training compute are held constant), which training recipe (learning rates, initialisation, schedule, loss, error-guided respawning of weak Gaussians, colour activation) maximises reconstruction PSNR on natural images? You may NOT change num_gaussians or steps.

**Setup.** 30 experiments over 5 rounds, each evaluated on 4 Kodak
images (kodim01.png, kodim05.png, kodim13.png, kodim23.png) at 384 px long side; budget N=2000 Gaussians, T=1500 steps.
Planner: `glm-5.3` on Runpod Public Endpoints. Executor: Runpod Serverless queue endpoint (Runpod SDK app),
autoscaling 0→N GPU workers. Total GPU worker time 617 s across 6 distinct workers
on GeForce RTX 4090, RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb; LLM spend $0.003; wall clock 5.4 min.

**Result.** Baseline (GaussianImage-style recipe) 25.88 dB → best `baseline` 25.88 dB
(**+0.00 dB** at identical Gaussian count and step budget).
Best recipe changes vs baseline: `{}`.

## Held-out generalisation check
Images never seen during the search:

| recipe | kodim03.png | kodim08.png | kodim15.png | kodim19.png | mean |
|---|---|---|---|---|---|
| baseline_heldout | 32.32 | 23.02 | 30.85 | 26.50 | **28.17** |
| best_heldout(baseline) | 32.32 | 23.02 | 30.85 | 26.50 | **28.17** |

## Findings (written by the agent from the numbers above)
# Findings

- **The baseline was not beaten.** Across 5 rounds of random search (N=2000, T=1500), no configuration surpassed the GaussianImage-style default recipe, which remains the top entry at 25.876 PSNR (SSIM 0.7309).

- **Random search degraded performance.** The best random configuration (random_1_0, 25.303 PSNR) trails the baseline by 0.573 dB; the worst top-10 entry (random_4_0, 22.459 PSNR) trails by 3.417 dB. All 9 random entries in the top 10 underperform the baseline.

- **SSIM did not compensate.** Only one random entry (random_2_0, SSIM 0.7325) marginally exceeded the baseline's SSIM (0.7309), and it did so at a 1.073 dB PSNR cost. No configuration improved both metrics.

- **Heldout results confirm the baseline.** The baseline achieved 28.172 PSNR on heldout scenes; the best candidate (identical to baseline) achieved 28.173. The 0.001 dB gap is within noise, indicating no overfitting to the evaluation scenes but also no generalization gain.

- **No LLM-driven search occurred.** All 5 rounds ran as random search controls (no LLM), so this study provides only a random-search baseline for the search budget, not a test of LLM-guided optimization.

## Limitations

This study is best interpreted as a negative control. The search was exclusively random, so the failure to beat the baseline does not establish that the hyperparameter space lacks improvements—only that undirected sampling of 9 configurations per round did not find them. The search space is large (12+ hyperparameters including learning rates, initialization, schedules, loss weights, and respawn settings), and random sampling is unlikely to land near the carefully tuned default recipe. Additionally, the top-10 leaderboard reflects only 5 rounds of evaluation; per-round sample counts are small, and PSNR variance across random seeds is unquantified, so differences below roughly 0.5 dB between random entries may not be meaningful. Heldout evaluation covered only the baseline configuration, leaving generalization of other candidates untested. Future runs should include LLM-guided proposals and local search around the baseline to determine whether the default recipe is a local optimum or simply a strong prior that random search cannot improve upon.

## Agent's per-round analysis
- **Round 1 plan:** random search control (no LLM)
- **Round 2 plan:** random search control (no LLM)
- **Round 3 plan:** random search control (no LLM)
- **Round 4 plan:** random search control (no LLM)
- **Round 5 plan:** random search control (no LLM)

## Leaderboard
See [leaderboard.md](leaderboard.md). Progress plot: ![progress](progress.png)

Held-out reconstructions (same 2000 Gaussians): ![compare](compare.jpg)
