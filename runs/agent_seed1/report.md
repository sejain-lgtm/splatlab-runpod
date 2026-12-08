# SplatLab-on-Runpod study report

**Question.** GaussianImage (Zhang et al., ECCV 2024) represents an image as a sum of N anisotropic 2D Gaussians (mean, Cholesky covariance, RGB colour) blended by accumulated summation. Research question: under a FIXED budget of 2000 Gaussians and 1500 Adam steps (so the representation size and training compute are held constant), which training recipe (learning rates, initialisation, schedule, loss, error-guided respawning of weak Gaussians, colour activation) maximises reconstruction PSNR on natural images? You may NOT change num_gaussians or steps.

**Setup.** 30 experiments over 5 rounds, each evaluated on 4 Kodak
images (kodim01.png, kodim05.png, kodim13.png, kodim23.png) at 384 px long side; budget N=2000 Gaussians, T=1500 steps.
Planner: `glm-5.3` on Runpod Public Endpoints. Executor: Runpod Serverless queue endpoint (Runpod SDK app),
autoscaling 0→N GPU workers. Total GPU worker time 520 s across 6 distinct workers
on GeForce RTX 4090, RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb; LLM spend $0.020; wall clock 9.0 min.

**Result.** Baseline (GaussianImage-style recipe) 25.87 dB → best `respawn_l1_ssim` 27.80 dB
(**+1.92 dB** at identical Gaussian count and step budget).
Best recipe changes vs baseline: `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}`.

## Held-out generalisation check
Images never seen during the search:

| recipe | kodim03.png | kodim08.png | kodim15.png | kodim19.png | mean |
|---|---|---|---|---|---|
| baseline_heldout | 32.32 | 23.02 | 30.85 | 26.50 | **28.17** |
| best_heldout(respawn_l1_ssim) | 34.61 | 25.13 | 33.10 | 30.33 | **30.79** |

## Findings (written by the agent from the numbers above)
# Findings

- **Best configuration**: `respawn_l1_ssim` (round 2) achieves mean PSNR 27.796 vs. baseline 25.873 (+1.92 dB), using grid init, l1 + SSIM loss (weight 0.3), error-guided respawning every 150 steps (frac 0.15), lr_xy 0.005, lr_chol 0.01, lr_color 0.01, with N=2000 Gaussians and T=1500 steps.
- **Respawning is the dominant mechanism**: error-guided respawning alone gave +0.88 dB over the grid baseline; cadence 150 beats 100 and 500, and frac 0.15 beats 0.10/0.20/0.25/0.30, indicating a sweet spot in capacity reallocation.
- **A small SSIM term helps PSNR**: adding SSIM (weight 0.3) to l1 on top of respawning yielded the top result. Weight 0.2 was worse than 0.3, and 0.45 improved SSIM (0.8223) but slightly hurt PSNR, suggesting a peak near 0.3–0.4.
- **Negative results**: gradient init alone hurt; cosine schedule hurt; sigmoid colour models improved SSIM but hurt PSNR; higher lr_xy and smaller init_scale hurt.
- **Leaderboard is tight**: ranks 1–10 span 27.691–27.796 dB; variants (image_color init, respawn frac 0.20, lr_color 0.02, respawn every 125, warmup 100/200) cluster within ~0.1 dB of the best, so these knobs are near-saturated at this budget.
- **Held-out confirmation**: on held-out data, the best recipe reaches 30.794 PSNR vs. 28.171 for the baseline held-out run (+2.62 dB), indicating the gains generalize rather than reflect selection noise.

## Limitations

All results are at a single budget (N=2000, T=1500) on one scene set, so interactions with larger budgets or longer schedules are untested. The top-10 spread of ~0.1 dB is small relative to run-to-run variance, which we did not quantify; some ranking differences (e.g., warmup variants, frac 0.20) may not be statistically meaningful. Several levers remain unexplored, including SSIM weights in 0.35–0.4, respawn cadences between 100–150, lr_color tuning, and interactions between respawning and sigmoid colour models or cosine schedules. Held-out evaluation covers only the baseline and best recipe, not the full leaderboard, so the generalization of mid-ranked variants is unknown.

## Agent's per-round analysis
- **Round 1 plan:** No results have been reported yet, so this is the first exploration round. I will establish a strong baseline informed by GaussianImage defaults (grid init, l1 loss) and probe the highest-leverage knobs: initialisation strategy, learning-rate balance, loss composition, and error-guided respawning. Each experiment isolates one or two knobs so effects are interpretable.
- **Round 2 plan:** Error-guided respawning is the clear winner (+0.88 dB over the grid baseline), so capacity reallocation matters more than init or schedule at this budget. Notably, gradient init alone hurt, cosine schedule hurt, and SSIM+sigmoid improved SSIM but not PSNR. The best direction is to tune respawning (frequency, fraction) and combine it with the strong grid/l1 baseline, while exploring untested mechanisms like init_scale and lr balances.
- **Round 3 plan:** Respawning is the dominant win (grid init + l1 + moderate lrs + respawn 150/0.15 is best at 27.09). Faster respawning (150 vs 500) with smaller fraction slightly beats slower/larger, suggesting a sweet spot in respawn cadence; sigmoid colour hurt PSNR despite better SSIM, and higher lr_xy or smaller init_scale hurt. Untested: respawn cadences between 100-300 with varied fractions, l1_ssim with respawning, warmup with respawning, and init_scale >1.
- **Round 4 plan:** The best recipe combines grid init, l1 loss with a small SSIM term (0.3), and error-guided respawning every 150 steps with frac 0.15; respawning is clearly the dominant win (+0.8-1.0 dB over baseline). Respawn cadence 150 beats 100 and 500, and frac 0.15 beats 0.10/0.25/0.30. Unexplored: SSIM weight tuning around 0.3, respawn interaction with sigmoid colour, warmup with the l1_ssim loss, and slightly higher lr_xy under the SSIM loss.
- **Round 5 plan:** The best recipe is grid init with l1_ssim (weight 0.3), moderate LRs, and error-guided respawning every 150 steps with frac 0.15; SSIM weight 0.45 helped SSIM but slightly hurt PSNR, while 0.2 was worse than 0.3, suggesting a peak near 0.3-0.4. Respawn frac 0.20 was slightly worse than 0.15, sigmoid colour hurt PSNR, and higher lr_xy hurt. Untested levers include respawn_every between 100-150, ssim_weight 0.35-0.4, cosine schedule with the SSIM loss, and lr_color tuning.

## Leaderboard
See [leaderboard.md](leaderboard.md). Progress plot: ![progress](progress.png)

Held-out reconstructions (same 2000 Gaussians): ![compare](compare.jpg)
