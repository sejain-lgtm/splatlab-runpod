| rank | round | experiment | mean PSNR | Δ vs baseline | changes vs baseline |
|---|---|---|---|---|---|
| 1 | 2 | `respawn_l1_ssim` | 27.80 | +1.92 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}` |
| 2 | 4 | `ssim_image_color_init` | 27.78 | +1.91 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "image_color", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}` |
| 3 | 3 | `ssim_respawn_frac20` | 27.78 | +1.90 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.2}` |
| 4 | 4 | `ssim_higher_color_lr` | 27.76 | +1.89 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}` |
| 5 | 4 | `respawn_every125_frac15` | 27.76 | +1.89 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 125, "respawn_frac": 0.15}` |
| 6 | 4 | `ssim_w035_respawn125` | 27.74 | +1.87 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.35, "respawn_every": 150, "respawn_frac": 0.125}` |
| 7 | 3 | `ssim_weight_045` | 27.74 | +1.86 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.45, "respawn_every": 150, "respawn_frac": 0.15}` |
| 8 | 3 | `ssim_warmup100` | 27.73 | +1.86 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15, "warmup_steps": 100}` |
| 9 | 4 | `ssim_warmup200` | 27.71 | +1.83 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15, "warmup_steps": 200}` |
| 10 | 3 | `ssim_weight_02` | 27.69 | +1.82 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "respawn_every": 150, "respawn_frac": 0.15}` |
| 11 | 3 | `ssim_respawn_sigmoid` | 27.54 | +1.66 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15, "color_activation": "sigmoid"}` |
| 12 | 3 | `ssim_higher_xy_lr` | 27.53 | +1.65 | `{"lr_xy": 0.008, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}` |
| 13 | 4 | `ssim_cosine_schedule` | 27.27 | +1.40 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "schedule": "cosine", "loss": "l1_ssim", "ssim_weight": 0.3, "respawn_every": 150, "respawn_frac": 0.15}` |
| 14 | 2 | `respawn_every150_frac25` | 27.15 | +1.28 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 150, "respawn_frac": 0.25}` |
| 15 | 1 | `respawn_faster_frac15` | 27.09 | +1.21 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 150, "respawn_frac": 0.15}` |
| 16 | 2 | `respawn_every100_frac15` | 27.04 | +1.17 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 100, "respawn_frac": 0.15}` |
| 17 | 1 | `respawn_slower_frac20` | 27.00 | +1.13 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 500, "respawn_frac": 0.2}` |
| 18 | 2 | `respawn_every150_frac10` | 26.92 | +1.05 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 150, "respawn_frac": 0.1}` |
| 19 | 2 | `respawn_warmup` | 26.91 | +1.03 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 150, "respawn_frac": 0.15, "warmup_steps": 100}` |
| 20 | 0 | `respawn_weak_error_guided` | 26.90 | +1.02 | `{"respawn_every": 300, "respawn_frac": 0.1}` |
| 21 | 1 | `respawn_with_sigmoid_color` | 26.75 | +0.88 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 300, "respawn_frac": 0.1, "color_activation": "sigmoid"}` |
| 22 | 2 | `respawn_lower_chol_lr` | 26.64 | +0.77 | `{"lr_xy": 0.005, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 150, "respawn_frac": 0.15}` |
| 23 | 1 | `respawn_higher_xy_lr` | 26.46 | +0.59 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_every": 300, "respawn_frac": 0.1}` |
| 24 | 1 | `respawn_small_init_scale` | 26.44 | +0.56 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "init_scale": 0.5, "loss": "l1", "respawn_every": 300, "respawn_frac": 0.1}` |
| 25 | 1 | `respawn_step_schedule` | 26.24 | +0.37 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "schedule": "step", "loss": "l1", "respawn_every": 300, "respawn_frac": 0.1}` |
| 26 | 0 | `baseline_grid_l1` | 26.01 | +0.14 | `{"lr_xy": 0.005, "lr_chol": 0.01, "lr_color": 0.01, "init": "grid", "loss": "l1", "respawn_frac": 0.0}` |
| 27 | 0 | `baseline` | 25.87 | +0.00 | `{}` |
| 28 | 0 | `l1_ssim_sigmoid_color` | 25.74 | -0.13 | `{"loss": "l1_ssim", "color_activation": "sigmoid"}` |
| 29 | 0 | `gradient_init_respawn` | 25.41 | -0.47 | `{"init": "gradient"}` |
| 30 | 0 | `cosine_schedule_warmup` | 24.42 | -1.45 | `{"schedule": "cosine", "warmup_steps": 100}` |
