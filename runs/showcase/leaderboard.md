| rank | round | experiment | mean PSNR | Δ vs baseline | changes vs baseline |
|---|---|---|---|---|---|
| 1 | 4 | `lrxy005_respawn10_600` | 27.78 | +1.90 | `{"lr_xy": 0.005, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "respawn_frac": 0.1}` |
| 2 | 3 | `chol02_respawn10_600` | 27.55 | +1.68 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "respawn_frac": 0.1}` |
| 3 | 4 | `chol02_respawn15_600` | 27.54 | +1.67 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "respawn_frac": 0.15}` |
| 4 | 4 | `chol02_respawn10_500` | 27.45 | +1.57 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 500, "respawn_frac": 0.1}` |
| 5 | 4 | `chol02_respawn10_600_lrcolor03` | 27.44 | +1.57 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.03, "init": "grid", "respawn_every": 600, "respawn_frac": 0.1}` |
| 6 | 3 | `chol02_respawn5_400` | 27.43 | +1.55 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 400}` |
| 7 | 4 | `chol03_respawn10_600` | 27.41 | +1.54 | `{"lr_xy": 0.01, "lr_chol": 0.03, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "respawn_frac": 0.1}` |
| 8 | 3 | `chol03_lr_color03_respawn` | 27.40 | +1.53 | `{"lr_xy": 0.01, "lr_chol": 0.03, "lr_color": 0.03, "init": "grid", "respawn_every": 600}` |
| 9 | 3 | `chol03_respawn5_600` | 27.40 | +1.52 | `{"lr_xy": 0.01, "lr_chol": 0.03, "lr_color": 0.02, "init": "grid", "respawn_every": 600}` |
| 10 | 2 | `chol02_respawn5_600` | 27.32 | +1.44 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600}` |
| 11 | 4 | `chol02_respawn10_600_scale075` | 27.31 | +1.44 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "init_scale": 0.75, "respawn_every": 600, "respawn_frac": 0.1}` |
| 12 | 3 | `chol02_respawn5_600_sigmoid` | 27.25 | +1.37 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "color_activation": "sigmoid"}` |
| 13 | 2 | `chol03_lr_color03` | 27.22 | +1.35 | `{"lr_xy": 0.01, "lr_chol": 0.03, "lr_color": 0.03, "init": "grid", "respawn_frac": 0.0}` |
| 14 | 1 | `grid_higher_lr_chol` | 27.15 | +1.28 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_frac": 0.0}` |
| 15 | 2 | `chol02_sigmoid` | 27.14 | +1.26 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_frac": 0.0, "color_activation": "sigmoid"}` |
| 16 | 3 | `chol02_respawn5_600_warmup` | 27.13 | +1.25 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "respawn_every": 600, "warmup_steps": 100}` |
| 17 | 1 | `grid_image_color_respawn` | 27.10 | +1.22 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.01, "init": "image_color", "respawn_every": 500, "respawn_frac": 0.1}` |
| 18 | 1 | `grid_respawn5_600` | 27.03 | +1.16 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "respawn_every": 600}` |
| 19 | 2 | `chol02_image_color` | 27.00 | +1.13 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "image_color", "respawn_frac": 0.0}` |
| 20 | 0 | `baseline_grid` | 26.91 | +1.04 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "respawn_frac": 0.0}` |
| 21 | 0 | `respawn_weak10` | 26.91 | +1.03 | `{"respawn_every": 300, "respawn_frac": 0.1}` |
| 22 | 1 | `grid_higher_lr_xy` | 26.49 | +0.61 | `{"lr_xy": 0.02, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "respawn_frac": 0.0}` |
| 23 | 1 | `grid_small_scale` | 26.44 | +0.57 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "init_scale": 0.5, "respawn_frac": 0.0}` |
| 24 | 2 | `chol02_l1_loss` | 26.08 | +0.21 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "loss": "l1", "respawn_frac": 0.0}` |
| 25 | 1 | `grid_cosine_warmup` | 26.02 | +0.14 | `{"lr_xy": 0.01, "lr_chol": 0.01, "lr_color": 0.02, "init": "grid", "schedule": "cosine", "respawn_frac": 0.0, "warmup_steps": 100}` |
| 26 | 0 | `baseline` | 25.88 | +0.00 | `{}` |
| 27 | 0 | `sigmoid_highlr` | 25.78 | -0.09 | `{"lr_color": 0.04, "color_activation": "sigmoid"}` |
| 28 | 0 | `grad_init` | 25.41 | -0.47 | `{"init": "gradient"}` |
| 29 | 0 | `cosine_l1ssim` | 25.33 | -0.55 | `{"schedule": "cosine", "loss": "l1_ssim", "warmup_steps": 100}` |
| 30 | 2 | `chol02_init_scale2` | 23.76 | -2.11 | `{"lr_xy": 0.01, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid", "init_scale": 2.0, "respawn_frac": 0.0}` |
