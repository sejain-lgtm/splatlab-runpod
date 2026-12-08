"""2D Gaussian splatting image fitter in plain PyTorch (no custom CUDA kernels).

The representation follows GaussianImage (Zhang et al., ECCV 2024): an image is a sum
of N anisotropic 2D Gaussians, each with a 2D mean, a Cholesky-parameterised covariance
and an RGB color, blended by accumulated summation (no depth sorting, no alpha).

`fit(config, image)` is the single experiment primitive the research agent calls.
It is deliberately self-contained (only torch / numpy / PIL) so that the exact same
function runs on a laptop GPU (`--local`) and on Runpod Serverless workers.
"""
from __future__ import annotations

import base64
import io
import math
import time

DEFAULT_CONFIG = {
    # fixed budget (the agent is not allowed to change these during a study)
    "num_gaussians": 2000,
    "steps": 1500,
    # recipe knobs the agent may change
    "lr_xy": 1e-3,
    "lr_chol": 5e-3,
    "lr_color": 5e-3,
    "init": "random",            # random | grid | image_color | gradient
    "init_scale": 1.0,           # multiplier on the initial Gaussian footprint
    "schedule": "constant",      # constant | cosine | step
    "loss": "l2",                # l2 | l1 | l1_ssim
    "ssim_weight": 0.2,
    "respawn_every": 0,          # 0 = off; else move weakest Gaussians to high-error pixels
    "respawn_frac": 0.05,
    "color_activation": "none",  # none | sigmoid
    "warmup_steps": 0,
    "seed": 0,
    "max_side": 384,
}

# Recipe found autonomously by agent.py (runs/showcase): +1.90 dB search, +2.34 dB held-out vs DEFAULT_CONFIG.
AGENT_RECIPE = {**DEFAULT_CONFIG, "lr_xy": 0.005, "lr_chol": 0.02, "lr_color": 0.02, "init": "grid",
                "respawn_every": 600, "respawn_frac": 0.1}

KNOB_SPACE = {
    "lr_xy": [1e-4, 3e-2],
    "lr_chol": [1e-4, 5e-2],
    "lr_color": [1e-4, 5e-2],
    "init": ["random", "grid", "image_color", "gradient"],
    "init_scale": [0.25, 4.0],
    "schedule": ["constant", "cosine", "step"],
    "loss": ["l2", "l1", "l1_ssim"],
    "ssim_weight": [0.0, 0.9],
    "respawn_every": [0, 1000],
    "respawn_frac": [0.0, 0.3],
    "color_activation": ["none", "sigmoid"],
    "warmup_steps": [0, 500],
}


def sanitize(cfg: dict, base: dict | None = None) -> dict:
    """Clip an agent-proposed config to the legal search space."""
    out = dict(base or DEFAULT_CONFIG)
    for k, v in (cfg or {}).items():
        if k not in KNOB_SPACE and k not in ("num_gaussians", "steps", "seed", "window_radius", "max_side"):
            continue
        space = KNOB_SPACE.get(k)
        if isinstance(space, list) and space and isinstance(space[0], str):
            if v in space:
                out[k] = v
        elif space:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            v = min(max(v, space[0]), space[1])
            out[k] = int(v) if k in ("respawn_every", "warmup_steps") else v
        else:
            try:
                out[k] = int(v)
            except (TypeError, ValueError):
                pass
    return out


def load_image(src: str | bytes, max_side: int = 384):
    import numpy as np
    import requests
    from PIL import Image

    if isinstance(src, bytes):
        data = src
    elif src.startswith("http"):
        data = requests.get(src, timeout=60, headers={"User-Agent": "Mozilla/5.0"}).content
    else:
        data = open(src, "rb").read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.asarray(img).astype("float32") / 255.0


def _ssim(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    import torch.nn.functional as F
    # x, y: (1,3,H,W)
    k = 11
    g = [math.exp(-((i - k // 2) ** 2) / (2 * 1.5 ** 2)) for i in range(k)]
    import torch
    g = torch.tensor(g, device=x.device)
    g = (g / g.sum())
    w = (g[:, None] @ g[None, :]).expand(3, 1, k, k)
    mu_x = F.conv2d(x, w, padding=k // 2, groups=3)
    mu_y = F.conv2d(y, w, padding=k // 2, groups=3)
    sxx = F.conv2d(x * x, w, padding=k // 2, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=k // 2, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=k // 2, groups=3) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return m.mean()


def fit(config: dict, image, return_image: bool = True, return_params: bool = False, on_snapshot=None) -> dict:
    """Fit N 2D Gaussians to `image` (HxWx3 float array in [0,1]). Returns metrics."""
    import numpy as np
    import torch

    cfg = sanitize(config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(cfg["seed"]))
    gt = torch.tensor(np.asarray(image), device=dev, dtype=torch.float32)  # H,W,3
    H, W, _ = gt.shape
    N = int(cfg["num_gaussians"])
    T = int(cfg["steps"])

    # pixel centres in normalised coords, y in [-1,1], x scaled by aspect
    ys = (torch.arange(H, device=dev) + 0.5) / H * 2 - 1
    xs = (torch.arange(W, device=dev) + 0.5) / W * 2 - 1
    py, px = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([px.reshape(-1), py.reshape(-1)], -1)  # P,2
    gt_flat = gt.reshape(-1, 3)

    # ---------- initialisation ----------
    if cfg["init"] == "grid":
        g = math.ceil(math.sqrt(N * W / H))
        gx = torch.linspace(-1, 1, g + 2, device=dev)[1:-1]
        gy = torch.linspace(-1, 1, math.ceil(N / g) + 2, device=dev)[1:-1]
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        mu0 = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)[:N]
        mu0 = mu0 + 0.002 * torch.randn_like(mu0)
    elif cfg["init"] == "gradient":
        gray = gt.mean(-1)
        gy_, gx_ = torch.gradient(gray)
        mag = (gx_ ** 2 + gy_ ** 2).sqrt().reshape(-1) + 0.02 * gray.reshape(-1).mean() + 1e-4
        idx = torch.multinomial(mag / mag.sum(), N, replacement=True)
        mu0 = pix[idx] + (torch.rand(N, 2, device=dev) - 0.5) * torch.tensor([2 / W, 2 / H], device=dev)
    else:  # random, image_color
        mu0 = torch.rand(N, 2, device=dev) * 2 - 1
    mu0 = mu0.clamp(-0.999, 0.999)

    # footprint so that N Gaussians tile the image: sigma ~ sqrt(area / N)
    sigma0 = math.sqrt(4.0 / N) * 0.6 * float(cfg["init_scale"])
    inv0 = 1.0 / sigma0
    # Cholesky factor of the precision matrix, in log-scale relative to the initial footprint:
    # L = inv0 * [[exp(a), 0], [b, exp(c)]]
    chol = torch.zeros(N, 3, device=dev)

    if cfg["init"] in ("image_color", "gradient", "grid"):
        # sample colour of the pixel under each mean, rescaled for summation blending
        ix = ((mu0[:, 0] + 1) / 2 * W).long().clamp(0, W - 1)
        iy = ((mu0[:, 1] + 1) / 2 * H).long().clamp(0, H - 1)
        col0 = gt[iy, ix] * 0.5
    else:
        col0 = torch.rand(N, 3, device=dev) * 0.2
    if cfg["color_activation"] == "sigmoid":
        col0 = torch.logit(col0.clamp(0.01, 0.99))

    mu_raw = torch.atanh(mu0).clone().requires_grad_(True)
    chol = chol.requires_grad_(True)
    col = col0.clone().requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": [mu_raw], "lr": cfg["lr_xy"]},
        {"params": [chol], "lr": cfg["lr_chol"]},
        {"params": [col], "lr": cfg["lr_color"]},
    ])
    base_lrs = [cfg["lr_xy"], cfg["lr_chol"], cfg["lr_color"]]
    sp = torch.nn.functional.softplus

    # Sparse windowed rasteriser: each Gaussian only touches a (2R+1)^2 pixel window
    # around its mean (same idea as the 3-sigma tile culling in GaussianImage's CUDA
    # rasteriser). Cost is O(N * window) instead of O(N * pixels).
    R = int(cfg.get("window_radius", 0) or max(6, min(24, round(3.2 * sigma0 * H / 2 * 1.6))))
    off = torch.arange(-R, R + 1, device=dev)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    oy, ox = oy.reshape(-1), ox.reshape(-1)  # K
    P = H * W

    def render(with_weights=False):
        mu = torch.tanh(mu_raw)
        l11 = inv0 * torch.exp(chol[:, 0].clamp(-6, 6))
        l21 = inv0 * chol[:, 1]
        l22 = inv0 * torch.exp(chol[:, 2].clamp(-6, 6))
        c = torch.sigmoid(col) if cfg["color_activation"] == "sigmoid" else col
        with torch.no_grad():
            cx = ((mu[:, 0] + 1) / 2 * W - 0.5).round().long()
            cy = ((mu[:, 1] + 1) / 2 * H - 0.5).round().long()
            jx = cx[:, None] + ox[None]  # N,K
            jy = cy[:, None] + oy[None]
            valid = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H)
            flat = (jy.clamp(0, H - 1) * W + jx.clamp(0, W - 1))
            pxn = (jx.float() + 0.5) / W * 2 - 1
            pyn = (jy.float() + 0.5) / H * 2 - 1
        dx = pxn - mu[:, 0:1]
        dy = pyn - mu[:, 1:2]
        y1 = l11[:, None] * dx + l21[:, None] * dy
        y2 = l22[:, None] * dy
        w = torch.exp(-0.5 * (y1 * y1 + y2 * y2)) * valid  # N,K
        vals = w[..., None] * c[:, None, :]  # N,K,3
        out = torch.zeros(P, 3, device=dev, dtype=vals.dtype).index_add(0, flat.reshape(-1), vals.reshape(-1, 3))
        wsum = (w.detach().sum(-1) * c.detach().abs().sum(-1)) if with_weights else None
        return out, wsum

    def lr_factor(t):
        f = 1.0
        if cfg["warmup_steps"] and t < cfg["warmup_steps"]:
            f *= (t + 1) / cfg["warmup_steps"]
        if cfg["schedule"] == "cosine":
            f *= 0.5 * (1 + math.cos(math.pi * t / T)) * 0.95 + 0.05
        elif cfg["schedule"] == "step":
            f *= 0.1 ** (int(t >= 0.6 * T) + int(t >= 0.85 * T))
        return f

    curve = []
    respawns = 0
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for t in range(T):
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = base_lrs[gi] * lr_factor(t)
        pred, _ = render()
        if cfg["loss"] == "l2":
            loss = ((pred - gt_flat) ** 2).mean()
        elif cfg["loss"] == "l1":
            loss = (pred - gt_flat).abs().mean()
        else:
            l1 = (pred - gt_flat).abs().mean()
            p4 = pred.reshape(H, W, 3).permute(2, 0, 1)[None]
            g4 = gt.permute(2, 0, 1)[None]
            loss = (1 - cfg["ssim_weight"]) * l1 + cfg["ssim_weight"] * (1 - _ssim(p4, g4))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if t % 50 == 0 or t == T - 1:
            with torch.no_grad():
                mse = ((pred.clamp(0, 1) - gt_flat) ** 2).mean().item()
            curve.append([t, round(-10 * math.log10(max(mse, 1e-10)), 3)])
            if on_snapshot is not None:  # used by make_gif.py for visualisation only
                on_snapshot(t, pred.detach().clamp(0, 1).reshape(H, W, 3).cpu().numpy(), curve[-1][1])
        # error-guided respawn: relocate the weakest Gaussians to the worst pixels
        re = int(cfg["respawn_every"])
        if re and t > 0 and t % re == 0 and t < 0.8 * T:
            with torch.no_grad():
                pred2, wsum = render(with_weights=True)
                k = max(1, int(cfg["respawn_frac"] * N))
                weak = torch.topk(wsum, k, largest=False).indices
                err = ((pred2 - gt_flat) ** 2).sum(-1)
                tgt = torch.multinomial(err / err.sum(), k, replacement=False)
                newmu = pix[tgt].clamp(-0.999, 0.999)
                mu_raw[weak] = torch.atanh(newmu)
                chol[weak, 0] = math.log(2.0)
                chol[weak, 1] = 0
                chol[weak, 2] = math.log(2.0)
                resid = (gt_flat[tgt] - pred2[tgt].clamp(0, 1)).clamp(min=0)
                col[weak] = torch.logit(resid.clamp(0.01, 0.99)) if cfg["color_activation"] == "sigmoid" else resid
                for p in (mu_raw, chol, col):  # reset Adam moments of moved Gaussians
                    st = opt.state.get(p, {})
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in st:
                            st[key][weak] = 0
                respawns += k
    if dev == "cuda":
        torch.cuda.synchronize()
    train_s = time.time() - t0

    with torch.no_grad():
        pred, _ = render()
        pred = pred.clamp(0, 1)
        mse = ((pred - gt_flat) ** 2).mean().item()
        psnr = -10 * math.log10(max(mse, 1e-10))
        ssim = _ssim(pred.reshape(H, W, 3).permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]).item()
        # render speed (forward only)
        if dev == "cuda":
            torch.cuda.synchronize()
        r0 = time.time()
        for _ in range(5):
            render()
        if dev == "cuda":
            torch.cuda.synchronize()
        render_ms = (time.time() - r0) / 5 * 1000

    res = {
        "psnr": round(psnr, 3),
        "ssim": round(ssim, 4),
        "train_seconds": round(train_s, 2),
        "render_ms": round(render_ms, 2),
        "steps_per_s": round(T / train_s, 1),
        "num_gaussians": N,
        "resolution": [W, H],
        "respawned": respawns,
        "window_radius": R,
        "curve": curve,
        "config": cfg,
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "bits_per_pixel": round(N * 8 * 16 / (H * W), 3),  # 8 fp16 params per Gaussian
    }
    if return_image:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray((pred.reshape(H, W, 3).cpu().numpy() * 255).round().astype("uint8")).save(buf, "JPEG", quality=92)
        res["recon_jpeg_b64"] = base64.b64encode(buf.getvalue()).decode()
    if return_params:
        with torch.no_grad():
            c = torch.sigmoid(col) if cfg["color_activation"] == "sigmoid" else col
            P_ = {"mu": torch.tanh(mu_raw), "l11": inv0 * torch.exp(chol[:, 0].clamp(-6, 6)), "l21": inv0 * chol[:, 1],
                  "l22": inv0 * torch.exp(chol[:, 2].clamp(-6, 6)), "color": c}
            buf = io.BytesIO()
            np.savez_compressed(buf, size=np.array([W, H, R], dtype=np.int32),
                                **{k: v.float().cpu().numpy().astype(np.float16) for k, v in P_.items()})
        res["params_npz_b64"] = base64.b64encode(buf.getvalue()).decode()
        res["params_bytes"] = len(buf.getvalue())
    return res


def decode(npz_bytes: bytes):
    """Render an image from the compact .npz Gaussian file produced by fit(..., return_params=True).
    Pure numpy, CPU only; this is the 'decoder' half of the codec. Returns HxWx3 float array."""
    import numpy as np

    z = np.load(io.BytesIO(npz_bytes))
    W, H, R = (int(v) for v in z["size"])
    mu, l11, l21, l22, c = (z[k].astype(np.float32) for k in ("mu", "l11", "l21", "l22", "color"))
    out = np.zeros((H * W, 3), np.float32)
    off = np.arange(-R, R + 1)
    oy, ox = (a.reshape(-1) for a in np.meshgrid(off, off, indexing="ij"))
    for s in range(0, len(mu), 512):  # chunk to bound memory
        m = mu[s:s + 512]
        cx = np.round((m[:, 0] + 1) / 2 * W - 0.5).astype(int)
        cy = np.round((m[:, 1] + 1) / 2 * H - 0.5).astype(int)
        jx, jy = cx[:, None] + ox[None], cy[:, None] + oy[None]
        valid = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H)
        dx = (jx + 0.5) / W * 2 - 1 - m[:, 0:1]
        dy = (jy + 0.5) / H * 2 - 1 - m[:, 1:2]
        y1 = l11[s:s + 512, None] * dx + l21[s:s + 512, None] * dy
        y2 = l22[s:s + 512, None] * dy
        w = np.exp(-0.5 * (y1 * y1 + y2 * y2)) * valid
        flat = np.clip(jy, 0, H - 1) * W + np.clip(jx, 0, W - 1)
        np.add.at(out, flat.reshape(-1), (w[..., None] * c[s:s + 512, None, :]).reshape(-1, 3))
    return out.reshape(H, W, 3).clip(0, 1)
