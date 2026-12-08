"""Client for the deployed `encode` endpoint.

    python encode.py path/or/url/to/image.png [--gaussians 2000] [--steps 1500] [--max-side 384] [--recipe agent|baseline]

Writes <name>.gaussians.npz (the compact representation), <name>.recon.jpg (GPU render) and
<name>.decoded.png (re-rendered locally from the .npz with gs2d.decode, CPU only, no torch).
"""
import argparse
import base64
import math
import time
from pathlib import Path

import numpy as np
import runpod
from PIL import Image

import gs2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--gaussians", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--recipe", default="agent", choices=["agent", "baseline"])
    ap.add_argument("--out", default="encoded")
    a = ap.parse_args()
    src = a.image if a.image.startswith("http") else base64.b64encode(Path(a.image).read_bytes()).decode()
    t0 = time.time()
    r = runpod.Queue(app="splatlab", name="encode").remote(job={
        "image": src, "num_gaussians": a.gaussians, "steps": a.steps, "max_side": a.max_side, "recipe": a.recipe})
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    stem = Path(a.image.split("?")[0]).stem
    npz = base64.b64decode(r["params_npz_b64"])
    (out / f"{stem}.gaussians.npz").write_bytes(npz)
    (out / f"{stem}.recon.jpg").write_bytes(base64.b64decode(r["recon_jpeg_b64"]))
    dec = gs2d.decode(npz)
    Image.fromarray((dec * 255).round().astype("uint8")).save(out / f"{stem}.decoded.png")
    gt = gs2d.load_image(a.image if a.image.startswith("http") else a.image, max_side=a.max_side)
    psnr_dec = -10 * math.log10(max(float(((dec - gt) ** 2).mean()), 1e-10))
    W, H = r["resolution"]
    print(f"{stem}: {W}x{H}, {r['num_gaussians']} Gaussians, recipe={r['recipe']}\n"
          f"  GPU fit {r['train_seconds']}s on {r['device']} (round trip {time.time() - t0:.1f}s)\n"
          f"  PSNR {r['psnr']} dB, SSIM {r['ssim']}\n"
          f"  compact file {len(npz) / 1024:.1f} KB ({len(npz) * 8 / (W * H):.2f} bits/pixel), "
          f"decoded locally on CPU: {psnr_dec:.2f} dB\n  outputs in {out}/")


if __name__ == "__main__":
    main()
