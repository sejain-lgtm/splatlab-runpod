"""Animated comparison of training: GaussianImage-style baseline vs the agent's recipe (same 2000 Gaussians).
Runs locally on any CUDA GPU (or CPU, slowly):  python make_gif.py --image 19 --out docs/training.gif"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

import gs2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=int, default=19)
    ap.add_argument("--out", default="docs/training.gif")
    a = ap.parse_args()
    img = gs2d.load_image(f"https://r0k.us/graphics/kodak/kodak/kodim{a.image:02d}.png", max_side=384)
    frames = {}
    for name, cfg in (("baseline", gs2d.DEFAULT_CONFIG), ("agent", gs2d.AGENT_RECIPE)):
        snaps = []
        gs2d.fit(cfg, img, return_image=False, on_snapshot=lambda t, x, p: snaps.append((t, x, p)))
        frames[name] = snaps
    H, W, _ = img.shape
    gt = Image.fromarray((img * 255).astype("uint8"))
    out = []
    for (t, xb, pb), (_, xa, pa) in zip(frames["baseline"], frames["agent"]):
        f = Image.new("RGB", (3 * W + 8, H + 26), "white")
        d = ImageDraw.Draw(f)
        for i, (im, lab) in enumerate([(gt, "ground truth"), (Image.fromarray((xb * 255).astype("uint8")), f"baseline {pb:.2f} dB"),
                                       (Image.fromarray((xa * 255).astype("uint8")), f"agent recipe {pa:.2f} dB")]):
            f.paste(im, (i * (W + 4), 26))
            d.text((i * (W + 4) + 4, 7), lab, fill="black")
        d.text((3 * W - 90, 7), f"step {t:4d}", fill="black")
        out.append(f.quantize(colors=200, method=Image.Quantize.MEDIANCUT))
    durs = [180] * (len(out) - 1) + [2500]
    out[0].save(a.out, save_all=True, append_images=out[1:], duration=durs, loop=0, optimize=True)
    print("wrote", a.out, len(out), "frames")


if __name__ == "__main__":
    main()
