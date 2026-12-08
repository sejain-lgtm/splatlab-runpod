"""Runpod app: the GPU side of SplatLab-on-Runpod.

`encode` is the user-facing "paper to endpoint" deliverable: send an image, get back its
GaussianImage representation fitted with the recipe the agent discovered.

`run_experiment` is an autoscaling Runpod Serverless queue endpoint (Runpod SDK
`@app.queue`). Each call fits one candidate training recipe to a set of images and
returns metrics + reconstructions. The research agent (agent.py) fans out many of
these calls in parallel; Runpod scales workers from 0 to `MAX_WORKERS` and back to 0.

Run a smoke test against real Runpod GPUs:
    rp flash dev app.py --once
Deploy both endpoints (run_experiment for the agent, encode for users):
    rp flash deploy
"""
import os

import runpod

MAX_WORKERS = int(os.environ.get("SPLATLAB_MAX_WORKERS", "6"))

app = runpod.App("splatlab")


@app.queue(
    name="run_experiment",
    gpu=["4090", runpod.GpuGroup.AMPERE_24, runpod.GpuGroup.ADA_48_PRO],
    workers=(0, MAX_WORKERS),
    idle_timeout=90,
    dependencies=["numpy", "pillow", "requests"],
    execution_timeout_ms=15 * 60 * 1000,
)
def run_experiment(job: dict) -> dict:
    """job = {"config": {...}, "images": [url, ...], "gs2d_src": optional source}"""
    import time
    import types

    t0 = time.time()
    try:
        import gs2d  # present when deployed with `rp flash deploy` (whole project is shipped)
    except ImportError:  # dev sessions ship only this function's source, so the agent sends gs2d.py
        gs2d = types.ModuleType("gs2d")
        exec(job["gs2d_src"], gs2d.__dict__)

    per_image = []
    for url in job["images"]:
        img = gs2d.load_image(url, max_side=int(job.get("config", {}).get("max_side", 384)))
        r = gs2d.fit(job["config"], img, return_image=job.get("return_images", True))
        r["image"] = url.rsplit("/", 1)[-1]
        per_image.append(r)
    psnrs = [r["psnr"] for r in per_image]
    ssims = [r["ssim"] for r in per_image]
    return {
        "id": job.get("id"),
        "mean_psnr": round(sum(psnrs) / len(psnrs), 3),
        "mean_ssim": round(sum(ssims) / len(ssims), 4),
        "per_image": per_image,
        "worker_seconds": round(time.time() - t0, 2),
        "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "gpu": per_image[0]["device"],
    }


@app.queue(
    name="encode",
    gpu=["4090", runpod.GpuGroup.AMPERE_24, runpod.GpuGroup.ADA_48_PRO],
    workers=(0, 3),
    idle_timeout=60,
    dependencies=["numpy", "pillow", "requests"],
    execution_timeout_ms=10 * 60 * 1000,
)
def encode(job: dict) -> dict:
    """Paper -> endpoint: encode an image as N 2D Gaussians with the recipe the agent discovered.

    job = {"image": URL or base64-encoded PNG/JPEG, "num_gaussians": 2000, "steps": 1500, "max_side": 384,
           "recipe": "agent" | "baseline"}
    Returns PSNR/SSIM, the reconstruction (JPEG, base64) and the compact Gaussian file (.npz, base64),
    which `gs2d.decode()` renders back to pixels on any CPU.
    """
    import base64
    import types

    try:
        import gs2d
    except ImportError:
        gs2d = types.ModuleType("gs2d")
        exec(job["gs2d_src"], gs2d.__dict__)
    src = job["image"]
    if not str(src).startswith("http"):
        src = base64.b64decode(src)
    img = gs2d.load_image(src, max_side=int(job.get("max_side", 384)))
    base = gs2d.AGENT_RECIPE if job.get("recipe", "agent") == "agent" else gs2d.DEFAULT_CONFIG
    cfg = {**base, "num_gaussians": int(job.get("num_gaussians", 2000)), "steps": int(job.get("steps", 1500)),
           "max_side": int(job.get("max_side", 384))}
    r = gs2d.fit(cfg, img, return_image=True, return_params=True)
    r.pop("curve", None)
    r["recipe"] = job.get("recipe", "agent")
    return r


@runpod.local_entrypoint
def main():
    """Smoke test: one baseline experiment on one Kodak image."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gs2d.py")).read()
    out = run_experiment.remote(job={
        "id": "smoke",
        "config": {"steps": 500},
        "images": ["https://r0k.us/graphics/kodak/kodak/kodim23.png"],
        "gs2d_src": src,
        "return_images": False,
    })
    for r in out["per_image"]:
        r.pop("curve", None)
    print(out)
