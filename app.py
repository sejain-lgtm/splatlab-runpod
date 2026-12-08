"""Runpod app: the GPU side of SplatLab-on-Runpod.

`run_experiment` is an autoscaling Runpod Serverless queue endpoint (Runpod SDK
`@app.queue`). Each call fits one candidate training recipe to a set of images and
returns metrics + reconstructions. The research agent (agent.py) fans out many of
these calls in parallel; Runpod scales workers from 0 to `MAX_WORKERS` and back to 0.

Run a smoke test against real Runpod GPUs:
    rp flash dev app.py --once
Deploy as a persistent endpoint:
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
