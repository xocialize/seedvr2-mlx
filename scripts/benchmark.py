# SPDX-License-Identifier: MIT  (benchmark harness; SeedVR2 itself is Apache-2.0 / ByteDance)
"""Clean M-series benchmark for mflux SeedVR2 — separates model load from inference,
reports wall time + MLX peak memory. Weights must already be cached."""
import argparse
import time

import mlx.core as mx

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2
from mflux.utils.scale_factor import ScaleFactor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seedvr2-3b", choices=["seedvr2-3b", "seedvr2-7b"])
    ap.add_argument("--image", default="inputs/test_360p.png")
    ap.add_argument("--resolutions", nargs="+", default=["2x"])
    ap.add_argument("--quantize", type=int, default=None, choices=[3, 4, 5, 6, 8])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = ModelConfig.seedvr2_7b() if args.model == "seedvr2-7b" else ModelConfig.seedvr2_3b()

    mx.reset_peak_memory()
    t0 = time.time()
    model = SeedVR2(quantize=args.quantize, model_config=cfg)
    mx.eval(model.parameters())
    load_s = time.time() - t0
    load_mem = mx.get_peak_memory() / 1e9
    print(f"[{args.model} q={args.quantize}] load+remap: {load_s:.1f}s  peak {load_mem:.1f} GB")

    for res in args.resolutions:
        r = ScaleFactor.parse(res) if "x" in res else int(res)
        mx.reset_peak_memory()
        t0 = time.time()
        img = model.generate_image(seed=args.seed, image_path=args.image, resolution=r, softness=0.0)
        gen_s = time.time() - t0
        out = f"outputs/bench_{args.model}_q{args.quantize}_{res}.png"
        img.save(out)
        print(f"  res={res}: {gen_s:.1f}s  peak {mx.get_peak_memory()/1e9:.1f} GB  -> {out}")


if __name__ == "__main__":
    main()
