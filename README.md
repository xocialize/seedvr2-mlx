# seedvr2-mlx

**Collaboration project — NOT a re-port.** SeedVR2 (ByteDance, ICLR 2026) already has a
mature, maintained MLX implementation in [`filipstrand/mflux`](https://github.com/filipstrand/mflux)
(`mflux-upscale-seedvr2`, 3B + 7B). This repo's deliverables are the things mflux/MLX
*don't* yet have:

1. **MLX-native + pre-quantized weights on `mlx-community`** — converted from mflux's
   in-memory modules (bf16 / int8 / int4), with proper **ByteDance Apache-2.0 + MVS
   provenance** and model cards. Smaller download, faster load than the runtime-remap path.
2. **M-series benchmarks** — speed / memory / quality on M5 Max across resolutions and
   mflux's quant levels.
3. *(optional)* an upstream **mflux PR** adding a pre-converted-MLX-weights load path so
   the hosted weights load directly via `mflux-upscale-seedvr2`.

## Status

🚧 Phase 0 — mflux SeedVR2-3B running on M5; weight pipeline mapped; exporter approach confirmed.

## Upstream / provenance

- **Model:** [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR) — *SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training* (ICLR 2026). **Apache-2.0.**
- **MLX impl:** `filipstrand/mflux` (`src/mflux/models/seedvr2/`).
- **PyTorch weights mflux pulls:** `numz/SeedVR2_comfyUI` (`seedvr2_ema_{3b,7b}_fp16.safetensors` + `ema_vae_fp16.safetensors`).

## Layout

```
scripts/        # exporter (dump mflux MLX modules -> safetensors) + benchmark harness
seedvr2_mlx/    # minimal direct loader for the exported weights (for bench + non-mflux use)
benchmarks/     # M5 Max runs + report
docs/           # PROVENANCE.md, plan, model cards
inputs/ outputs/  # test images (gitignored)
```
