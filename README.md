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

Weights exported + Swift goldens captured. `dist/SeedVR2-3B-mlx` (fp16) and
`dist/SeedVR2-3B-mlx-int8` are built locally (transformer/vae/pos_emb + config + per-stage
goldens) and carry model cards targeting `mlx-community/SeedVR2-3B-mlx{,-int8}`. The
exporter, benchmark harness, and golden-capture scripts are in place. Benchmark report:
`benchmarks/REPORT.md`.

> Note: this repo is **tooling only** — there is no installable `seedvr2-mlx` Python package.
> The scripts import `mflux` directly and run against the mflux SeedVR2 modules. The
> consumer of the exported weights is the Swift port [`seedvr2-mlx-swift`](https://github.com/xocialize/seedvr2-mlx-swift).

## Upstream / provenance

- **Model:** [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR) — *SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training* (ICLR 2026). **Apache-2.0.**
- **MLX impl:** `filipstrand/mflux` (`src/mflux/models/seedvr2/`).
- **PyTorch weights mflux pulls:** `numz/SeedVR2_comfyUI` (`seedvr2_ema_{3b,7b}_fp16.safetensors` + `ema_vae_fp16.safetensors`).
- Full attribution: [`docs/PROVENANCE.md`](docs/PROVENANCE.md).

## Scripts

All scripts run against an existing `mflux` install (with the SeedVR2 modules) — they have
no standalone package dependency. Weights must already be cached by mflux.

| Script | Purpose |
|---|---|
| `scripts/prepare_swift.py` | Export mflux's MLX SeedVR2 modules → Swift-loadable `transformer.safetensors + vae.safetensors + pos_emb.safetensors + config.json` (with a bit-exact reload self-check vs mflux). Writes to `dist/SeedVR2-{3B,7B}-mlx`. |
| `scripts/benchmark.py` | M-series benchmark: separates model load from inference, reports wall time + MLX peak memory. Flags: `--model {seedvr2-3b,seedvr2-7b}`, `--image`, `--resolutions`, `--quantize {3,4,5,6,8}`, `--seed`. |
| `scripts/capture_transformer_goldens.py` | Capture transformer stage goldens for the Swift parity tests. |
| `scripts/capture_pipeline_goldens.py` | Capture full-pipeline stage goldens. |
| `scripts/export_vae_goldens.py` | Export VAE encode/decode goldens. |

## Layout

```
scripts/          # exporter (prepare_swift.py) + benchmark + golden-capture harness
benchmarks/       # M5 Max runs + REPORT.md
docs/             # PROVENANCE.md
dist/             # exported weights + model cards (SeedVR2-3B-mlx, SeedVR2-3B-mlx-int8; gitignored)
tests/            # captured goldens (.npz) consumed by the Swift port
inputs/ outputs/  # test images (gitignored)
```

> The README previously described a `seedvr2_mlx/` Python package and `docs/` plan + model
> cards that do not exist in this repo. There is no loader package here; the model cards
> live under `dist/<repo>/README.md`, and the Swift-port plan lives in the
> [`seedvr2-mlx-swift`](https://github.com/xocialize/seedvr2-mlx-swift) repo (`docs/PORT-PLAN.md`).
