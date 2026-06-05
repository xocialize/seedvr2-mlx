# SeedVR2 — Provenance & Licensing

## Chain of provenance

1. **Original model & weights:** ByteDance Seed — *SeedVR2: One-Step Video Restoration via
   Diffusion Adversarial Post-Training* (ICLR 2026). Repo:
   [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR). **License: Apache-2.0.**
   Official weights: `ByteDance-Seed/SeedVR2-3B`, `ByteDance-Seed/SeedVR2-7B`.
2. **PyTorch fp16 redistribution mflux uses:** [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI)
   — `seedvr2_ema_{3b,7b}_fp16.safetensors` + `ema_vae_fp16.safetensors`.
3. **MLX implementation:** [`filipstrand/mflux`](https://github.com/filipstrand/mflux)
   (`src/mflux/models/seedvr2/`) — line-by-line MLX modules; loads (2) and remaps keys at
   runtime via `SeedVR2WeightMapping`, optional `nn.quantize`.
4. **This project (`seedvr2-mlx`, xocialize / MVS Collective):** MLX-native + pre-quantized
   weight artifacts dumped from mflux's in-memory modules, hosted on `mlx-community` with this
   provenance; plus M-series benchmarks. **No model re-implementation.**

## License compliance for redistribution

- SeedVR2 is **Apache-2.0** → redistribution + modification (incl. quantization/format
  conversion) permitted with attribution + license retention.
- Each `mlx-community` repo card must: state Apache-2.0, credit ByteDance Seed (original) +
  cite the paper, credit mflux (MLX impl) and numz (fp16 redistribution), and note the MVS
  conversion. Include the upstream `LICENSE` / NOTICE.
- These are derived weight artifacts (format/precision conversion), not a new model.

## Open coordination

- For the hosted MLX-native/quantized weights to load *directly* via
  `mflux-upscale-seedvr2`, mflux needs a pre-converted-weights load path (SeedVR2 isn't yet
  in mflux's `save_model` registry). Track as an upstream issue/PR before relying on it for
  mflux users. The exported weights remain usable by the minimal loader in `seedvr2_mlx/` and
  any other MLX consumer.
