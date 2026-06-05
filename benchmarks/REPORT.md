# SeedVR2 (MLX / mflux) — M5 Max Benchmarks

**Hardware:** MacBook Pro M5 Max, 128 GB. **mflux** SeedVR2 path (`mflux-upscale-seedvr2`).
**Input:** 480×360 test image. **Model:** SeedVR2-3B. 1-step (num_inference_steps=1).
Times exclude one-time weight download; model load is lazy (weights cached).

## Speed & memory (3B, fp16, single image)

| Target | Output | Wall time | MLX peak |
|--------|--------|-----------|----------|
| 2x | 960×720 | **12.2 s** | 11.5 GB |
| 3x | 1440×1080 | 27.9 s | 11.5 GB |
| 4x | 1920×1440 | 49.2 s | 11.5 GB |

Load+remap (numz fp16 → MLX modules): ~0.2–0.4 s (lazy), 7.3 GB resident.

## Quantization (3B, 2x) — mflux runtime `--quantize`

| Precision | Load peak | Gen peak (2x) | Wall (2x) | Quality vs fp16 |
|-----------|-----------|---------------|-----------|------------------|
| fp16 | 7.3 GB | 11.5 GB | 12.2 s | — (reference) |
| **int8** | 5.5 GB | **8.9 GB** | 11.8 s | **PSNR 50.3 dB, meanΔ 0.34/255 — near-lossless** ✅ |
| int4 | 3.9 GB | 6.9 GB | 11.5 s | PSNR 22.7 dB, meanΔ 9.32/255, maxΔ 253 — **visible degradation** ⚠️ |

**Findings:**
- Quantization is a **memory** play, not a speed one — the single-step DiT isn't the
  bottleneck (VAE encode/decode + image I/O dominate), so wall time is ~flat across precisions.
- **int8 is near-lossless** (50 dB) and cuts peak memory 11.5 → 8.9 GB → good default for
  ≤16 GB-ish headroom.
- **int4 noticeably degrades** this diffusion-transformer SR (23 dB). Publish only with a
  clear quality caveat; int8 is the recommended low-memory variant.

## SeedVR2-7B (M5 Max, 480×360 input, 1-step)

Cached load+remap ~0.7 s (first-ever run was ~380 s incl. 14 GB download).

| Precision | Load peak | Gen peak (2x) | Wall 2x | Wall 3x | Quality vs fp16 |
|-----------|-----------|---------------|---------|---------|------------------|
| fp16 | 17.0 GB | 21.2 GB | 12.6 s | 28.9 s | — (reference) |
| **int8** | 10.5 GB | **13.4 GB** | 13.0 s | — | **PSNR 49.5 dB, meanΔ 0.30/255 — near-lossless** ✅ |
| int4 | 6.5 GB | 9.3 GB | 12.8 s | — | PSNR 28.6 dB, meanΔ 4.58/255, maxΔ 252 — **degraded** ⚠️ |

**3B vs 7B:** 7B is barely slower per image (1-step, VAE/IO-bound) but needs **~2× memory**
(21.2 GB vs 11.5 GB fp16 at 2x). int8 brings 7B to 13.4 GB — runnable on 32–36 GB Macs.
(Upstream reports occasional 7B vertical-stripe artifacts; not independently characterized
here — needs a real-photo set.)

## Publish implication

Host **bf16 + int8** MLX-native weights on mlx-community (int4 optional, caveated).
int8 gives the meaningful download/memory win without the quality hit.

## TODO

- [ ] 7B speed/memory/quality (higher VRAM; known vertical-stripe artifacts upstream).
- [ ] Compare vs numz CUDA/MPS path where a Mac MPS run is feasible.
- [ ] Quality vs the *original* (not just vs fp16) on a real photo set (SSIMULACRA2 / LPIPS).
