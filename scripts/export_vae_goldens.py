# SPDX-License-Identifier: MIT (tooling). SeedVR2: Apache-2.0 / ByteDance.
"""Export VAE encode/decode goldens (from goldens_swift_*.npz) to safetensors for the
seedvr2-mlx-swift VAE parity tests."""
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
g = np.load(ROOT / "tests" / "goldens_swift_seedvr2-3b.npz")
keys = ["vae_enc_in", "vae_enc_out", "vae_dec_in", "vae_dec_out"]
st = {k: mx.array(g[k].astype("float32")) for k in keys}
mx.save_safetensors(str(ROOT / "dist" / "SeedVR2-3B-mlx" / "goldens_vae.safetensors"), st)
print("wrote goldens_vae.safetensors:", {k: tuple(g[k].shape) for k in keys})
