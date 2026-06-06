# SPDX-License-Identifier: MIT (tooling). SeedVR2: Apache-2.0 / ByteDance.
"""Capture pipeline goldens (seeded noise, post-1-step latents, decoded-pre-color) from
the mflux oracle for the seedvr2-mlx-swift core-pipeline parity. CPU, seed 42, 2x."""
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

from mflux.models.common.config.model_config import ModelConfig  # noqa: E402
from mflux.models.common.vae.vae_util import VAEUtil  # noqa: E402
from mflux.models.seedvr2.latent_creator.seedvr2_latent_creator import SeedVR2LatentCreator  # noqa: E402
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: E402
from mflux.utils.scale_factor import ScaleFactor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
g = {}

# seeded noise at the pipeline latent size (90x120 for this image at 2x)
g["noise_90x120"] = np.array(SeedVR2LatentCreator.create_noise_latents(seed=42, height=90, width=120))

model = SeedVR2(quantize=None, model_config=ModelConfig.seedvr2_3b())
mx.eval(model.parameters())

o_dec = SeedVR2.__dict__  # patch scheduler.step + decode via generate flow
import mflux.models.common.schedulers.seedvr2_euler_scheduler as sch  # noqa: E402

o_step = sch.SeedVR2EulerScheduler.step

def wrap_step(self, noise, timestep, latents, **kw):
    out = o_step(self, noise, timestep, latents, **kw)
    g["latents_after_step"] = np.array(out)
    g["scheduler_noise_pred"] = np.array(noise)
    g["scheduler_latents_in"] = np.array(latents)
    return out

o_vdec = VAEUtil.decode
def wrap_vdec(vae, latent, tiling_config=None):
    out = o_vdec(vae, latent, tiling_config)
    if "decoded_pre_color" not in g:
        g["decoded_pre_color"] = np.array(out)
    return out

sch.SeedVR2EulerScheduler.step = wrap_step
VAEUtil.decode = wrap_vdec
try:
    model.generate_image(seed=42, image_path=str(ROOT / "inputs/test_360p.png"),
                         resolution=ScaleFactor.parse("2x"), softness=0.0)
finally:
    sch.SeedVR2EulerScheduler.step = o_step
    VAEUtil.decode = o_vdec

# non-tiled full decode of the post-step latents (the model-package decode path; tiling is host-side)
dec = model.vae.decode(mx.array(g["latents_after_step"]))
mx.eval(dec)
g["decoded_nontiled"] = np.array(dec)

st = {k: mx.array(v.astype("float32")) for k, v in g.items()}
mx.eval(st)  # MATERIALIZE before save
mx.save_safetensors(str(ROOT / "dist" / "SeedVR2-3B-mlx" / "goldens_pipeline.safetensors"), st)
print("captured:", {k: tuple(v.shape) for k, v in g.items()})
