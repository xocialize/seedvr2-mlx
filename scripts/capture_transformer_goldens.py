# SPDX-License-Identifier: MIT (tooling). SeedVR2: Apache-2.0 / ByteDance.
"""Capture fine-grained transformer goldens (block-0 + attention boundaries) from the
mflux oracle and export them as a safetensors the Swift parity tests can load.

Patches at the class level; records only the FIRST invocation per class (block 0).
Run inside seedvr2-mlx/.venv. CPU for determinism.
"""
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

from mflux.models.common.config.model_config import ModelConfig  # noqa: E402
from mflux.models.seedvr2.model.seedvr2_transformer.attention import MMAttention  # noqa: E402
from mflux.models.seedvr2.model.seedvr2_transformer.transformer_block import TransformerBlock  # noqa: E402
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: E402
from mflux.utils.scale_factor import ScaleFactor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
g = {}


def main():
    model = SeedVR2(quantize=None, model_config=ModelConfig.seedvr2_3b())
    mx.eval(model.parameters())

    o_block, o_attn = TransformerBlock.__call__, MMAttention.__call__

    def wrap_block(self, vid, txt, emb, vid_shape, txt_shape):
        first = "blk0_vid_in" not in g
        if first:
            g["blk0_vid_in"], g["blk0_txt_in"], g["blk0_emb"] = np.array(vid), np.array(txt), np.array(emb)
            g["vid_shape"], g["txt_shape"] = np.array(vid_shape), np.array(txt_shape)
        out = o_block(self, vid, txt, emb, vid_shape, txt_shape)
        if first:
            g["blk0_vid_out"], g["blk0_txt_out"] = np.array(out[0]), np.array(out[1])
        return out

    def wrap_attn(self, vid, txt, vid_shape, txt_shape):
        first = "attn0_vid_in" not in g
        if first:
            g["attn0_vid_in"], g["attn0_txt_in"] = np.array(vid), np.array(txt)
        out = o_attn(self, vid, txt, vid_shape, txt_shape)
        if first:
            g["attn0_vid_out"], g["attn0_txt_out"] = np.array(out[0]), np.array(out[1])
        return out

    TransformerBlock.__call__, MMAttention.__call__ = wrap_block, wrap_attn
    try:
        model.generate_image(seed=42, image_path=str(ROOT / "inputs/test_360p.png"),
                             resolution=ScaleFactor.parse("2x"), softness=0.0)
    finally:
        TransformerBlock.__call__, MMAttention.__call__ = o_block, o_attn

    # merge in the existing t_out-level goldens (t_vid_in/t_txt_in/t_timestep/t_out)
    old = np.load(ROOT / "tests" / "goldens_swift_seedvr2-3b.npz")
    for k in ["t_vid_in", "t_txt_in", "t_timestep", "t_out"]:
        g[k] = old[k]

    np.savez(ROOT / "tests" / "goldens_transformer.npz", **g)
    # export float32 safetensors for the Swift parity test (vid_shape/txt_shape as int32)
    st = {}
    for k, v in g.items():
        arr = mx.array(v)
        st[k] = arr.astype(mx.int32) if "shape" in k else arr.astype(mx.float32)
    mx.save_safetensors(str(ROOT / "dist" / "SeedVR2-3B-mlx" / "goldens_transformer.safetensors"), st)
    print(f"captured {len(g)} arrays -> goldens_transformer.{{npz,safetensors}}")
    for k in sorted(g):
        print(f"  {k}: {g[k].shape}")


if __name__ == "__main__":
    main()
