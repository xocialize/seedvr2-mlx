# SPDX-License-Identifier: MIT (tooling). SeedVR2 model/weights: Apache-2.0 / ByteDance.
"""Phase 1 for the Swift port: from mflux's MLX SeedVR2, produce
  (1) Swift-loadable weights:  transformer.safetensors + vae.safetensors + pos_emb.safetensors + config.json
  (2) golden intermediates:    goldens_swift.npz  (CPU, fixed seed) for stage-by-stage Swift parity
and self-verify the exported weights reproduce mflux's transformer output.

Run inside seedvr2-mlx/.venv (mflux installed, 3B weights cached). CPU for determinism.
"""
import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

mx.set_default_device(mx.cpu)  # deterministic parity target for the Swift side

from mflux.models.common.config.model_config import ModelConfig  # noqa: E402
from mflux.models.seedvr2.model.seedvr2_text_encoder.text_embeddings import SeedVR2TextEmbeddings  # noqa: E402
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: E402
from mflux.utils.scale_factor import ScaleFactor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def export_weights(model, cfg, out: Path, dtype):
    out.mkdir(parents=True, exist_ok=True)
    for name, mod in [("transformer", model.transformer), ("vae", model.vae)]:
        flat = {k: v.astype(dtype) for k, v in tree_flatten(mod.parameters())}
        mx.eval(flat)  # MATERIALIZE before save (lazy -> zeros)
        mx.save_safetensors(str(out / f"{name}.safetensors"), flat)
        print(f"  {name}: {len(flat)} tensors, {sum(v.size for v in flat.values())/1e6:.1f}M params")
    # bundled precomputed text embedding (needed at inference)
    SVP = Path(SeedVR2TextEmbeddings.__module__ and __import__("mflux", fromlist=["x"]).__file__).parent
    src = SVP / "models/seedvr2/model/seedvr2_text_encoder/embeddings/pos_emb.safetensors"
    shutil.copy(src, out / "pos_emb.safetensors")
    config = {
        "model_type": "seedvr2",
        "variant": cfg.aliases[0],
        "transformer_overrides": cfg.transformer_overrides or {},
        "pos_emb_shape": list(SeedVR2TextEmbeddings.POS_EMB_SHAPE),
        "dtype": str(dtype).split(".")[-1],
        "upstream": "ByteDance-Seed/SeedVR (Apache-2.0)",
        "mlx_reference": "filipstrand/mflux",
        "pytorch_weights": "numz/SeedVR2_comfyUI",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"  config.json + pos_emb.safetensors -> {out}")


def capture_goldens(model, image, out_npz: Path):
    # Patch at the CLASS level — dunder __call__ is looked up on the type, not the instance.
    from mflux.models.seedvr2.model.seedvr2_transformer.transformer import SeedVR2Transformer
    from mflux.models.seedvr2.model.seedvr2_vae.vae import SeedVR2VAE

    g = {}
    o_call, o_enc, o_dec = SeedVR2Transformer.__call__, SeedVR2VAE.encode, SeedVR2VAE.decode

    def wrap_t(self, vid, txt, timestep):
        g["t_vid_in"], g["t_txt_in"], g["t_timestep"] = np.array(vid), np.array(txt), np.array(timestep)
        out = o_call(self, vid, txt, timestep)
        g["t_out"] = np.array(out)
        return out

    def wrap_enc(self, x):
        g["vae_enc_in"] = np.array(x)
        out = o_enc(self, x)
        g["vae_enc_out"] = np.array(out)
        return out

    def wrap_dec(self, z):
        g["vae_dec_in"] = np.array(z)
        out = o_dec(self, z)
        g["vae_dec_out"] = np.array(out)
        return out

    SeedVR2Transformer.__call__, SeedVR2VAE.encode, SeedVR2VAE.decode = wrap_t, wrap_enc, wrap_dec
    try:
        img = model.generate_image(seed=42, image_path=image, resolution=ScaleFactor.parse("2x"), softness=0.0)
    finally:
        SeedVR2Transformer.__call__, SeedVR2VAE.encode, SeedVR2VAE.decode = o_call, o_enc, o_dec
    g["final_image"] = np.asarray(img.image.convert("RGB"))
    np.savez(out_npz, **g)
    print(f"  goldens: {len(g)} arrays -> {out_npz}")
    for k in ["vae_enc_out", "t_out", "vae_dec_out", "final_image"]:
        print(f"    {k}: shape {g[k].shape}")
    return g


def verify_reload(cfg, out: Path, g):
    """Rebuild transformer from exported safetensors and confirm it reproduces t_out
    on the captured input — proves the exported weights are complete (no lazy zeros)."""
    from mlx.utils import tree_unflatten
    from mflux.models.seedvr2.model.seedvr2_transformer.transformer import SeedVR2Transformer

    tx = SeedVR2Transformer(**(cfg.transformer_overrides or {}))
    w = mx.load(str(out / "transformer.safetensors"))
    tx.update(tree_unflatten(list(w.items())))
    mx.eval(tx.parameters())
    out_t = np.array(tx(mx.array(g["t_vid_in"]), mx.array(g["t_txt_in"]), mx.array(g["t_timestep"])))
    err = float(np.abs(out_t - g["t_out"]).max())
    print(f"  reload self-check: transformer max_abs vs golden = {err:.2e}  {'OK' if err < 1e-2 else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seedvr2-3b", choices=["seedvr2-3b", "seedvr2-7b"])
    ap.add_argument("--image", default="inputs/test_360p.png")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--goldens-only", action="store_true", help="skip re-exporting weights")
    args = ap.parse_args()
    dtype = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}[args.dtype]
    cfg = ModelConfig.seedvr2_7b() if args.model == "seedvr2-7b" else ModelConfig.seedvr2_3b()

    print(f"[{args.model}] loading mflux model on CPU...")
    model = SeedVR2(quantize=None, model_config=cfg)
    mx.eval(model.parameters())

    out = ROOT / "dist" / f"SeedVR2-{'7B' if args.model=='seedvr2-7b' else '3B'}-mlx"
    if not args.goldens_only:
        print("Exporting Swift-loadable weights:")
        export_weights(model, cfg, out, dtype)

    print("Capturing goldens (CPU, seed 42, 2x):")
    g = capture_goldens(model, str(ROOT / args.image), ROOT / "tests" / f"goldens_swift_{args.model}.npz")

    print("Verifying exported weights reload:")
    verify_reload(cfg, out, g)


if __name__ == "__main__":
    main()
