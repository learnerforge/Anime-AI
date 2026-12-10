"""Stable Diffusion 1.5 text-to-image on ONNX Runtime, no PyTorch.

Why this exists: PyTorch cannot load on the build machine (Smart App Control
blocks its unsigned DLLs), and `diffusers` needs PyTorch. So the sampler below
is written directly against the ONNX graphs: CLIP text encoder, UNet, VAE
decoder, plus a DDIM loop in numpy.

Only the mechanics that SD1.5 actually uses are implemented, and every
constant (beta schedule, VAE scale) is the published one for this checkpoint
family. Nothing here is trained or approximated.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import onnxruntime as ort

VAE_SCALE = 0.18215
CLIP_LEN = 77
BASE = 512


def _session(path: str, providers: list[str] | None = None) -> ort.InferenceSession:
    if providers is None:
        avail = ort.get_available_providers()
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] \
            if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, so, providers=providers)


class DDIM:
    """Deterministic DDIM with the SD1.5 scaled-linear beta schedule."""

    def __init__(self, steps: int = 20, beta_start: float = 0.00085,
                 beta_end: float = 0.012, train_steps: int = 1000):
        self.steps = steps
        betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, train_steps, dtype=np.float64) ** 2
        self.alphas_cumprod = np.cumprod(1.0 - betas)
        # Evenly spaced, descending, ending at the first step.
        self.timesteps = np.round(np.linspace(0, train_steps - 1, steps)).astype(np.int64)[::-1]

    def step(self, eps: np.ndarray, x: np.ndarray, i: int) -> np.ndarray:
        t = int(self.timesteps[i])
        a_t = self.alphas_cumprod[t]
        a_prev = self.alphas_cumprod[int(self.timesteps[i + 1])] if i + 1 < self.steps else 1.0
        x0 = (x - np.sqrt(1.0 - a_t) * eps) / np.sqrt(a_t)
        x0 = np.clip(x0, -4.0, 4.0)
        return np.sqrt(a_prev) * x0 + np.sqrt(1.0 - a_prev) * eps


class SD15:
    """Text-to-image over pre-exported ONNX graphs."""

    def __init__(self, root: str = r"E:\am\models\anything-v5-int8-onnx",
                 providers: list[str] | None = None):
        self.root = root
        from .clip_bpe import CLIPBPE
        tok_dir = os.path.join(root, "tokenizer")
        self.tok = CLIPBPE(os.path.join(tok_dir, "vocab.json"),
                           os.path.join(tok_dir, "merges.txt"), max_len=CLIP_LEN)
        self.text = _session(os.path.join(root, "text_encoder", "model.onnx"), providers)
        self.unet = _session(os.path.join(root, "unet", "model.onnx"), providers)
        self.vae = _session(os.path.join(root, "vae_decoder", "model.onnx"), providers)
        self.providers = self.unet.get_providers()

    # ---------------------------------------------------------------- embed
    def encode(self, text: str) -> np.ndarray:
        ids = np.array([self.tok.encode(text)], dtype=np.int64)
        out = self.text.run(None, {"input_ids": ids})[0]
        return out.astype(np.float32)

    # --------------------------------------------------------------- sample
    def txt2img(self, prompt: str, negative: str = "", steps: int = 20,
                cfg: float = 7.0, size: int | tuple[int, int] = BASE, seed: int = 0,
                sched: str = "ddim", verbose: bool = False,
                split_cfg: bool | None = None) -> tuple[np.ndarray, dict]:
        sched = sched.lower()
        if sched != "ddim":
            raise ValueError("only ddim is implemented")
        sch = DDIM(steps)
        w, h = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        # The UNet downsamples 3x by 2, so anything not a multiple of 64 lands on
        # an odd spatial dimension and DirectML fails deep in the graph with
        # "The parameter is incorrect" -- an unrelated-looking error at a
        # Concat node. 768x432 looks like a sane 16:9 choice and is a trap.
        if w % 64 or h % 64:
            raise ValueError(
                f"size must be a multiple of 64 in both axes (got {w}x{h}); "
                f"try {w // 64 * 64}x{h // 64 * 64}")
        lat_h, lat_w = h // 8, w // 8
        # 512x512 is 4096 attention tokens. Past that, batch-2 CFG overruns the
        # 6 GB card's attention buffers, so run the two branches in turn.
        tokens = lat_h * lat_w
        if split_cfg is None:
            split_cfg = cfg != 1.0 and tokens > 4096

        t0 = time.time()
        cond = self.encode(prompt)
        uncond = self.encode(negative) if cfg != 1.0 else None
        t_enc = time.time() - t0

        rng = np.random.default_rng(seed)
        x = rng.standard_normal((1, 4, lat_h, lat_w)).astype(np.float32)

        def run_unet(sample: np.ndarray, ehs: np.ndarray, t_val: float) -> np.ndarray:
            return self.unet.run(None, {"sample": sample,
                                        "timestep": np.array(t_val, np.float32),
                                        "encoder_hidden_states": ehs})[0]

        t_unet = 0.0
        for i in range(steps):
            t_val = float(sch.timesteps[i])
            t = time.time()
            if cfg == 1.0:
                eps = run_unet(x, cond, t_val)
            elif split_cfg:
                e_u = run_unet(x, uncond, t_val)
                e_c = run_unet(x, cond, t_val)
                eps = e_u + cfg * (e_c - e_u)
            else:
                xin = np.concatenate([x, x], axis=0)
                ehs = np.concatenate([uncond, cond], axis=0)
                out = run_unet(xin, ehs, t_val)
                eps = out[0:1] + cfg * (out[1:2] - out[0:1])
            t_unet += time.time() - t
            x = sch.step(eps.astype(np.float32), x, i).astype(np.float32)
            if verbose:
                print(f"   step {i + 1}/{steps}  t={int(t_val)}", flush=True)

        t = time.time()
        img = self.vae.run(None, {"latent_sample": (x / VAE_SCALE).astype(np.float32)})[0]
        t_vae = time.time() - t
        arr = np.clip(img[0].transpose(1, 2, 0) / 2.0 + 0.5, 0, 1)
        rgb = (arr * 255.0 + 0.5).astype(np.uint8)

        stats = {
            "prompt": prompt, "negative": negative, "steps": steps, "cfg": cfg,
            "size": [w, h], "seed": seed, "encoder_s": round(t_enc, 2),
            "unet_s": round(t_unet, 2), "unet_per_step_s": round(t_unet / steps, 3),
            "vae_s": round(t_vae, 2), "total_s": round(time.time() - t0, 2),
            "providers": self.providers,
        }
        return rgb, stats


def save_rgb(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="lowres, bad anatomy, worst quality, "
                                          "low quality, jpeg artifacts, blurry, watermark, text")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd = SD15()
    rgb, stats = sd.txt2img(a.prompt, a.negative, steps=a.steps, cfg=a.cfg,
                            size=a.size, seed=a.seed, verbose=True)
    save_rgb(a.out, rgb)
    print(json.dumps(stats, indent=2))
