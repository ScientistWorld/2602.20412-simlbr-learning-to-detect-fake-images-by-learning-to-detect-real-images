"""Frozen DINOv3 ViT-B/16 image features (ONNX Runtime, CPU).

This is the gym's fixed feature space. Every feature vector in the gym
(training pool, dev set, hidden test set) is 1536-d:

    [ mean of the 196 patch tokens (768) | class token (768) ]

taken from ``last_hidden_state`` of
``onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX`` on a 224x224 input
(RGB, short edge resized to 256 with bicubic, centre crop 224, ImageNet
mean/std). ``scripts/download.sh`` fetches the model.

Methods may import this module to compute features of training-pool images
under their own transformations (augmentations); the evaluator does not
import it.
"""
from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx/model.onnx"
FEATURE_DIM = 1536
PATCH = slice(0, 768)
CLS = slice(768, 1536)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def available_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def load_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def preprocess(img: Image.Image, size: int = 224, short: int = 256) -> np.ndarray:
    w, h = img.size
    if w < h:
        nw, nh = short, int(round(short * h / w))
    else:
        nh, nw = short, int(round(short * w / h))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


class Extractor:
    def __init__(self, model_path: Optional[Path] = None, threads: int = 0, batch: int = 16):
        import onnxruntime as ort
        model_path = Path(model_path or os.environ.get("SIMLBR_DINOV3_ONNX", DEFAULT_MODEL))
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} missing; run scripts/download.sh")
        self.threads = threads or available_threads()
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(model_path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        names = [o.name for o in self.sess.get_outputs()]
        self.out = "last_hidden_state" if "last_hidden_state" in names else names[0]
        self.inp = self.sess.get_inputs()[0].name
        self.batch = batch

    def embed(self, arrays: np.ndarray) -> np.ndarray:
        """(B, 3, 224, 224) float32 -> (B, 1536) float32."""
        outs = []
        for i in range(0, len(arrays), self.batch):
            tok = self.sess.run([self.out], {self.inp: np.ascontiguousarray(arrays[i:i + self.batch])})[0]
            if tok.ndim != 3 or tok.shape[1] < 197:
                raise RuntimeError(f"unexpected DINOv3 output shape {tok.shape}")
            outs.append(np.concatenate([tok[:, -196:, :].mean(axis=1), tok[:, 0, :]], axis=1))
        return np.concatenate(outs).astype(np.float32)

    def extract(self, items: Sequence, get_image: Callable[[object], Image.Image],
                parts_dir: Optional[Path] = None, tag: str = "feat", chunk: int = 512,
                log: str = "") -> np.ndarray:
        """Features (float16) for every item; get_image(item) returns a PIL image.

        With parts_dir set, finished chunks are cached there so an interrupted
        run resumes where it stopped.
        """
        pool = ThreadPoolExecutor(max(2, self.threads))
        n_chunks = (len(items) + chunk - 1) // chunk
        out: List[np.ndarray] = []
        t0, done = time.time(), 0
        if parts_dir is not None:
            parts_dir.mkdir(parents=True, exist_ok=True)
        for c in range(n_chunks):
            sub = items[c * chunk:(c + 1) * chunk]
            part = parts_dir / f"{tag}_{len(items)}_{c:04d}.npy" if parts_dir is not None else None
            if part is not None and part.exists():
                out.append(np.load(part))
                continue
            arrays = np.stack(list(pool.map(lambda it: preprocess(get_image(it)), sub)))
            feats = self.embed(arrays).astype(np.float16)
            if part is not None:
                np.save(part, feats)
            out.append(feats)
            done += len(sub)
            print(f"  {log or tag} chunk {c + 1}/{n_chunks}: {done} new images, "
                  f"{done / (time.time() - t0):.2f} img/s", flush=True)
        pool.shutdown()
        return np.concatenate(out) if out else np.zeros((0, FEATURE_DIM), np.float16)
