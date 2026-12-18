"""Build the visible dev set used by eval/train (run once by the gym builder).

Three steps, all writing under eval/train/:

  select   choose images from the public GenImage val archive
           (huggingface.co/datasets/jzousz/GenImage, file genimage_test.zip) and
           write data/manifest.json. Needs internet (reads the zip directory only).
  fetch    download the selected members with HTTP range requests into _raw/
           (gitignored). Needs internet.
  extract  compute frozen DINOv3 ViT-B/16 features for every selected image,
           clean and re-encoded as JPEG quality 75, into data/features_*.npz.
           CPU only, no internet.

The dev sources are GenImage's SD v1.4 (the training generator) plus three
generators that are not used by the hidden test. Fakes are sampled uniformly at
random from each generator's 6000 val images (which cover all 1000 ImageNet
classes); reals are ImageNet-val photos from these generators' val folders.
The SD v1.4 val fakes are split with the hidden test by a hash of the file name.

This file is self-contained on purpose: it shares no code with eval/test/,
data/ or method/.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ZIP_URL = "https://huggingface.co/datasets/jzousz/GenImage/resolve/main/genimage_test.zip"
MANIFEST = HERE / "data" / "manifest.json"
RAW_DIR = HERE / "_raw"
FEATURE_FILES = {"clean": HERE / "data" / "features_clean.npz",
                 "jpeg75": HERE / "data" / "features_jpeg75.npz"}
SEED = 2602204122
# gym source name -> folder inside genimage_test.zip
SOURCES = {"sd14": "sdv4_imagenet", "glide": "glide_imagenet",
           "vqdm": "vqdm_imagenet", "wukong": "wukong_imagenet"}
# Real photos come only from the three non-SD folders; the SD v1.4 val reals
# belong to the hidden test's real pool.
REAL_FOLDERS = {"glide_imagenet", "vqdm_imagenet", "wukong_imagenet"}
N_FAKE_PER_SOURCE = 800
N_REAL = 1600
SD14_HALF = 1  # this split keeps SD v1.4 val fakes whose name-hash parity is 1
JPEG_QUALITY = 75
ONNX_DEFAULT = ROOT / "data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx/model.onnx"


# --------------------------------------------------------------------------- zip over HTTP
# HuggingFace "resolve" URLs answer with a redirect to a signed CDN URL. Thousands
# of range requests against "resolve" get rate-limited (HTTP 429), so the CDN URL
# is resolved once, cached for 30 minutes and refreshed after any failure.
_CDN: dict = {}
_CDN_LOCK = threading.Lock()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _direct(url: str, force: bool = False) -> str:
    with _CDN_LOCK:
        hit = _CDN.get(url)
        if hit and not force and time.time() - hit[1] < 1800:
            return hit[0]
        target = url
        opener = urllib.request.build_opener(_NoRedirect)
        for attempt in range(10):
            try:
                opener.open(urllib.request.Request(url, method="HEAD"), timeout=60)
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (301, 302, 303, 307, 308):
                    target = urllib.parse.urljoin(url, exc.headers["Location"])
                    break
                wait = min(60, 2 ** attempt)
                if exc.code == 429:
                    wait = max(wait, int(exc.headers.get("Retry-After", "60") or 60))
                time.sleep(wait)
            except Exception:
                time.sleep(min(60, 2 ** attempt))
        _CDN[url] = (target, time.time())
        return target


def _range(url: str, start: int, length: int) -> bytes:
    for attempt in range(12):
        req = urllib.request.Request(_direct(url, force=attempt > 0),
                                     headers={"Range": f"bytes={start}-{start + length - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != length:
                raise IOError("short read")
            return data
        except Exception as exc:
            if attempt == 11:
                raise
            wait = min(300, 2 ** attempt)
            if getattr(exc, "code", None) == 429:
                wait = max(wait, int(exc.headers.get("Retry-After", "60") or 60))
            time.sleep(wait)
    raise RuntimeError


def _size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def read_central_directory(url: str) -> dict:
    total = _size(url)
    tail = _range(url, total - 65536, 65536)
    e = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[e:e + 22])
    if n == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, e)
        _, _, z64_off, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
        rec = _range(url, z64_off, 56)
        (_, _, _, _, _, _, _, n, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
    raw = _range(url, cd_off, cd_size)
    out, p = {}, 0
    for _ in range(n):
        (_, _, _, _, method, _, _, _, comp, size, nlen, xlen, clen, _, _, _, rel) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", raw[p:p + 46])
        name = raw[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = raw[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals, k = extra[q + 4:q + 4 + hlen], 0
                if size == 0xFFFFFFFF:
                    size = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if comp == 0xFFFFFFFF:
                    comp = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if rel == 0xFFFFFFFF:
                    rel = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hlen
        out[name] = {"offset": rel, "comp": comp, "size": size, "method": method}
        p += 46 + nlen + xlen + clen
    return out


def fetch_member(url: str, name: str, info: dict) -> bytes:
    pad = 30 + len(name.encode()) + 512
    blob = _range(url, info["offset"], pad + info["comp"])
    nlen, xlen = struct.unpack("<HH", blob[26:30])
    start = 30 + nlen + xlen
    if start + info["comp"] > len(blob):
        blob = _range(url, info["offset"], start + info["comp"])
    data = blob[start:start + info["comp"]]
    out = data if info["method"] == 0 else zlib.decompress(data, -15)
    if len(out) != info["size"]:
        raise IOError(f"size mismatch for {name}")
    return out


def raw_path(member: str) -> Path:
    return RAW_DIR / member.replace("/", "__")


# --------------------------------------------------------------------------- select / fetch
def class_of(fname: str) -> int:
    parts = fname.split("_")
    try:
        return int(parts[4]) if parts[0] in {"GLIDE", "VQDM"} else int(parts[0])
    except (ValueError, IndexError):
        return -1


def name_parity(fname: str) -> int:
    return int(hashlib.sha256(fname.encode()).hexdigest(), 16) % 2


def select() -> None:
    cd = read_central_directory(ZIP_URL)
    rng = random.Random(SEED)
    items = []
    for src, folder in SOURCES.items():
        fakes = sorted(k for k in cd if k.startswith(f"test/{folder}/ai/") and not k.endswith("/"))
        if src == "sd14":
            fakes = [k for k in fakes if name_parity(k.rsplit("/", 1)[1]) == SD14_HALF]
        chosen = rng.sample(fakes, N_FAKE_PER_SOURCE)
        for k in sorted(chosen):
            items.append({"member": k, "label": 1, "source": src,
                          "class_idx": class_of(k.rsplit("/", 1)[1]), "size": cd[k]["size"]})
    reals = sorted(k for k in cd if not k.endswith("/") and "/nature/" in k
                   and k.split("/")[1] in REAL_FOLDERS)
    for k in sorted(rng.sample(reals, N_REAL)):
        items.append({"member": k, "label": 0, "source": "real", "class_idx": -1,
                      "size": cd[k]["size"]})
    rng.shuffle(items)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    meta = {"split": "dev", "zip_url": ZIP_URL, "seed": SEED,
            "fake_sources": list(SOURCES), "source_folders": SOURCES,
            "n_fake_per_source": N_FAKE_PER_SOURCE, "n_real": N_REAL,
            "jpeg_quality": JPEG_QUALITY, "sd14_name_parity": SD14_HALF, "items": items}
    MANIFEST.write_text(json.dumps(meta, indent=0))
    print(f"wrote {MANIFEST} with {len(items)} items")


def fetch(threads: int, zip_path: str = "") -> None:
    """Copy the selected members into _raw/.

    With --zip, members are read from a local copy of genimage_test.zip
    (``curl -L -C - -o genimage_test.zip <ZIP_URL>``); otherwise each member is
    fetched with an HTTP range request (slow: HuggingFace rate-limits
    anonymous requests).
    """
    meta = json.loads(MANIFEST.read_text())
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [it for it in meta["items"]
            if not (raw_path(it["member"]).exists() and raw_path(it["member"]).stat().st_size == it["size"])]
    print(f"{len(todo)} of {len(meta['items'])} members to fetch")
    if not todo:
        return
    if zip_path:
        import zipfile
        zf = zipfile.ZipFile(zip_path)
        for i, it in enumerate(todo, 1):
            data = zf.read(it["member"])
            tmp = raw_path(it["member"]).with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(raw_path(it["member"]))
            if i % 1000 == 0:
                print(f"  copied {i}/{len(todo)}", flush=True)
        return
    cd = read_central_directory(ZIP_URL)

    def one(it):
        data = fetch_member(ZIP_URL, it["member"], cd[it["member"]])
        tmp = raw_path(it["member"]).with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(raw_path(it["member"]))
        return len(data)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(threads) as ex:
        for n in ex.map(one, todo):
            done += 1
            if done % 500 == 0:
                print(f"  fetched {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- features
def _preprocess(img, size=224, short=256):
    import numpy as np
    from PIL import Image
    w, h = img.size
    if w < h:
        nw, nh = short, int(round(short * h / w))
    else:
        nh, nw = short, int(round(short * w / h))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return arr.transpose(2, 0, 1)


def _views(data: bytes, quality: int):
    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    jimg = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return _preprocess(img), _preprocess(jimg)


def _session(model_path: Path, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    out = "last_hidden_state" if "last_hidden_state" in out_names else out_names[0]
    return sess, sess.get_inputs()[0].name, out


def _embed(sess, inp, out, batch):
    import numpy as np
    tok = sess.run([out], {inp: batch})[0]
    if tok.ndim != 3 or tok.shape[1] < 197:
        raise RuntimeError(f"unexpected DINOv3 output shape {tok.shape}")
    patch = tok[:, -196:, :].mean(axis=1)   # mean of the 14x14 patch tokens
    cls = tok[:, 0, :]                      # class token
    return np.concatenate([patch, cls], axis=1).astype(np.float32)


def extract(model_path: Path, threads: int, limit: int, batch: int, chunk: int) -> None:
    import numpy as np
    meta = json.loads(MANIFEST.read_text())
    items = meta["items"]
    if limit:
        keep, seen = [], {}
        for it in items:
            key = (it["source"], it["label"])
            if seen.get(key, 0) < limit:
                keep.append(it)
                seen[key] = seen.get(key, 0) + 1
        items = keep
    parts = HERE / "data" / ".parts"
    parts.mkdir(parents=True, exist_ok=True)
    sess, inp, out = _session(model_path, threads)
    pool = ThreadPoolExecutor(max(2, threads))
    t0, n_done = time.time(), 0
    n_chunks = (len(items) + chunk - 1) // chunk
    for c in range(n_chunks):
        sub = items[c * chunk:(c + 1) * chunk]
        paths = {v: parts / f"{v}_{len(items)}_{c:04d}.npy" for v in FEATURE_FILES}
        if all(p.exists() for p in paths.values()):
            continue
        views = list(pool.map(lambda it: _views(raw_path(it["member"]).read_bytes(), meta["jpeg_quality"]), sub))
        feats = {"clean": [], "jpeg75": []}
        for i in range(0, len(views), batch):
            vb = views[i:i + batch]
            feats["clean"].append(_embed(sess, inp, out, np.stack([v[0] for v in vb])))
            feats["jpeg75"].append(_embed(sess, inp, out, np.stack([v[1] for v in vb])))
        for v, p in paths.items():
            np.save(p, np.concatenate(feats[v]).astype(np.float16))
        n_done += len(sub)
        rate = n_done / (time.time() - t0)
        print(f"  dev chunk {c + 1}/{n_chunks}: {n_done} images, {rate:.2f} img/s", flush=True)
    for v, dest in FEATURE_FILES.items():
        arr = np.concatenate([np.load(parts / f"{v}_{len(items)}_{c:04d}.npy") for c in range(n_chunks)])
        np.savez_compressed(dest, features=arr,
                            members=np.array([it["member"] for it in items]))
        print(f"wrote {dest} {arr.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fetch", "extract"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--onnx", type=Path, default=ONNX_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="per (source,label) cap, for smoke tests")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--zip", default="", help="local copy of genimage_test.zip for the fetch step")
    args = ap.parse_args()
    threads = args.threads or len(os.sched_getaffinity(0))
    if args.step == "select":
        select()
    elif args.step == "fetch":
        fetch(min(threads, 4) or 4, args.zip)
    else:
        extract(args.onnx, threads, args.limit, args.batch, args.chunk)


if __name__ == "__main__":
    sys.exit(main())
