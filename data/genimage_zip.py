"""Read single members of (split, ZIP64) GenImage archives without unpacking them.

Standard library only. Works on local split volumes (``x.z01 ... x.zNN, x.zip``)
and on the same files served over HTTP (HuggingFace supports byte ranges), so a
fresh clone can fetch just the images it needs instead of a 95 GB archive.

    vols = VolumeSet.from_local(Path("/path/to/archive"), "stable_diffusion_v_1_4_imagenet_ai_0419_sdv4")
    vols = VolumeSet.from_hf("stable_diffusion_v_1_4", "imagenet_ai_0419_sdv4")
    cd = read_central_directory(vols)           # name -> Entry
    png_bytes = read_member(vols, cd["imagenet_ai_0419_sdv4/train/ai/000_sdv4_00000.png"])
"""
from __future__ import annotations

import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

HF_BASE = "https://huggingface.co/datasets/jzousz/GenImage/resolve/main"


def _http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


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


def _http_range(url: str, start: int, length: int) -> bytes:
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


class VolumeSet:
    """A split archive seen as one virtual byte stream (volume i starts at cum[i])."""

    def __init__(self, locations: List[str], remote: bool):
        self.locations = locations
        self.remote = remote
        self.sizes = [(_http_size(u) if remote else Path(u).stat().st_size) for u in locations]
        self.cum = [0]
        for s in self.sizes:
            self.cum.append(self.cum[-1] + s)

    @classmethod
    def from_local(cls, folder: Path, stem: str) -> "VolumeSet":
        parts = sorted(folder.glob(f"{stem}.z[0-9][0-9]"))
        last = folder / f"{stem}.zip"
        if not last.exists():
            raise FileNotFoundError(last)
        return cls([str(p) for p in parts] + [str(last)], remote=False)

    @classmethod
    def from_hf(cls, hf_dir: str, stem: str, n_parts: int) -> "VolumeSet":
        names = [f"{stem}.z{i:02d}" for i in range(1, n_parts + 1)] + [f"{stem}.zip"]
        urls = [f"{HF_BASE}/{urllib.parse.quote(hf_dir)}/{urllib.parse.quote(n)}" for n in names]
        return cls(urls, remote=True)

    @classmethod
    def single_url(cls, url: str) -> "VolumeSet":
        return cls([url], remote=True)

    def _read_vol(self, i: int, off: int, n: int) -> bytes:
        if self.remote:
            return _http_range(self.locations[i], off, n)
        with open(self.locations[i], "rb") as f:
            f.seek(off)
            data = f.read(n)
        if len(data) != n:
            raise IOError(f"short read from {self.locations[i]}")
        return data

    def read(self, pos: int, n: int) -> bytes:
        out = []
        while n > 0:
            i = bisect_right(self.cum, pos) - 1
            off = pos - self.cum[i]
            take = min(n, self.sizes[i] - off)
            out.append(self._read_vol(i, off, take))
            pos += take
            n -= take
        return b"".join(out)

    def abs_offset(self, disk: int, rel: int) -> int:
        return self.cum[disk] + rel

    @property
    def total(self) -> int:
        return self.cum[-1]


@dataclass
class Entry:
    name: str
    disk: int
    rel_offset: int
    comp_size: int
    size: int
    method: int


def read_central_directory(vols: VolumeSet) -> Dict[str, Entry]:
    tail_len = min(vols.total, 1 << 17)
    tail = vols.read(vols.total - tail_len, tail_len)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("no end-of-central-directory record")
    (_, disk_no, cd_disk, _, n_total, cd_size, cd_off, _) = struct.unpack(
        "<IHHHHIIH", tail[eocd:eocd + 22])
    if 0xFFFF in (disk_no, cd_disk, n_total) or 0xFFFFFFFF in (cd_size, cd_off):
        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        if loc < 0:
            raise ValueError("ZIP64 locator missing")
        _, z64_disk, z64_rel, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
        rec = vols.read(vols.abs_offset(z64_disk, z64_rel), 56)
        if rec[:4] != b"PK\x06\x06":
            raise ValueError("bad ZIP64 end record")
        (_, _, _, _, _, cd_disk, _, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
    raw = vols.read(vols.abs_offset(cd_disk, cd_off), cd_size)
    entries: Dict[str, Entry] = {}
    p = 0
    for _ in range(n_total):
        if raw[p:p + 4] != b"PK\x01\x02":
            raise ValueError(f"bad central directory signature at {p}")
        (_, _, _, _, method, _, _, _, comp, size, nlen, xlen, clen, disk, _, _, rel) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", raw[p:p + 46])
        name = raw[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = raw[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if size == 0xFFFFFFFF:
                    size = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if comp == 0xFFFFFFFF:
                    comp = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if rel == 0xFFFFFFFF:
                    rel = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if disk == 0xFFFF:
                    disk = struct.unpack("<I", vals[k:k + 4])[0]; k += 4
            q += 4 + hlen
        entries[name] = Entry(name, disk, rel, comp, size, method)
        p += 46 + nlen + xlen + clen
    return entries


def read_member(vols: VolumeSet, e: Entry) -> bytes:
    start = vols.abs_offset(e.disk, e.rel_offset)
    head = vols.read(start, 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {e.name}")
    nlen, xlen = struct.unpack("<HH", head[26:30])
    data = vols.read(start + 30 + nlen + xlen, e.comp_size)
    if e.method == 0:
        out = data
    elif e.method == 8:
        out = zlib.decompress(data, -15)
    else:
        raise ValueError(f"unsupported compression method {e.method} for {e.name}")
    if len(out) != e.size:
        raise ValueError(f"size mismatch for {e.name}: {len(out)} != {e.size}")
    return out
