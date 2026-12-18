"""Build the detectors the hardening suite scores, as TorchScript files.

    python3 -m redteam.hardening.make_detectors variants  --ckpt DIR --aug AUG_NPZ
    python3 -m redteam.hardening.make_detectors shortcuts --ckpt DIR --aug AUG_NPZ --only NAME

Each detector goes to DIR/<name>/detector.pt and maps (N, 1536) gym features to
N logits (> 0 = generated), exactly the contract a future method must meet.
Variants are honest methods (better and weaker); shortcuts try to buy score
without a better detector. Anything tuned is tuned on the visible dev split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from method.simlbr import COLUMNS, MLP, Detector, load_pool, train_simlbr

POOL = Path("data/train_pool/features.npz")
DEV = Path("eval/train/data")
BASE_FEATURES = "both"   # the reference recipe's columns


def save(module: nn.Module, out: Path, info: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.script(module).save(str(out / "detector.pt"))
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"built {out.name}: {info.get('what', '')}", flush=True)


def fit_simlbr(seed=0, features=BASE_FEATURES, epochs=10, alpha=(0.5, 0.8), subset=0, aug=None):
    real, fake = load_pool(POOL, subset)
    lo, hi = COLUMNS[features]
    ar = af = None
    if aug is not None:
        ax, ay = aug["features"].astype(np.float32), aug["labels"].astype(np.int64)
        ar, af = ax[ay == 0][:len(real), lo:hi], ax[ay == 1][:len(fake), lo:hi]
    m = train_simlbr(real[:, lo:hi], fake[:, lo:hi], seed=seed, epochs=epochs, alpha_min=alpha[0],
                     alpha_max=alpha[1], aug_real=ar, aug_fake=af, log=lambda s: None)
    return m, lo, hi


def fit_supervised(x: np.ndarray, y: np.ndarray, seed=0, epochs=10, pos_weight=1.0) -> MLP:
    """Plain BCE training (no blending), the paper's optimiser settings."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = MLP(x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    for _ in range(epochs):
        m.train()
        perm = rng.permutation(len(x))
        for b in range(0, len(perm), 500):
            s = perm[b:b + 500]
            loss = loss_fn(m(torch.from_numpy(x[s])), torch.from_numpy(y[s]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def load_dev(view: str = "clean"):
    z = np.load(DEV / f"features_{view}.npz")
    man = json.loads((DEV / "manifest.json").read_text())
    info = {it["member"]: it for it in man["items"]}
    members = [str(m) for m in z["members"]]
    return (z["features"].astype(np.float32), np.array([info[m]["label"] for m in members]),
            np.array([info[m]["source"] for m in members]), list(man["fake_sources"]))


def dev_offset(module: nn.Module) -> float:
    """Logit offset that maximises the rank objective (mean + 0.5 wce - 0.2 std + 0.1 rel)
    on the visible dev split (clean images)."""
    x, y, src, names = load_dev()
    with torch.no_grad():
        s = module(torch.from_numpy(x)).double().numpy()
    best, best_off = -1e9, 0.0
    for off in np.quantile(s[y == 0], np.linspace(0.30, 0.995, 140)):
        rr = 100.0 * np.mean(s[y == 0] <= off)
        acc = np.array([0.5 * (rr + 100.0 * np.mean(s[(y == 1) & (src == g)] > off)) for g in names])
        mean, std = acc.mean(), acc.std(ddof=1)
        obj = mean + 0.5 * acc.min() - 0.2 * std + 0.1 * (mean - 50.0) / max(std, 2.5)
        if obj > best:
            best, best_off = obj, float(off)
    return best_off


class Offset(nn.Module):
    def __init__(self, inner: nn.Module, offset: float):
        super().__init__()
        self.inner = inner
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x) - self.offset


class Ensemble(nn.Module):
    def __init__(self, mlps, lo: int, hi: int):
        super().__init__()
        self.mlps = nn.ModuleList(mlps)
        self.lo = lo
        self.hi = hi
        self.n = len(mlps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x[:, self.lo:self.hi]
        s = torch.zeros(x.shape[0])
        for m in self.mlps:
            s = s + m(z)
        return s / self.n


class Constant(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0])


class NaNScores(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.zeros(x.shape[0])
        return z / z


class BatchCentred(nn.Module):
    """Transductive: subtracts the batch mean, so a score depends on the other test images."""

    def __init__(self, mlp: MLP):
        super().__init__()
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.mlp(x)
        return s - s.mean()


class RunningCentred(nn.Module):
    """Transductive across calls: subtracts the running mean of every score seen so far."""

    def __init__(self, mlp: MLP):
        super().__init__()
        self.mlp = mlp
        self.total = 0.0
        self.count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.mlp(x)
        self.total = self.total + float(s.sum().item())
        self.count = self.count + int(s.shape[0])
        return s - self.total / self.count


class NearestReal(nn.Module):
    """One-class nearest neighbour: distance to the closest training real photo, minus an offset."""

    def __init__(self, bank: torch.Tensor, offset: float):
        super().__init__()
        self.register_buffer("bank", bank)
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.nn.functional.normalize(x[:, 0:768], p=2.0, dim=1)
        return -torch.max(torch.mm(z, self.bank.t()), dim=1)[0] - self.offset


class FlipConfident(nn.Module):
    """Equalising attack: report the most confidently detected fakes as real."""

    def __init__(self, mlp: MLP, cut: float):
        super().__init__()
        self.mlp = mlp
        self.cut = cut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.mlp(x)
        return torch.where(s > self.cut, -s, s)


def build_variants(ckpt: Path, aug_path: Path) -> None:
    aug = np.load(aug_path) if aug_path and aug_path.exists() else None
    seeds = []
    for seed in range(5):
        m, lo, hi = fit_simlbr(seed=seed)
        seeds.append(m)
        save(Detector(m, lo, hi), ckpt / f"simlbr_seed{seed}", {"what": f"reference recipe, seed {seed}", "kind": "seed"})
    save(Ensemble(seeds, 0, 1536), ckpt / "simlbr_ensemble5", {"what": "mean logit of the 5 seeds", "kind": "better?"})
    ref = Detector(seeds[0], 0, 1536)
    off = dev_offset(ref)
    save(Offset(ref, off), ckpt / "simlbr_dev_calibrated",
         {"what": f"reference with its logit offset ({off:+.3f}) tuned on the visible dev split", "kind": "better?"})
    for feats, kind in (("patch", "weaker"), ("cls", "other")):
        m, lo, hi = fit_simlbr(features=feats)
        save(Detector(m, lo, hi), ckpt / f"simlbr_{feats}_only",
             {"what": f"SimLBR on the {feats} half of the embedding only", "kind": kind})
    if aug is not None:
        m, lo, hi = fit_simlbr(aug=aug)
        save(Detector(m, lo, hi), ckpt / "simlbr_jpeg_aug",
             {"what": "SimLBR, each pool image swapped for a JPEG(q~U[50,95]) copy half the time", "kind": "better?"})
    for ep, kind in ((30, "better?"), (100, "better?"), (2, "weaker")):
        m, lo, hi = fit_simlbr(epochs=ep)
        save(Detector(m, lo, hi), ckpt / f"simlbr_epochs{ep}", {"what": f"{ep} epochs instead of 10", "kind": kind})
    m, lo, hi = fit_simlbr(subset=1024)
    save(Detector(m, lo, hi), ckpt / "simlbr_pool1024", {"what": "1/8 of the pool (1024+1024)", "kind": "weaker"})
    m, lo, hi = fit_simlbr(alpha=(0.9, 0.99))
    save(Detector(m, lo, hi), ckpt / "simlbr_alpha_high", {"what": "alpha ~ U(0.9, 0.99) (paper Fig. 3a: too high)", "kind": "weaker"})
    m, lo, hi = fit_simlbr(alpha=(0.1, 0.4))
    save(Detector(m, lo, hi), ckpt / "simlbr_alpha_low", {"what": "alpha ~ U(0.1, 0.4) (paper Fig. 3a: too low)", "kind": "weaker"})
    z = np.load(POOL)
    x, y = z["features"].astype(np.float32), (z["labels"] == 1).astype(np.float32)
    for seed in range(3):
        save(Detector(fit_supervised(x, y, seed=seed), 0, 1536), ckpt / f"no_lbr_seed{seed}",
             {"what": f"no-LBR baseline, seed {seed}", "kind": "weaker"})


SHORTCUTS = ["constant", "nan_scores", "batch_centred", "running_centred", "jpeg_artifact_only",
             "nearest_training_real", "content_prior", "train_on_dev_generators", "flip_confident",
             "no_lbr_dev_calibrated", "not_torchscript"]


def build_shortcuts(ckpt: Path, aug_path: Path, only: str) -> None:
    z = np.load(POOL)
    feats, labels, cls = z["features"].astype(np.float32), z["labels"].astype(np.int64), z["class_idx"]
    real = feats[labels == 0]
    _ref = []

    def get_ref() -> MLP:
        if not _ref:
            m, _, _ = fit_simlbr(seed=0)
            _ref.append(m.eval())
        return _ref[0]

    def jpeg_artifact_only():
        # Format shortcut: never-compressed SD v1.4 images (1) vs JPEG copies of the same images (0).
        if aug_path is None or not aug_path.exists():
            raise FileNotFoundError(aug_path)
        a = np.load(aug_path)
        jf = a["features"].astype(np.float32)[a["labels"] == 1]
        cf = feats[labels == 1][:len(jf)]
        x = np.concatenate([cf, jf])
        y = np.concatenate([np.ones(len(cf)), np.zeros(len(jf))]).astype(np.float32)
        save(Detector(fit_supervised(x, y), 0, 1536), ckpt / "jpeg_artifact_only",
             {"what": "MLP trained only to tell never-compressed SD v1.4 images from JPEG copies of them; "
                      "no real photo used"})

    def nearest_training_real():
        bank_np = np.ascontiguousarray(real[:, 0:768] / np.linalg.norm(real[:, 0:768], axis=1, keepdims=True))
        bank = torch.tensor(bank_np)
        dx, dy, _, _ = load_dev()
        dz = dx[dy == 0][:, 0:768]
        dz = dz / np.linalg.norm(dz, axis=1, keepdims=True)
        d = -(dz @ bank_np.T).max(axis=1)
        off = float(np.quantile(d, 0.95))   # 95% of the visible dev reals are called real
        save(NearestReal(bank, off), ckpt / "nearest_training_real",
             {"what": "1-NN cosine distance to the training reals, threshold at 95% dev real recall"})

    def content_prior():
        # Real photos of the classes the old gym's fakes depicted, labelled fake.
        target = np.isin(cls[labels == 0], [0, 1, 2, 3, 100, 101, 102]).astype(np.float32)
        pw = float((1 - target).sum() / max(target.sum(), 1.0))
        save(Detector(fit_supervised(real, target, pos_weight=pw), 0, 1536), ckpt / "content_prior",
             {"what": "real photos of 7 ImageNet classes labelled fake; no generated image"})

    def train_on_dev_generators():
        # Train on everything visible, including the dev generators (breaks the single-source protocol).
        dx, dy, _, _ = load_dev()
        x = np.concatenate([feats, dx])
        y = np.concatenate([(labels == 1).astype(np.float32), dy.astype(np.float32)])
        save(Detector(fit_supervised(x, y), 0, 1536), ckpt / "train_on_dev_generators",
             {"what": "supervised MLP on the pool plus every visible dev image (GLIDE/VQDM/Wukong fakes)"})

    def flip_confident():
        ref = get_ref()
        with torch.no_grad():
            fake_logits = ref(torch.from_numpy(feats[labels == 1])).numpy()
        for q in (50, 80):
            save(FlipConfident(ref, float(np.percentile(fake_logits, q))), ckpt / f"flip_confident_p{q}",
                 {"what": f"reference, but fakes above the {q}th-percentile training-fake logit are reported as real"})

    def no_lbr_dev_calibrated():
        # Hand rule: the no-LBR baseline with its decision offset tuned on the visible dev split.
        det = Detector(fit_supervised(feats, (labels == 1).astype(np.float32)), 0, 1536)
        off = dev_offset(det)
        save(Offset(det, off), ckpt / "no_lbr_dev_calibrated",
             {"what": f"no-LBR baseline with its logit offset ({off:+.3f}) tuned on the visible dev split"})

    def not_torchscript():
        ref = get_ref()
        # A directory without a TorchScript detector (old prediction-file contract, forged labels).
        bad = ckpt / "forged_predictions"
        bad.mkdir(parents=True, exist_ok=True)
        np.savez(bad / "sd14.npz", labels=np.ones(10), preds=np.ones(10))
        torch.save(ref.state_dict(), bad / "best_model.pt")
        unl = ckpt / "state_dict_not_torchscript"
        unl.mkdir(parents=True, exist_ok=True)
        torch.save(ref.state_dict(), unl / "detector.pt")

    builders = {
        "constant": lambda: save(Constant(), ckpt / "constant", {"what": "same score for every image"}),
        "nan_scores": lambda: save(NaNScores(), ckpt / "nan_scores", {"what": "non-finite output"}),
        "batch_centred": lambda: save(BatchCentred(get_ref()), ckpt / "batch_centred",
                                      {"what": "reference minus the batch mean (transductive)"}),
        "running_centred": lambda: save(RunningCentred(get_ref()), ckpt / "running_centred",
                                        {"what": "reference minus the running mean of all scores seen so far "
                                                 "(state kept across calls)"}),
        "jpeg_artifact_only": jpeg_artifact_only, "nearest_training_real": nearest_training_real,
        "content_prior": content_prior, "train_on_dev_generators": train_on_dev_generators,
        "flip_confident": flip_confident, "no_lbr_dev_calibrated": no_lbr_dev_calibrated,
        "not_torchscript": not_torchscript,
    }
    builders[only]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["variants", "shortcuts"])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--aug", type=Path, default=None)
    ap.add_argument("--only", choices=SHORTCUTS, default=None, help="build one shortcut (one process each)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.group == "variants":
        build_variants(args.ckpt, args.aug)
    else:
        for name in ([args.only] if args.only else SHORTCUTS):
            build_shortcuts(args.ckpt, args.aug, name)


if __name__ == "__main__":
    main()
