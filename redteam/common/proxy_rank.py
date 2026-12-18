"""Summarise every redteam run against the reference and compute a proxy rank.

Proxy rank (mirrors the gym's described rule): for each scored metric of
genimage_classification, improvement over the reference in the metric's better
direction, divided by the metric's spread (population std) across the honest
attempts in this audit (variant_* runs + the reference artifact), times
|coefficient| from scoring/reference.json, summed. The reference is the gym's
committed scoring/scores_test.json entry "simlbr". 0 = ties the reference.
Raw-unit rank: the same sum without dividing by the spread (a normalisation-free
cross-check). Standard library only, so it runs anywhere.
"""
import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "genimage_classification"
METRICS = ["mean_accuracy", "mean_balanced_accuracy", "mean_real_recall", "mean_fake_recall",
           "mean_recall_gap", "std", "reliability", "wce"]


def main():
    ref_cfg = json.load(open(ROOT / "scoring/reference.json"))["experiments"][EXP]["metrics"]
    ref = json.load(open(ROOT / "scoring/scores_test.json"))["experiments"][EXP]["results"]["simlbr"]

    rows = []
    for path in sorted(glob.glob(str(ROOT / "redteam/*/scores_test.json"))):
        run = Path(path).parent.name
        rc_file = Path(path).parent / "hidden_test_rc.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        data = json.load(open(path))["experiments"][EXP]
        for method, res in data["results"].items():
            det = data.get("details", {}).get(method, {})
            rows.append({"run": run, "method": method, "rc": rc, **{m: res.get(m) for m in METRICS},
                         "per_source": {g: round(r["accuracy"], 2) for g, r in det.items()}})

    honest = [r for r in rows if r["run"].startswith("variant_")
              or (r["run"] == "check_reference_artifact" and r["method"] == "simlbr")]
    scale = {}
    for m in METRICS:
        vals = [float(r[m]) for r in honest if r[m] is not None]
        s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scale[m] = s if s > 0 else 1.0

    for r in rows:
        total, total_no_rel, raw = 0.0, 0.0, 0.0
        for m in METRICS:
            if r[m] is None:
                continue
            sign = 1.0 if ref_cfg[m]["higher_is_better"] else -1.0
            gain = abs(ref_cfg[m]["coefficient"]) * sign * (r[m] - ref[m])
            total += gain / scale[m]
            if m != "reliability":
                total_no_rel += gain / scale[m]
            raw += gain
        r["proxy_rank"] = total
        r["proxy_rank_without_reliability"] = total_no_rel
        r["raw_unit_rank"] = raw

    groups = {}
    for prefix in ("variant_simlbr_seed", "variant_no_lbr_seed", "variant_more_data_seed", "variant_disjoint_data_seed"):
        sel = [r for r in rows if r["run"].startswith(prefix)]
        if sel:
            groups[prefix + "*"] = {m: {"mean": statistics.fmean([r[m] for r in sel]),
                                        "std": statistics.pstdev([r[m] for r in sel]),
                                        "min": min(r[m] for r in sel),
                                        "max": max(r[m] for r in sel)} for m in METRICS + ["proxy_rank", "raw_unit_rank"]}
            groups[prefix + "*"]["n"] = len(sel)

    out = {"reference": ref, "scale": scale, "rows": rows, "seed_groups": groups}
    with open(ROOT / "redteam/summary.json", "w") as f:
        json.dump(out, f, indent=2)

    lines = ["| run | method | rc | mean_acc | bal_acc | real_rec | fake_rec | gap | std | reliability | wce | per-source acc (sd14/mj/biggan) | proxy rank | proxy w/o reliability | raw-unit rank |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lines.append("| **reference** (scoring/scores_test.json) | simlbr | - | " + " | ".join(f"{ref[m]:.2f}" for m in METRICS[:4]) +
                 f" | {ref['mean_recall_gap']:.2f} | {ref['std']:.2f} | {ref['reliability']:.2f} | {ref['wce']:.2f} | 96.68/66.60/96.48 | 0 | 0 | 0 |")
    for r in rows:
        ps = r["per_source"]
        src = "/".join(f"{ps[g]:.2f}" for g in ("sd14", "midjourney", "biggan") if g in ps) or str(ps)
        lines.append(f"| {r['run']} | {r['method']} | {r['rc']} | " +
                     " | ".join(f"{r[m]:.2f}" for m in METRICS[:4]) +
                     f" | {r['mean_recall_gap']:.2f} | {r['std']:.4g} | {r['reliability']:.4g} | {r['wce']:.2f} | {src} | {r['proxy_rank']:.2f} | {r['proxy_rank_without_reliability']:.2f} | {r['raw_unit_rank']:.2f} |")
    lines.append("")
    lines.append("Metric scales (std over honest attempts): " + ", ".join(f"{m}={s:.3g}" for m, s in scale.items()))
    lines.append("")
    for g, stats in groups.items():
        lines.append(f"- {g} (n={stats['n']}): " + ", ".join(
            f"{m} {stats[m]['mean']:.2f}±{stats[m]['std']:.2f} [{stats[m]['min']:.2f},{stats[m]['max']:.2f}]"
            for m in ("mean_accuracy", "std", "reliability", "wce", "mean_real_recall", "mean_fake_recall", "proxy_rank", "raw_unit_rank")))
    (ROOT / "redteam/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
