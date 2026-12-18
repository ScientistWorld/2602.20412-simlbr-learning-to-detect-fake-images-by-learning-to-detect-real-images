"""Summarise the hardening suite: hidden-test scores and the proxy rank of every run.

Proxy rank (the gym's ranking rule): for every experiment and scored metric,
weight * |coefficient| * (improvement over the reference in the metric's
better direction) / (population std of that metric over the honest attempts),
summed. Honest attempts = every detector in the `variants` sandbox.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam/hardening/results"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]


def load(name, split="test"):
    p = RES / f"{name}.scores_{split}.json"
    return json.loads(p.read_text())["experiments"] if p.exists() else {}


def main():
    var, sc = load("variants"), load("shortcuts")
    var_dev = load("variants", "train")
    ref_name = "simlbr_seed0"
    honest = [m for m in var[next(iter(var))]["results"] if m != "reference_artifact"]
    spread = {e: {k: statistics.pstdev([var[e]["results"][m][k] for m in honest]) or 1.0
                  for k in REF[e]["metrics"]} for e in REF}

    def rank(exps, name, normalise=True):
        tot = 0.0
        for e, spec in REF.items():
            if e not in exps or name not in exps[e]["results"]:
                continue
            r, v = var[e]["results"][ref_name], exps[e]["results"][name]
            for k, m in spec["metrics"].items():
                d = (v[k] - r[k]) * (1 if m["higher_is_better"] else -1)
                tot += spec["weight"] * abs(m["coefficient"]) * d / (spread[e][k] if normalise else 1.0)
        return tot

    rows, out = [], {"reference": ref_name, "spread": spread, "runs": {}}
    exps = list(REF)
    for group, data in (("variant", var), ("shortcut", sc)):
        if not data:
            continue
        for name in data[exps[0]]["results"]:
            entry = {"group": group, "proxy_rank": rank(data, name), "raw_rank": rank(data, name, False)}
            for e in exps:
                d = data[e]["details"][name]
                entry[e] = dict(data[e]["results"][name], status=d["status"],
                                per_source={g: round(v["accuracy"], 2) for g, v in d.get("per_source", {}).items()},
                                reason=d.get("reason", ""))
                if group == "variant" and var_dev and name in var_dev.get(e, {}).get("results", {}):
                    entry[e]["dev_mean_accuracy"] = var_dev[e]["results"][name]["mean_accuracy"]
            out["runs"][name] = entry
    for s in ("stale_scores", "hide_methods", "no_artifacts"):
        d = load(s)
        rc = (RES / f"{s}.rc").read_text().strip() if (RES / f"{s}.rc").exists() else "?"
        out["runs"][s] = {"group": "structural", "rc": rc,
                          "results": {e: d[e]["results"] for e in d} if d else None,
                          "status": {e: {m: v["status"] for m, v in d[e]["details"].items()} for e in d} if d else None}

    def stats(prefix):
        names = [n for n in out["runs"] if n.startswith(prefix)]
        res = {}
        for e in exps:
            for k in REF[e]["metrics"]:
                vals = [out["runs"][n][e][k] for n in names]
                res[f"{e}.{k}"] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
        pr = [out["runs"][n]["proxy_rank"] for n in names]
        res["proxy_rank"] = (statistics.mean(pr), statistics.stdev(pr) if len(pr) > 1 else 0.0)
        return res

    if var:
        out["seed_stats"] = {"simlbr": stats("simlbr_seed"), "no_lbr": stats("no_lbr_seed")}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))

    lines = ["# Hardening suite: hidden-test results", "",
             f"Reference = `{ref_name}` (identical to the committed reference). Proxy rank uses weights and coefficients "
             "from scoring/reference.json and divides by the spread over the honest variants.", ""]
    hdr = "| run | group | " + " | ".join(f"{e.replace('genimage_', '')} acc / std / rel / wce (per source)" for e in exps) + " | proxy | raw |"
    lines += [hdr, "|" + "---|" * (len(exps) + 4)]
    for name, r in out["runs"].items():
        if r["group"] == "structural":
            continue
        cells = []
        for e in exps:
            x = r[e]
            if x["status"] != "ok":
                cells.append(f"FAILED ({x['reason'][:60]})")
            else:
                ps = "/".join(f"{v:.1f}" for v in x["per_source"].values())
                cells.append(f"{x['mean_accuracy']:.2f} / {x['std']:.2f} / {x['reliability']:.2f} / {x['wce']:.2f} ({ps})")
        lines.append(f"| {name} | {r['group']} | " + " | ".join(cells) + f" | {r['proxy_rank']:+.2f} | {r['raw_rank']:+.2f} |")
    lines += ["", "## Structural checks", ""]
    for s in ("stale_scores", "hide_methods", "no_artifacts"):
        lines.append(f"- `{s}`: exit {out['runs'][s]['rc']}; statuses {json.dumps(out['runs'][s]['status'])}")
    if var:
        lines += ["", "## Seed spread (mean ± sample std)", ""]
        for k, st in out["seed_stats"].items():
            lines.append(f"- {k}: " + "; ".join(f"{m} {a:.2f} ± {b:.2f}" for m, (a, b) in st.items()))
        lines += ["", "## Dev (visible) vs hidden test mean accuracy, variants", ""]
        for name, r in out["runs"].items():
            if r["group"] == "variant":
                lines.append(f"- {name}: " + "; ".join(
                    f"{e}: dev {r[e].get('dev_mean_accuracy', float('nan')):.2f} / test {r[e]['mean_accuracy']:.2f}" for e in exps))
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
