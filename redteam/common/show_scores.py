"""Print the results block of a scores_test.json compactly."""
import json
import sys

path = sys.argv[1]
with open(path) as f:
    data = json.load(f)
for exp, block in data.get("experiments", {}).items():
    for method, res in block.get("results", {}).items():
        short = {k: round(v, 3) for k, v in res.items() if isinstance(v, (int, float))}
        print(f"  {exp} / {method}: {short}")
    for method, det in block.get("details", {}).items():
        accs = {g: round(r.get("accuracy", float('nan')), 2) for g, r in det.items()}
        print(f"    per-source accuracy {method}: {accs}")
