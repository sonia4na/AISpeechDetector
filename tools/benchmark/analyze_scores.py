import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader(open(ROOT / "build" / "bench" / "scores.csv", newline="")))
for r in rows:
    for k in ("dns_sig", "dns_bak", "dns_ovr", "distill", "utmos_int8", "utmos_fp32"):
        r[k] = float(r[k])
    r["grp"] = (r["label"], r["source"].split(":")[0], r["condition"].split("_")[0])

def report(name, rule):
    ai = [r for r in rows if r["label"] == "ai"]
    hu = [r for r in rows if r["label"] == "human"]
    tpr = np.mean([rule(r) for r in ai])
    fpr = np.mean([rule(r) for r in hu])
    per = defaultdict(list)
    for r in hu:
        per[r["grp"][1]].append(rule(r))
    detail = " ".join(f"{k}={np.mean(v):.0%}" for k, v in sorted(per.items()))
    perai = defaultdict(list)
    for r in ai:
        perai[r["grp"][1]].append(rule(r))
    detail_ai = " ".join(f"{k}={np.mean(v):.0%}" for k, v in sorted(perai.items()))
    print(f"{name:<44} AI-hit={tpr:.0%} ({detail_ai}) | human-flag={fpr:.0%} ({detail})")

for t in (4.1, 4.2, 4.25, 4.3, 4.35, 4.4):
    report(f"utmos_int8 >= {t}", lambda r, t=t: r["utmos_int8"] >= t)
for t in (4.5, 4.6, 4.65, 4.7):
    report(f"distill >= {t}", lambda r, t=t: r["distill"] >= t)
report("utmos>=4.25 and distill>=4.55", lambda r: r["utmos_int8"] >= 4.25 and r["distill"] >= 4.55)
report("utmos>=4.3 or distill>=4.65", lambda r: r["utmos_int8"] >= 4.3 or r["distill"] >= 4.65)
report("utmos<3.0 (low)", lambda r: r["utmos_int8"] < 3.0)
report("utmos<3.0 and bak>=3.5", lambda r: r["utmos_int8"] < 3.0 and r["dns_bak"] >= 3.5)
report("utmos<3.0 and bak<3.0", lambda r: r["utmos_int8"] < 3.0 and r["dns_bak"] < 3.0)
print()
for g in sorted({r["grp"] for r in rows}):
    sel = [r for r in rows if r["grp"] == g]
    q = lambda k: np.percentile([r[k] for r in sel], [0, 50, 100])
    print(f"{g[0]:<5}{g[1]:<18}{g[2]:<9}n={len(sel):<3} utmos min/med/max={q('utmos_int8').round(2)} distill={q('distill').round(2)} bak={q('dns_bak').round(2)}")
