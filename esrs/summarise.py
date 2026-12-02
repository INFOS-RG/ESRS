"""Summarise one or more results folders: mean +- sd over seeds and paired tests.

    python -m esrs.summarise [esrs/results/offline]
"""
from __future__ import annotations
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

SYSTEMS = ["Std RS", "PostFilter", "ESRS"]
METRICS = ["P", "NDCG", "AvgEco", "GIR"]


def load(folder):
    files = sorted(glob.glob(os.path.join(folder, "seed*.json")),
                   key=lambda f: int(os.path.basename(f)[4:-5]))
    return [json.load(open(f, encoding="utf-8")) for f in files]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} +- {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def summarise(folder):
    R = load(folder)
    if not R:
        return f"{folder}: no seed files"
    lines = [f"== {folder}  ({len(R)} seeds; encoder backend={R[0].get('encoder_backend')})",
             f"   dataset: avg_eco {ms([r['stats']['avg_eco'] for r in R])}  GIR {ms([r['stats']['gir'] for r in R])}"]
    lines.append(f"   {'system':<11}" + "".join(f"{m:>18}" for m in METRICS))
    for s in SYSTEMS:
        lines.append(f"   {s:<11}" + "".join(f"{ms([r['test'][s][m] for r in R]):>18}" for m in METRICS))
    lines.append("   paired ESRS - Std RS / ESRS - PostFilter (mean diff, p)")
    for m in ["P", "AvgEco", "GIR"]:
        cells = []
        for base in ["Std RS", "PostFilter"]:
            d = np.array([r["test"]["ESRS"][m] - r["test"][base][m] for r in R])
            p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else float("nan")
            cells.append(f"{d.mean():+.3f} (p={p:.3f})")
        lines.append(f"     {m:<8} " + "   ".join(cells))
    pop = [r["sources"]["Popularity"]["rel_only"]["P"] for r in R]
    mf = [r["sources"]["Matrix factorization"]["rel_only"]["P"] for r in R]
    lines.append(f"   relevance sources, P@10 relevance only: popularity {ms(pop)}, matrix factorization {ms(mf)}")
    fc = [r["full_catalog"]["ESRS"]["P"] for r in R]
    lines.append(f"   full catalog P@10 ESRS {ms(fc)}")
    env = [r["expl_types"].get("environmental", 0) for r in R]
    lines.append(f"   ESRS explanation shares: environmental {ms(env)}")
    return "\n".join(lines)


if __name__ == "__main__":
    for folder in sys.argv[1:] or ["esrs/results/offline"]:
        print(summarise(folder))
        print()
