"""Offline experiment driver: one JSON file per seed.

    python -m esrs.esrs_offline_multiseed                 # seeds 1 to 10
    python -m esrs.esrs_offline_multiseed --seeds 1,2,3   # chosen seeds
    python -m esrs.esrs_offline_multiseed --force         # overwrite existing seed files

The output folder is esrs/results/offline unless --out is given. Existing seed files are
kept unless --force is given.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .offline import run_seed

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUT = RESULTS_DIR / "offline"


def _print_summary(r):
    rows = {k: (round(v["P"], 3), round(v["AvgEco"], 3), round(v["GIR"], 3))
            for k, v in r["test"].items()}
    print(f"seed {r['seed']} done in {r['runtime_s']:.1f}s  "
          f"[P@10, AvgEco, GIR] {rows}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the offline experiment for several seeds.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--out", default=None, help="output folder (default: esrs/results/offline)")
    ap.add_argument("--force", action="store_true", help="overwrite existing seed files")
    args = ap.parse_args(argv)

    out = Path(args.out) if args.out else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for s in seeds:
        fn = out / f"seed{s}.json"
        if fn.exists() and not args.force:
            print(f"skip {fn} (exists)")
            continue
        r = run_seed(s)
        with open(fn, "w", encoding="utf-8") as fh:
            json.dump(r, fh)
        _print_summary(r)
    print(f"results in {out}")
    return out


if __name__ == "__main__":
    main()
