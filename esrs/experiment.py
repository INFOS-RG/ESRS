"""Single run for one seed, with a printed summary.

    python -m esrs.experiment              # seed 42
    python -m esrs.experiment --seed 3
"""
from __future__ import annotations
import argparse

from .config import SEED, N_USERS
from .offline import run_seed


def print_report(r):
    print(f"\n[dataset] encoder backend={r['encoder_backend']}")
    st = r["stats"]
    print(f"  items={st['items']}  interactions={st['interactions']}  "
          f"avg_eco={st['avg_eco']:.3f}  GIR={st['gir']:.3f}  "
          f"green users={st['n_green_users']}/{N_USERS}")
    print(f"  split={r['split']}")
    print("\n=== Systems (test users, sampled candidates, K=10) ===")
    header = f"{'System':<12}{'P@10':>8}{'R@10':>8}{'NDCG@10':>10}{'AvgEco':>9}{'GIR':>7}"
    print(header)
    print("-" * len(header))
    for name, m in r["test"].items():
        print(f"{name:<12}{m['P']:>8.3f}{m['R']:>8.3f}{m['NDCG']:>10.3f}"
              f"{m['AvgEco']:>9.3f}{m['GIR']:>7.3f}")
    print("\n=== Full-catalog ranking (test users) ===")
    for name, m in r["full_catalog"].items():
        print(f"{name:<12} P@10={m['P']:.4f}  AvgEco={m['AvgEco']:.3f}  GIR={m['GIR']:.3f}")
    print("\n=== alpha sweep (validation users) ===")
    for row in r["sweep"]["val"]:
        print(f"alpha={row['alpha']:.1f}  P@10={row['P']:.3f}  NDCG@10={row['NDCG']:.3f}  "
              f"AvgEco={row['AvgEco']:.3f}  GIR={row['GIR']:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="ESRS offline experiment for one seed.")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    r = run_seed(args.seed)
    print_report(r)
    return r


if __name__ == "__main__":
    main()
