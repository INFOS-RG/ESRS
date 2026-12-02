"""Validate the files in esrs/data/ and report how the code uses each one.

    python -m esrs.datacheck        # prints a report; exit code 1 on errors

Every file in esrs/data/ must be read by some part of the code. A file that is
not read is reported as an error.
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import (CAT_SIZES, N_USERS, TAU, N_INTER_MIN, N_INTER_MAX, N_INTER_MEAN, ZIPF_S)
from .data import (DATA_DIR, IGNORED_DERIVED_COLUMNS, load_catalog_csv, prepare_catalog,
                   catalog_check, load_user_histories)

# Every file the code reads, and what reads it.
USED_FILES = {
    "catalog.csv": "product catalog (data.load_catalog_csv, data.prepare_catalog)",
    "users.json": "interaction histories (data.load_user_histories)",
    "user_study_participants.csv": "user study, one row per participant (userstudy.analysis)",
    "user_study_items.csv": "user study, one row per item impression (userstudy.analysis)",
    "user_study_qualitative.csv": "user study, condition-C ratings per item (userstudy.analysis, descriptive)",
}

ERRORS, NOTES = [], []


def _ok(msg):
    print(f"  ok    {msg}")


def _note(msg):
    NOTES.append(msg)
    print(f"  note  {msg}")


def _err(msg):
    ERRORS.append(msg)
    print(f"  ERROR {msg}")


def check_files(data_dir):
    print(f"\n[files] {data_dir}")
    present = {p.name for p in Path(data_dir).iterdir()
               if p.is_file() and not p.name.startswith(".")}
    for name in sorted(set(USED_FILES) - present):
        _err(f"missing file {name}")
    for name in sorted(present - set(USED_FILES)):
        _err(f"file {name} is not read by any code; remove it")
    if set(USED_FILES) <= present and present <= set(USED_FILES):
        _ok(f"all {len(USED_FILES)} files present and each one is read by the code")


def check_catalog(path):
    print("\n[catalog.csv] data.load_catalog_csv() and prepare_catalog()")
    items = load_catalog_csv(path)
    n = len(items)
    counts = pd.Series([it["cat"] for it in items]).value_counts().to_dict()
    if n == sum(CAT_SIZES.values()) and all(counts.get(c) == s for c, s in CAT_SIZES.items()):
        _ok(f"{n} items, category sizes {counts}")
    else:
        _err(f"category sizes {counts} differ from config CAT_SIZES {CAT_SIZES}")
    df = pd.read_csv(path)
    if df["asin"].nunique() == n:
        _ok("every row has a distinct ASIN (Amazon product identifier)")
    else:
        _err("ASIN values are not unique")
    empty_desc = float((df["description"].fillna("").str.strip() == "").mean())
    _note(f"{empty_desc:.1%} of the items have an empty description; the text features then use the title only")
    prepared = prepare_catalog(items)
    chk = catalog_check(prepared, path)
    _ok("item_id 0..n-1 in file order; no missing values in the columns the code reads")
    _note(f"eco-score recomputed from the raw attributes: mean {chk['avg_eco']:.3f}, "
          f"green share (eco > {TAU}) {chk['gir']:.3f}")
    stale = [c for c in IGNORED_DERIVED_COLUMNS if c in df.columns]
    if stale:
        diffs = ", ".join(f"{c} {chk[c + '_max_abs_diff']:.2f}" for c in
                          ("cf_norm", "rm_norm", "ee_norm", "saving") if c + "_max_abs_diff" in chk)
        _note(f"columns {stale} are not used. The values stored in them do not match the values "
              f"recomputed from the raw attributes (max abs difference: {diffs}); pop_s is "
              f"recomputed from the histories")
    eco = np.array([it["eco"] for it in prepared])
    price = np.array([it["price"] for it in prepared])
    _note(f"Pearson correlation of eco-score and price: {np.corrcoef(eco, price)[0, 1]:+.3f}")
    return prepared


def check_users(path, items):
    print("\n[users.json] data.load_user_histories()")
    n_items = len(items)
    inter, lens, primary = load_user_histories(path, n_items=n_items, n_users=N_USERS)
    lens = np.asarray(lens)
    if lens.min() >= N_INTER_MIN and lens.max() <= N_INTER_MAX:
        _ok(f"{len(lens)} users, history length {lens.min()}..{lens.max()} "
            f"(expected range {N_INTER_MIN}..{N_INTER_MAX})")
    else:
        _err(f"history lengths {lens.min()}..{lens.max()} outside {N_INTER_MIN}..{N_INTER_MAX}")
    if abs(lens.mean() - N_INTER_MEAN) < 0.05:
        _ok(f"mean history length {lens.mean():.2f} (expected {N_INTER_MEAN})")
    else:
        _note(f"mean history length {lens.mean():.2f} (expected {N_INTER_MEAN})")
    cat_of = np.array([it["cat"] for it in items])
    by_user = {}
    for u, i in inter:
        by_user.setdefault(u, []).append(i)
    single = sum(len(set(cat_of[v])) == 1 for v in by_user.values())
    n_rep = sum(len(set(v)) < len(v) for v in by_user.values())
    _note(f"{single}/{len(by_user)} users interact with one category only")
    _note(f"{n_rep}/{len(by_user)} histories contain repeated item ids; the candidate sampler "
          f"uses distinct items for the held-out positives")
    # Provenance of the histories: popularity profile over the item index
    counts = np.bincount([i for _, i in inter], minlength=n_items).astype(float)
    start = {c: int(np.where(cat_of == c)[0][0]) for c in CAT_SIZES}
    slopes, rhos = [], []
    for c, size in CAT_SIZES.items():
        v = counts[start[c]:start[c] + size]
        k = np.arange(1, size + 1)
        slopes.append(np.polyfit(np.log(k[:30]), np.log(np.maximum(v[:30], 1)), 1)[0])
        rhos.append(spearmanr(v, k)[0])
    rating_rho = spearmanr(counts, pd.read_csv(path.parent / "catalog.csv")["rating_number"])[0]
    _note("popularity of items in the histories falls with the item index inside each category "
          f"(log-log slope over the first 30 items {np.mean(slopes):.2f}, expected about -{ZIPF_S}; "
          f"Spearman with the index {np.mean(rhos):.2f}) and is unrelated to the Amazon rating "
          f"count (Spearman {rating_rho:+.2f}): the histories are simulated, not recorded")
    eco = np.array([it["eco"] for it in items])
    _note(f"Spearman correlation of eco-score and number of interactions: "
          f"{spearmanr(eco, counts)[0]:+.2f} (the histories favor low-index items, which are "
          f"greener in this catalog; see README.md)")
    return inter, lens


def check_user_study(data_dir, items):
    print("\n[user_study_*.csv] read by esrs.userstudy.analysis (python -m esrs.userstudy.run_analysis)")
    p = pd.read_csv(data_dir / "user_study_participants.csv")
    it = pd.read_csv(data_dir / "user_study_items.csv")
    q = pd.read_csv(data_dir / "user_study_qualitative.csv")
    cond = p["condition"].value_counts().to_dict()
    if len(p) == 150 and all(cond.get(c) == 50 for c in "ABC"):
        _ok("150 participants, 50 per condition")
    else:
        _err(f"condition counts {cond}")
    if len(it) == 150 * 3 * 10:
        _ok("4500 item impressions = 150 participants x 3 tasks x 10 slots")
    else:
        _err(f"item rows {len(it)}")
    if len(q) == 50 * 3 * 10:
        _ok("1500 rows of condition-C ratings = 50 participants x 3 tasks x 10 slots")
    else:
        _err(f"qualitative rows {len(q)}")
    # Link between the study items and the catalog file
    ids = it["item_id"].to_numpy()
    if ids.min() < 0 or ids.max() >= len(items):
        _err("item ids of user_study_items.csv are outside the catalog")
        return
    cat_of = np.array([it_["cat"] for it_ in items])
    eco = np.array([it_["eco"] for it_ in items])
    agree = float((it["item_category"].to_numpy() == cat_of[ids]).mean())
    gap = np.abs(it["eco_score"].to_numpy(float) - eco[ids])
    _note(f"the study item ids point to {len(set(ids.tolist()))} catalog rows; the category of the "
          f"row agrees with the recorded category for {agree:.1%} of the impressions, and the recorded "
          f"eco-score differs from the recomputed one by a median of {np.median(gap):.2f} (max {gap.max():.2f}). "
          f"The study files therefore do not refer to the products of this catalog file; the analysis "
          f"uses the eco-scores as recorded in the study files")


def main(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    print(f"Checking data folder: {data_dir}")
    check_files(data_dir)
    items = check_catalog(data_dir / "catalog.csv")
    check_users(data_dir / "users.json", items)
    check_user_study(data_dir, items)
    print(f"\nSummary: {len(ERRORS)} error(s), {len(NOTES)} note(s)")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    sys.exit(main())
