"""Catalog and data files.

The catalog is data/catalog.csv: 5,000 Amazon products (Amazon Reviews 2023
metadata: title, description, price, store and ratings) with four environmental
attributes per product. The environmental attributes are estimates that were
attached to the products; Amazon metadata contains no such fields.
data/users.json holds the 1,000 simulated interaction histories.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import ECO_WEIGHTS, TAU

DATA_DIR = Path(__file__).resolve().parent / "data"

# Category labels used in data/catalog.csv -> labels used everywhere else
CATALOG_CATEGORY = {"Electronics": "Electronics", "Home Goods": "Home", "Clothing": "Clothing"}

# Columns the code reads. Other columns of catalog.csv are not used (see README.md).
REQUIRED_COLUMNS = ["item_id", "category", "title", "price", "carbon_footprint_raw",
                    "recycled_material_pct", "energy_efficiency_tier", "running_cost"]
# Derived columns that catalog.csv also holds. They are ignored: every derived
# quantity is recomputed from the raw attributes.
IGNORED_DERIVED_COLUMNS = ["cf_norm", "rm_norm", "ee_norm", "saving", "pop_s"]


def _minmax_within(vals, groups):
    """Min-max normalization of vals within each group (0 where the group is constant)."""
    vals = np.asarray(vals, dtype=float)
    out = np.zeros_like(vals, dtype=float)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        v = vals[idx]
        lo, hi = v.min(), v.max()
        out[idx] = 0.0 if hi == lo else (v - lo) / (hi - lo)
    return out


def compute_eco_score(items):
    """Eco = 0.5 cf + 0.3 rm + 0.2 ee with each term min-max normalized within the
    category; cf is inverted because a lower carbon footprint is greener."""
    cats = [it["cat"] for it in items]
    cf = np.array([it["raw_cf"] for it in items])
    rm = np.array([it["raw_rm"] for it in items])
    ee = np.array([it["raw_ee"] for it in items], dtype=float)
    cf_n = 1.0 - _minmax_within(cf, cats)
    rm_n = _minmax_within(rm, cats)
    ee_n = _minmax_within(ee, cats)
    eco = ECO_WEIGHTS[0] * cf_n + ECO_WEIGHTS[1] * rm_n + ECO_WEIGHTS[2] * ee_n
    for i, it in enumerate(items):
        it["eco"] = float(eco[i])
    return items


def _clean_text(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x).strip()


def load_catalog_csv(path=None):
    """Read data/catalog.csv (one row per item, item_id = row index).

    Returns items with the raw environmental attributes (raw_cf, raw_rm, raw_ee) and the
    running cost. Call prepare_catalog() to derive eco, sav and pop_s.
    """
    import pandas as pd
    path = Path(path) if path else DATA_DIR / "catalog.csv"
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    unknown = sorted(set(df["category"]) - set(CATALOG_CATEGORY))
    if unknown:
        raise ValueError(f"{path}: unknown categories {unknown}")
    if not (df["item_id"].to_numpy() == np.arange(len(df))).all():
        raise ValueError(f"{path}: item_id must be 0..n-1 in file order "
                         f"(the interaction file indexes items by position)")
    numeric = ["price", "carbon_footprint_raw", "recycled_material_pct",
               "energy_efficiency_tier", "running_cost"]
    if df[numeric].isna().any().any():
        raise ValueError(f"{path}: missing values in numeric columns {numeric}")

    items = []
    for r in df.to_dict("records"):
        items.append({
            "item_id": int(r["item_id"]),
            "asin": _clean_text(r.get("asin")),
            "cat": CATALOG_CATEGORY[r["category"]],
            "subcategory": _clean_text(r.get("subcategory")),
            "title": _clean_text(r["title"]) or "product",
            "description": _clean_text(r.get("description")),
            "price": float(r["price"]),
            "raw_cf": float(r["carbon_footprint_raw"]),
            "raw_rm": float(r["recycled_material_pct"]),
            "raw_ee": float(r["energy_efficiency_tier"]),
            "run_cost": float(r["running_cost"]),
        })
    return items


def prepare_catalog(items):
    """Derive the eco-score, the estimated saving sav = max(0, median running cost of the
    category - running cost) and a zero placeholder for pop_s, which is filled from the
    histories later (interactions.sustainable_popularity)."""
    compute_eco_score(items)
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["cat"]].append(it["run_cost"])
    med = {c: float(np.median(v)) for c, v in by_cat.items()}
    for it in items:
        it["sav"] = max(0.0, med[it["cat"]] - it["run_cost"])
        it["pop_s"] = 0.0
    return items


def catalog_check(items, path=None):
    """Green share of the recomputed eco-score, and how far the stored derived columns of
    catalog.csv (which the code ignores) are from the recomputed values."""
    import pandas as pd
    path = Path(path) if path else DATA_DIR / "catalog.csv"
    df = pd.read_csv(path)
    cats = [it["cat"] for it in items]
    cf = 1.0 - _minmax_within([it["raw_cf"] for it in items], cats)
    rm = _minmax_within([it["raw_rm"] for it in items], cats)
    ee = _minmax_within([it["raw_ee"] for it in items], cats)
    sav = np.array([it["sav"] for it in items])
    out = {"n_items": len(items),
           "gir": float(np.mean([it["eco"] > TAU for it in items])),
           "avg_eco": float(np.mean([it["eco"] for it in items]))}
    for col, ref in (("cf_norm", cf), ("rm_norm", rm), ("ee_norm", ee), ("saving", sav)):
        if col in df.columns:
            out[f"{col}_max_abs_diff"] = float(np.abs(df[col].to_numpy(float) - ref).max())
    return out


def load_user_histories(path=None, n_items=None, n_users=None):
    """Interaction histories (data/users.json).

    Returns (interactions, user_lens, primary_category): interactions is a list of
    (user_id, item_id) tuples. Repeated item ids inside one history are kept.
    """
    import json
    path = Path(path) if path else DATA_DIR / "users.json"
    with open(path, "r", encoding="utf-8") as fh:
        users = json.load(fh)
    if n_users is not None and len(users) != n_users:
        raise ValueError(f"{path}: {len(users)} users, expected {n_users}")
    interactions, lens, primary = [], [], []
    for expected_id, rec in enumerate(users):
        if int(rec["user_id"]) != expected_id:
            raise ValueError(f"{path}: user_id must be 0..n-1 in file order")
        hist = [int(i) for i in rec["interactions"]]
        if n_items is not None and hist and (min(hist) < 0 or max(hist) >= n_items):
            raise ValueError(f"{path}: item id out of range for user {expected_id}")
        interactions.extend((expected_id, i) for i in hist)
        lens.append(len(hist))
        primary.append(rec.get("primary_category"))
    return interactions, np.asarray(lens), primary
