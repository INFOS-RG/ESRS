"""Sustainable popularity pop_s(i) from the interaction histories."""
from __future__ import annotations
from collections import defaultdict
import numpy as np

from .config import TAU


def sustainable_popularity(items, interactions, tau=TAU):
    """pop_s(i) = interactions with item i by sustainability-oriented users, normalized
    by the maximum over the items of the same category. A user is sustainability-oriented
    when at least 30% of the history items are green (eco > tau)."""
    by_user = defaultdict(list)
    for u, i in interactions:
        by_user[u].append(i)

    green_users = {
        u for u, its in by_user.items()
        if np.mean([items[i]["eco"] > tau for i in its]) >= 0.30
    }
    print(f"[pop] sustainability-oriented users: {len(green_users)}/{len(by_user)}")

    counts = defaultdict(int)
    for u, i in interactions:
        if u in green_users:
            counts[i] += 1

    by_cat = defaultdict(list)
    for idx, it in enumerate(items):
        by_cat[it["cat"]].append(idx)
    for cat, idxs in by_cat.items():
        m = max((counts[i] for i in idxs), default=1) or 1
        for i in idxs:
            items[i]["pop_s"] = counts[i] / m
    return items
