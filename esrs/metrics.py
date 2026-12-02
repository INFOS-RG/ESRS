"""Candidate sets for the sampled-candidate protocol.

For every user, the held-out positives are drawn from the DISTINCT items of the
user's history, so each user has exactly N_POS_PER_USER positives. The negatives
are drawn uniformly from the items the user never interacted with.

The ranking metrics are computed in offline.py, where the same candidate arrays
are shared by every system.
"""
from __future__ import annotations
import numpy as np

from .config import N_CANDIDATES, N_POS_PER_USER, SEED


def sample_candidates(by_user, n_items, n_pos=N_POS_PER_USER,
                      n_cand=N_CANDIDATES, seed=SEED):
    """Held-out positives and sampled negatives for every user.

    by_user : {user: list of item ids in the interaction history}
    Returns (pos_map, neg_map), two dicts {user: array of item ids}.
    Users with fewer than n_pos + 1 distinct items are skipped.
    """
    rng = np.random.default_rng(seed)
    pos_map, neg_map = {}, {}
    all_items = np.arange(n_items)
    for u, hist in by_user.items():
        hist_arr = np.asarray(hist)
        pool = np.unique(hist_arr)
        if len(pool) < n_pos + 1:
            continue
        pos = rng.choice(pool, size=n_pos, replace=False)
        neg_pool = np.setdiff1d(all_items, hist_arr)
        n_neg = min(n_cand - n_pos, len(neg_pool))
        negs = rng.choice(neg_pool, size=n_neg, replace=False)
        pos_map[u] = pos
        neg_map[u] = negs
    return pos_map, neg_map
