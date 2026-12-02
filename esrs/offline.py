"""Offline experiment core: the sampled-candidate protocol for one seed.

run_seed(seed) runs the whole protocol on data/catalog.csv and data/users.json: item
encoder, 70/15/15 user split, candidate sets, all systems, the alpha sweep, the
relevance-source and robustness analyses, and the full-catalog ranking. It returns a
dict; esrs_offline_multiseed.py stores it as one JSON file per seed.

Item encoder: an autoencoder trained for this seed on the item features (a second one,
without the three sustainability inputs, is trained for the ablation).

Ranking ties are broken by a per-user random permutation of the candidates, so no system
gains from the position of the held-out positives in the candidate array.
"""
from __future__ import annotations
import contextlib
import io
import time
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from scipy.sparse.linalg import svds

from .config import (N_USERS, D_EMB, TAU, K, ALPHA, N_POS_PER_USER,
                     THETA_SAV, THETA_POP)
from .data import (load_catalog_csv, prepare_catalog, load_user_histories,
                   _minmax_within)
from .interactions import sustainable_popularity
from .encoder import build_item_features, train_encoder, BACKEND
from .profiles import build_user_profiles
from .metrics import sample_candidates
from .explanations import assign_explanation_type

ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]
DISC = 1.0 / np.log2(np.arange(2, K + 2))
IDCG = float(DISC[:min(K, N_POS_PER_USER)].sum())
CATS = ["Electronics", "Home", "Clothing"]          # order used in the result files


# ---------------------------------------------------------------------------
# Metrics and rankers (all operate on candidate arrays of shape (U, C))
# ---------------------------------------------------------------------------
def unit(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def lists_metrics(flags, items, eco, tau=TAU):
    """flags (U,K) bool: list entry is a held-out positive; items (U,K) item ids."""
    hits = flags.sum(1)
    return {
        "P": hits / K,
        "R": hits / N_POS_PER_USER,
        "NDCG": (flags * DISC[None, :]).sum(1) / IDCG,
        "AvgEco": eco[items].mean(1),
        "GIR": (eco[items] > tau).mean(1),
    }


def top_k(S, cand, ispos):
    """Top-K of each row of S (U,C); returns item ids and positive flags, (U,K) each."""
    order = np.argsort(-S, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(cand, order, 1), np.take_along_axis(ispos, order, 1)


def postfilter_top(rel, cand, ispos, eco, swap=5):
    """PostFilter: keep the Std RS ranking, but replace its first
    `swap` positions with the candidates of highest eco-score that are not in the list."""
    order = np.argsort(-rel, axis=1, kind="stable")
    top = order[:, :K].copy()
    for u in range(rel.shape[0]):
        rest = order[u, K:]
        rest = rest[np.argsort(-eco[cand[u, rest]], kind="stable")]
        top[u, :swap] = rest[:swap]
    return np.take_along_axis(cand, top, 1), np.take_along_axis(ispos, top, 1)


def mm_rows(X):
    lo = X.min(1, keepdims=True)
    hi = X.max(1, keepdims=True)
    return (X - lo) / (hi - lo + 1e-9)


def agg(m):
    return {k: float(np.mean(v)) for k, v in m.items()}


def shuffled_candidates(users, pos_map, neg_map, rng):
    """(U, C) candidate ids and positive flags with independent column order per user."""
    C, F = [], []
    for u in users:
        c = np.concatenate([pos_map[u], neg_map[u]])
        f = np.r_[np.ones(len(pos_map[u]), bool), np.zeros(len(neg_map[u]), bool)]
        perm = rng.permutation(len(c))
        C.append(c[perm])
        F.append(f[perm])
    return np.stack(C), np.stack(F)


# ---------------------------------------------------------------------------
# World: catalog, histories and sustainability signals for one run
# ---------------------------------------------------------------------------
def make_world():
    """Return (items, interactions, user_lens) with eco, sav and pop_s set."""
    items = prepare_catalog(load_catalog_csv())
    inter, lens, _ = load_user_histories(n_items=len(items), n_users=N_USERS)
    lens = np.asarray(lens)
    with contextlib.redirect_stdout(io.StringIO()):
        items = sustainable_popularity(items, inter)
    return items, inter, lens


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------
def run_seed(seed, ablation=True):
    """Run the full offline experiment for one seed and return the result dict."""
    t0 = time.time()
    items, inter, user_lens = make_world()
    n_items = len(items)
    eco = np.asarray([it["eco"] for it in items], np.float32)
    cat_of = np.array([CATS.index(it["cat"]) for it in items])
    price = np.array([it["price"] for it in items])
    sav = np.array([it["sav"] for it in items])
    pops = np.array([it["pop_s"] for it in items])
    green = eco > TAU

    rng = np.random.default_rng(seed)             # user split
    res = {"seed": seed, "encoder_backend": BACKEND}

    # ---- dataset statistics ----------------------------------------------------
    by_user = defaultdict(list)
    for u, i in inter:
        by_user[u].append(i)
    item_counts = np.bincount([i for _, i in inter], minlength=n_items)
    inter_cat = np.bincount(cat_of[[i for _, i in inter]], minlength=3)
    n_green_users = sum(1 for its in by_user.values() if np.mean(green[its]) >= 0.30)
    distinct_per_user = [len(set(v)) for v in by_user.values()]
    res["stats"] = {
        "items": [int((cat_of == c).sum()) for c in range(3)],
        "interactions_by_cat": inter_cat.tolist(),
        "interactions": len(inter),
        "avg_eco_by_cat": [float(eco[cat_of == c].mean()) for c in range(3)],
        "gir_by_cat": [float(green[cat_of == c].mean()) for c in range(3)],
        "avg_eco": float(eco.mean()), "gir": float(green.mean()),
        "q75": float(np.quantile(eco, .75)),
        "corr_eco_price": float(np.corrcoef(eco, price)[0, 1]),
        "spearman_eco_interactions": float(spearmanr(eco, item_counts)[0]),
        "spearman_price_interactions": float(spearmanr(price, item_counts)[0]),
        "spearman_eco_index_by_cat": [float(spearmanr(eco[cat_of == c], np.arange((cat_of == c).sum()))[0])
                                      for c in range(3)],
        "share_items_interacted": float((item_counts > 0).mean()),
        "n_green_users": int(n_green_users),
        "min_len": int(user_lens.min()), "max_len": int(user_lens.max()),
        "min_distinct_items": int(min(distinct_per_user)),
        "max_sav_by_cat": [float(sav[cat_of == c].max()) for c in range(3)],
        "share_sav_gt_theta": float((sav > THETA_SAV).mean()),
        "share_pops_gt_theta": float((pops > THETA_POP).mean()),
        "share_sav_gt_theta_among_green": float((sav[green] > THETA_SAV).mean()),
    }

    # ---- item encoder(s) ---------------------------------------------------------
    X = build_item_features(items)
    E = train_encoder(X, d=D_EMB, seed=seed, verbose=False)
    Ens = None
    if ablation:                                  # drop the three sustainability inputs
        Xns = X.copy()
        Xns[:, 4:7] = 0.0
        Ens = train_encoder(Xns, d=D_EMB, seed=seed, verbose=False)
    En = unit(E)
    Ensn = unit(Ens) if Ens is not None else None

    # ---- user split 70/15/15 and candidate sets ------------------------------------
    perm = rng.permutation(N_USERS)
    tr_u, va_u, te_u = perm[:700], perm[700:850], perm[850:]
    full_hist = defaultdict(list)
    for u, i in inter:
        full_hist[u].append(i)
    pos_map, neg_map = sample_candidates(full_hist, n_items, seed=seed)
    users_ok = set(pos_map)
    va_u = np.array([u for u in va_u if u in users_ok])
    te_u = np.array([u for u in te_u if u in users_ok])
    exclude = {u: set(p.tolist()) for u, p in pos_map.items()}
    P, _ = build_user_profiles(inter, E, N_USERS, exclude=exclude)
    Pns = build_user_profiles(inter, Ens, N_USERS, exclude=exclude)[0] if Ens is not None else None
    res["split"] = {"train": 700, "val": int(len(va_u)), "test": int(len(te_u))}

    # history matrices (held-out positives removed) and training-user statistics
    rows, cols = [], []
    for u, its in full_hist.items():
        ex = exclude.get(u, set())
        for i in set(its):
            if i not in ex:
                rows.append(u); cols.append(i)
    H = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N_USERS, n_items))
    rows_tr, cols_tr = [], []
    for u in tr_u:
        for i in set(full_hist[u]):
            rows_tr.append(u); cols_tr.append(i)
    Htr = csr_matrix((np.ones(len(rows_tr), np.float32), (rows_tr, cols_tr)),
                     shape=(N_USERS, n_items))
    pop = np.asarray(Htr.sum(0)).ravel().astype(np.float32)
    _, _, Vt = svds(Htr[tr_u].astype(np.float64), k=32)
    V = Vt.T.astype(np.float32)                   # item factors from training users
    Uemb = np.asarray(H @ V)                      # fold-in of every user from history

    cand_rng = np.random.default_rng(seed + 1000)
    cand_te, pos_te = shuffled_candidates(te_u, pos_map, neg_map, cand_rng)
    cand_va, pos_va = shuffled_candidates(va_u, pos_map, neg_map, cand_rng)

    def rel_content(users, cand, Pm, Em):
        return np.einsum("ud,ucd->uc", Pm[users], Em[cand])

    def systems(rel, cand, ispos):
        """Std RS, PostFilter and ESRS (alpha = 0.6) per-user metric vectors."""
        ecoc = eco[cand]
        out = {}
        it_, fl = top_k(rel, cand, ispos)
        out["Std RS"] = lists_metrics(fl, it_, eco)
        it_, fl = postfilter_top(rel, cand, ispos, eco)
        out["PostFilter"] = lists_metrics(fl, it_, eco)
        it_, fl = top_k(ALPHA * rel + (1 - ALPHA) * ecoc, cand, ispos)
        out["ESRS"] = lists_metrics(fl, it_, eco)
        return out, it_

    # ---- main comparison on TEST users --------------------------------------------
    rel_te = rel_content(te_u, cand_te, P, En)
    per_sys, top_es = systems(rel_te, cand_te, pos_te)
    res["test"] = {s: agg(m) for s, m in per_sys.items()}
    res["peruser"] = {s: {k: v.tolist() for k, v in m.items()} for s, m in per_sys.items()}

    # ---- alpha sweep on VALIDATION and TEST users ------------------------------------
    rel_va = rel_content(va_u, cand_va, P, En)
    sweep = {"val": [], "test": []}
    for name, rel, cand, ispos in (("val", rel_va, cand_va, pos_va),
                                   ("test", rel_te, cand_te, pos_te)):
        ecoc = eco[cand]
        for a in ALPHAS:
            it_, fl = top_k(a * rel + (1 - a) * ecoc, cand, ispos)
            sweep[name].append({"alpha": a, **agg(lists_metrics(fl, it_, eco))})
    res["sweep"] = sweep

    # ---- category of each test user (most items in history) ------------------------------
    prim = np.array([np.bincount(cat_of[full_hist[u]], minlength=3).argmax() for u in te_u])
    res["category"] = {}
    for c in range(3):
        sel = prim == c
        res["category"][CATS[c]] = {
            "n": int(sel.sum()),
            "Std RS": {k: float(v[sel].mean()) if sel.any() else None for k, v in per_sys["Std RS"].items()},
            "ESRS": {k: float(v[sel].mean()) if sel.any() else None for k, v in per_sys["ESRS"].items()},
        }

    # ---- explanation types of the lists ------------------------------------------------
    def type_shares(top_items):
        counts = defaultdict(int)
        for row in top_items:
            for i in row:
                counts[assign_explanation_type(items[int(i)])] += 1
        tot = sum(counts.values())
        return {k: v / tot for k, v in counts.items()}
    res["expl_types"] = type_shares(top_es)
    std_items, _ = top_k(rel_te, cand_te, pos_te)
    res["expl_types_std"] = type_shares(std_items)

    # ---- relevance sources (test users) ---------------------------------------------------
    cand = cand_te
    ecoc = eco[cand]
    relP = pop[cand]
    relM = np.einsum("uk,uck->uc", Uemb[te_u], V[cand])
    src = {}
    for name, r, scale in (("Content (raw cosine)", rel_te, False),
                           ("Content (per-user min-max)", rel_te, True),
                           ("Popularity", relP, True),
                           ("Matrix factorization", relM, True)):
        rr = mm_rows(r) if scale else r
        it_, fl = top_k(rr, cand, pos_te)
        a = agg(lists_metrics(fl, it_, eco))
        it_, fl = top_k(ALPHA * rr + (1 - ALPHA) * ecoc, cand, pos_te)
        b = agg(lists_metrics(fl, it_, eco))
        src[name] = {"rel_only": a, "alpha06": b}
    res["sources"] = src

    # ---- control: eco-score permuted within category -------------------------------------------
    # In data/catalog.csv the eco-score is associated with the item index, and the histories
    # favor low-index items. The permutation keeps the eco-score distribution of every
    # category but removes its association with the histories. The content relevance of the
    # control uses the encoder without sustainability inputs, so that no eco information
    # reaches the relevance term. The lists with alpha = 0.6 then differ from the
    # relevance-only lists only through the permuted eco-score.
    prng = np.random.default_rng(seed + 2000)
    eco_perm = eco.copy()
    for c in range(3):
        idx = np.where(cat_of == c)[0]
        eco_perm[idx] = eco[prng.permutation(idx)]
    ecoc_p = eco_perm[cand]
    relC = rel_content(te_u, cand, Pns, Ensn) if Ensn is not None else rel_te
    ctl = {}
    for name, r, scale in (("Content (no sustainability inputs)", relC, False),
                           ("Popularity", relP, True),
                           ("Matrix factorization", relM, True)):
        rr = mm_rows(r) if scale else r
        it_, fl = top_k(rr, cand, pos_te)
        a = agg(lists_metrics(fl, it_, eco_perm))
        it_, fl = top_k(ALPHA * rr + (1 - ALPHA) * ecoc_p, cand, pos_te)
        b = agg(lists_metrics(fl, it_, eco_perm))
        ctl[name] = {"rel_only": a, "alpha06": b}
    res["control_eco_permuted"] = ctl

    # ---- encoder without sustainability inputs ----------------------------------------------
    if Ensn is not None:
        relN = rel_content(te_u, cand, Pns, Ensn)
        it_, fl = top_k(relN, cand, pos_te)
        a = agg(lists_metrics(fl, it_, eco))
        it_, fl = top_k(ALPHA * relN + (1 - ALPHA) * ecoc, cand, pos_te)
        res["enc_no_sust"] = {"rel_only": a, "alpha06": agg(lists_metrics(fl, it_, eco))}
    else:
        res["enc_no_sust"] = None

    # ---- eco-weight sensitivity (green = upper quartile of that eco variant) ------------------
    raw_cf = np.array([it["raw_cf"] for it in items])
    raw_rm = np.array([it["raw_rm"] for it in items])
    raw_ee = np.array([it["raw_ee"] for it in items], float)
    cfn = 1.0 - _minmax_within(raw_cf, cat_of)
    rmn = _minmax_within(raw_rm, cat_of)
    een = _minmax_within(raw_ee, cat_of)
    wsens = {}
    for name, w in (("0.5/0.3/0.2 (default)", (0.5, 0.3, 0.2)), ("equal", (1/3, 1/3, 1/3)),
                    ("0.2/0.3/0.5", (0.2, 0.3, 0.5)), ("carbon only", (1.0, 0.0, 0.0))):
        ecow = (w[0] * cfn + w[1] * rmn + w[2] * een).astype(np.float32)
        tq = float(np.quantile(ecow, .75))
        it_, fl = top_k(rel_te, cand, pos_te)
        a = agg(lists_metrics(fl, it_, ecow, tq))
        it_, fl = top_k(ALPHA * rel_te + (1 - ALPHA) * ecow[cand], cand, pos_te)
        b = agg(lists_metrics(fl, it_, ecow, tq))
        wsens[name] = {"rel_only": a, "alpha06": b, "tau_q75": tq}
    res["eco_weights"] = wsens

    # ---- full-catalog ranking (test users) ---------------------------------------------------
    flags_s, items_s, flags_e, items_e = [], [], [], []
    for u in te_u:
        r = En @ P[u]
        hist_mask = np.zeros(n_items, bool)
        hist_mask[list(set(full_hist[u]) - exclude.get(u, set()))] = True
        s_std = np.where(hist_mask, -np.inf, r)
        s_es = np.where(hist_mask, -np.inf, ALPHA * r + (1 - ALPHA) * eco)
        for s, fl, it in ((s_std, flags_s, items_s), (s_es, flags_e, items_e)):
            top = np.argpartition(-s, K)[:K]
            top = top[np.argsort(-s[top])]
            fl.append(np.isin(top, pos_map[u]))
            it.append(top)
    res["full_catalog"] = {
        "Std RS": agg(lists_metrics(np.array(flags_s), np.array(items_s), eco)),
        "ESRS": agg(lists_metrics(np.array(flags_e), np.array(items_e), eco)),
    }

    # ---- inference time for one user (score all items, top-K, explanations) -------------------
    u = te_u[0]
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        r = En @ P[u]
        s = ALPHA * r + (1 - ALPHA) * eco
        top = np.argpartition(-s, K)[:K]
        top = top[np.argsort(-s[top])]
        _ = [(int(i), assign_explanation_type(items[int(i)])) for i in top]
        ts.append((time.perf_counter() - t) * 1000)
    res["inference_ms_median"] = float(np.median(ts))
    res["runtime_s"] = time.time() - t0
    return res
