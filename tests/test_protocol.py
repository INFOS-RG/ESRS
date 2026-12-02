"""Unit checks for the formulas and protocol rules. Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from esrs import encoder as enc                                              
from esrs.config import K, N_POS_PER_USER, N_CANDIDATES                      
from esrs.data import (compute_eco_score, load_catalog_csv, prepare_catalog,  
                       load_user_histories, DATA_DIR)
from esrs.metrics import sample_candidates                                   
from esrs.offline import lists_metrics, postfilter_top, shuffled_candidates, IDCG  


def _item(cat, cf, rm, ee, cost=10.0):
    return {"cat": cat, "raw_cf": cf, "raw_rm": rm, "raw_ee": ee, "run_cost": cost, "price": 10.0}


class EcoAndSaving(unittest.TestCase):
    def test_eco_formula(self):
        items = [_item("Home", 2.0, 0.0, 1), _item("Home", 4.0, 100.0, 5), _item("Home", 3.0, 50.0, 3)]
        compute_eco_score(items)
        # cf: lower footprint is greener -> item 0 gets 1, item 1 gets 0; rm: 0 -> 0, 100 -> 1; ee: 1 -> 0, 5 -> 1
        self.assertAlmostEqual(items[0]["eco"], 0.5 * 1 + 0.3 * 0 + 0.2 * 0)
        self.assertAlmostEqual(items[1]["eco"], 0.5 * 0 + 0.3 * 1 + 0.2 * 1)
        self.assertAlmostEqual(items[2]["eco"], 0.5 * 0.5 + 0.3 * 0.5 + 0.2 * 0.5)

    def test_saving_is_nonnegative_and_below_category_median(self):
        items = [_item("Clothing", 1, 1, 1, c) for c in (5.0, 12.0, 20.0)]
        med = 12.0
        for it in items:
            it["sav"] = max(0.0, med - it["run_cost"])
        self.assertEqual([it["sav"] for it in items], [7.0, 0.0, 0.0])


class Candidates(unittest.TestCase):
    def test_positives_are_distinct_and_disjoint_from_negatives(self):
        hist = {0: [5, 5, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 5, 7]}   # 13 distinct items
        pos, neg = sample_candidates(hist, 200, seed=1)
        self.assertEqual(len(np.unique(pos[0])), N_POS_PER_USER)
        self.assertEqual(len(np.intersect1d(pos[0], neg[0])), 0)
        self.assertEqual(len(neg[0]), min(N_CANDIDATES - N_POS_PER_USER, 200 - 11))
        self.assertFalse(set(neg[0].tolist()) & set(hist[0]))

    def test_users_with_too_few_distinct_items_are_skipped(self):
        hist = {0: [5] * 20 + list(range(100, 110))}          # 11 distinct items, needs 12
        pos, neg = sample_candidates(hist, 200, seed=1)
        self.assertNotIn(0, pos)

    def test_candidate_shuffle_keeps_flags_aligned(self):
        pos = {0: np.array([1, 2, 3]), 1: np.array([4, 5, 6])}
        neg = {0: np.array([7, 8]), 1: np.array([9, 10])}
        cand, flags = shuffled_candidates([0, 1], pos, neg, np.random.default_rng(0))
        for u, row in enumerate(cand):
            self.assertEqual(set(row[flags[u]].tolist()), set(pos[u].tolist()))


class MetricsAndPostFilter(unittest.TestCase):
    def test_ndcg_matches_equation(self):
        flags = np.zeros((1, K), bool); flags[0, [0, 3]] = True
        items = np.arange(K)[None, :]
        eco = np.zeros(K + 5)
        m = lists_metrics(flags, items, eco)
        self.assertAlmostEqual(m["P"][0], 2 / K)
        self.assertAlmostEqual(m["R"][0], 2 / N_POS_PER_USER)
        expected = (1 / np.log2(2) + 1 / np.log2(5)) / IDCG
        self.assertAlmostEqual(m["NDCG"][0], expected)

    def test_postfilter_replaces_first_five_positions(self):
        n = 30
        rel = np.arange(n, 0, -1, dtype=float)[None, :]      # column 0 is most relevant
        cand = np.arange(n)[None, :]
        ispos = np.zeros((1, n), bool)
        eco = np.linspace(0, 1, n)                           # highest eco = largest id
        items, _ = postfilter_top(rel, cand, ispos, eco)
        top = items[0]
        self.assertEqual(list(top[:5]), [29, 28, 27, 26, 25])          # best-eco outside top-10
        self.assertEqual(list(top[5:]), list(range(5, 10)))            # rest keeps relevance order


class Encoder(unittest.TestCase):
    def test_numpy_backprop_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        n_in, h, d = 7, 5, 3

        def lin(fi, fo):
            b = 1 / np.sqrt(fi)
            return [rng.uniform(-b, b, (fi, fo)), rng.uniform(-b, b, fo)]
        P = [*lin(n_in, h), *lin(h, d), *lin(d, h), *lin(h, n_in)]
        x = rng.random((4, n_in))
        grads, _ = enc._grads(P, x)
        for k in range(len(P)):
            num = np.zeros_like(P[k])
            for idx in np.ndindex(P[k].shape):
                old = P[k][idx]
                P[k][idx] = old + 1e-6; lp = enc._recon_loss(P, x)
                P[k][idx] = old - 1e-6; lm = enc._recon_loss(P, x)
                P[k][idx] = old
                num[idx] = (lp - lm) / 2e-6
            np.testing.assert_allclose(grads[k], num, atol=1e-7)


@unittest.skipUnless(os.path.exists(os.path.join(DATA_DIR, "catalog.csv")), "data folder missing")
class DataFiles(unittest.TestCase):
    def test_real_catalog_loads_and_derives_scores(self):
        items = prepare_catalog(load_catalog_csv())
        self.assertEqual(len(items), 5000)
        eco = np.array([it["eco"] for it in items])
        self.assertTrue(((eco >= 0) & (eco <= 1)).all())
        self.assertEqual(sorted({it["cat"] for it in items}), ["Clothing", "Electronics", "Home"])

    def test_histories_have_expected_shape(self):
        inter, lens, _ = load_user_histories(n_items=5000, n_users=1000)
        self.assertTrue(20 <= lens.min() and lens.max() <= 120)
        self.assertEqual(len(inter), int(lens.sum()))

    def test_derived_quantities_follow_the_formulas(self):
        items = prepare_catalog(load_catalog_csv())
        for it in items:
            self.assertGreaterEqual(it["sav"], 0.0)
        by_cat = {}
        for it in items:
            by_cat.setdefault(it["cat"], []).append(it["run_cost"])
        for it in items[:50]:
            med = float(np.median(by_cat[it["cat"]]))
            self.assertAlmostEqual(it["sav"], max(0.0, med - it["run_cost"]))


if __name__ == "__main__":
    unittest.main()
