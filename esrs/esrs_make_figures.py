"""Figures for one results folder, plus two schematic figures.

    python -m esrs.esrs_make_figures [results_folder]    (default: esrs/results/offline)

Writes PNG and PDF files to <results_folder>/../figures/ (esrs/results/figures):
    fig_architecture      schematic of the method (no data)
    fig_interface         schematic of the study interface (no data)
    fig_offline_quality   P@10, R@10, NDCG@10 and AvgEco, GIR of the three systems
    fig_alpha_sweep       metrics against alpha on validation users
    fig_category_wise     NDCG@10 and GIR by user category
    fig_user_study        condition means computed from data/user_study_*.csv
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = PKG_DIR / "results" / "offline"
DATA_DIR = PKG_DIR / "data"
DPI = 600

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "dejavuserif"})

COL = {"P": "#c68a00", "R": "#9370db", "NDCG": "#ff5a5f", "eco": "#228b22", "gir": "#1f5fc4",
       "A": "#b0b0b0", "B": "#5cb85c", "C": "#4a86d8"}

_OUT = None          # output folder, set in main()


def save(fig, name):
    fig.savefig(_OUT / f"{name}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(_OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_runs(folder):
    files = sorted(glob.glob(os.path.join(str(folder), "seed*.json")),
                   key=lambda f: int(os.path.basename(f)[4:-5]))
    if not files:
        raise SystemExit(f"No per-seed results found in {folder}")
    runs = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def mean_sd(values):
    v = np.asarray(values, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


# ------------------------------------------------------------------ schematic: method
def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.set_xlim(0, 12.3); ax.set_ylim(0, 8.5); ax.axis("off")

    def box(x, y, w, h, title, body=None, fc="#ffffff", ec="#555555", fs=8.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.1))
        if body is None:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold")
        else:
            ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="center", fontsize=fs, fontweight="bold")
            ax.text(x + w / 2, y + (h - 0.4) / 2 + 0.02, body, ha="center", va="center", fontsize=fs - 0.4, linespacing=1.35)

    def arrow(p, q, ls="-"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0, ls=ls, shrinkA=0, shrinkB=0))

    # stage labels and separators
    for y, a1, b1 in [(7.55, "STEPS 1 AND 2", "Item and user\nrepresentation"), (4.5, "STEP 3", "Sustainability-aware\nranking"),
                      (1.7, "STEP 4", "Explanation\ngeneration"), (0.45, "OUTPUT", "")]:
        ax.text(0.1, y + 0.2, a1, fontsize=8, fontweight="bold", va="center")
        ax.text(0.1, y - 0.25, b1, fontsize=7.5, va="center", color="#444444")
    for y in (6.9, 2.45, 1.0):
        ax.plot([0, 12.0], [y, y], color="#9ec9e2", lw=0.8, ls=(0, (4, 3)))

    # input streams
    ax.text(3.9, 8.35, "USER STREAM (interaction-based)", ha="center", fontsize=8.2, fontweight="bold", color="#2a62b0")
    ax.text(8.9, 8.35, "ITEM STREAM (content- and sustainability-based)", ha="center", fontsize=8.2, fontweight="bold", color="#2f8f3a")
    box(2.4, 7.3, 3.0, 0.85, "Interaction sequence", r"$S^u=(i_1,\ldots,i_n)$", fc="#eef3fb", ec="#8fb0dd")
    box(7.1, 7.3, 3.6, 0.85, "Product catalog $\\mathcal{I}$", "content features $x_i$,\nsustainability attributes", fc="#eef7ee", ec="#9ccc9c")
    box(2.4, 5.75, 3.0, 0.85, "Preference encoder $f$", r"$P^u=f(S^u)\in\mathbb{R}^d$", fc="#eef3fb", ec="#8fb0dd")
    box(6.3, 5.75, 2.2, 0.85, "Item encoder $g$", r"$E^i=g(x_i)$", fc="#eef7ee", ec="#9ccc9c")
    box(8.9, 5.75, 2.9, 0.85, "Sustainability signals", r"$\mathrm{Eco}(i),\ \mathrm{sav}(i),\ \mathrm{pop}_s(i)$", fc="#eef7ee", ec="#9ccc9c")
    arrow((3.9, 7.3), (3.9, 6.6)); arrow((8.9, 7.3), (7.4, 6.6)); arrow((8.9, 7.3), (10.35, 6.6))

    # ranking
    box(3.2, 4.55, 4.0, 0.85, "Relevance", r"$\mathrm{Rel}(u,i)=\cos(P^u,E^i)$", fc="#fdeee2", ec="#e0a36b")
    arrow((3.9, 5.75), (4.6, 5.4)); arrow((7.4, 5.75), (6.4, 5.4))
    box(2.9, 3.25, 4.6, 0.9, "Sustainability-aware scoring",
        r"$\mathrm{Score}(u,i;\alpha)=\alpha\,\mathrm{Rel}(u,i)+(1-\alpha)\,\mathrm{Eco}(i)$", fc="#fdeee2", ec="#e0a36b")
    arrow((5.2, 4.55), (5.2, 4.15))
    # eco-score into scoring (right-hand route)
    ax.plot([11.3, 11.3], [5.75, 3.7], color="#555555", lw=1.0); ax.plot([11.3, 7.9], [3.7, 3.7], color="#555555", lw=1.0)
    arrow((8.1, 3.7), (7.5, 3.7))
    # role of alpha
    ax.add_patch(FancyBboxPatch((8.0, 4.35), 3.0, 1.0, boxstyle="round,pad=0.02", fc="#ffffff", ec="#999999", lw=0.8, ls="--"))
    ax.text(9.5, 5.15, r"Role of $\alpha$", ha="center", fontsize=7.8, fontweight="bold", color="#2a62b0")
    ax.plot([8.4, 10.6], [4.8, 4.8], color="#1b5e8e", lw=3, solid_capstyle="round")
    ax.text(8.25, 4.62, r"$\alpha=1$: relevance", fontsize=6.2, ha="left", va="top")
    ax.text(10.75, 4.62, r"$\alpha=0$: eco-score", fontsize=6.2, ha="right", va="top")
    # top-K
    box(3.2, 2.6, 4.0, 0.5, "Top-$K$ selection:  $R^*(K,\\alpha)=(i_1^*,\\ldots,i_K^*)$", fc="#f1f1f1", ec="#888888", fs=7.8)
    arrow((5.2, 3.25), (5.2, 3.1))

    # explanation module
    box(1.9, 1.1, 7.4, 1.2, "Rule-based explanation generation",
        r"$e_i$ is the first true condition of:" "\n"
        r"Environmental ($\mathrm{Eco}>\theta_{env}$) $\succ$ Economic ($\mathrm{sav}>\theta_{sav}$)" "\n"
        r"$\succ$ Social ($\mathrm{pop}_s>\theta_{pop}$) $\succ$ Transparent (always true)", fc="#fbe9ea", ec="#d48a8d")
    arrow((5.2, 2.6), (5.2, 2.3))
    # same signals (dashed)
    ax.plot([11.8, 11.8], [6.2, 1.7], color="#666666", lw=0.9, ls=(0, (4, 3)))
    ax.plot([11.3, 11.8], [6.2, 6.2], color="#666666", lw=0.9, ls=(0, (4, 3)))
    arrow((11.8, 1.7), (9.2, 1.7), ls=(0, (4, 3)))
    ax.text(12.05, 4.0, "Same signals as in ranking", rotation=90, fontsize=7, va="center", ha="left", color="#444444")
    # output
    box(2.2, 0.1, 6.0, 0.7, "Top-$K$ recommendations with explanations", fc="#efe9f8", ec="#a58bd0", fs=8.0)
    arrow((5.2, 1.1), (5.2, 0.8))
    save(fig, "fig_architecture")


# ------------------------------------------------------------------ schematic: study interface
def fig_interface():
    fig, ax = plt.subplots(figsize=(8, 3.4)); ax.set_xlim(0, 8); ax.set_ylim(-0.3, 3.2); ax.axis("off")

    def card(x, y, title, expl=None):
        ax.add_patch(FancyBboxPatch((x, y), 2.3, 2.55, boxstyle="round,pad=0.02", fc="white", ec="#444", lw=1))
        ax.add_patch(Rectangle((x + 0.2, y + 1.15), 1.9, 1.2, fc="#e4e4e4", ec="#999", lw=0.8))
        ax.text(x + 1.15, y + 1.75, "Product Image", ha="center", va="center", fontsize=8, color="#666")
        ax.text(x + 0.2, y + 0.95, "Product Title", fontsize=8.5, fontweight="bold")
        ax.text(x + 0.2, y + 0.68, "Price", fontsize=8)
        if expl:
            ax.add_patch(Rectangle((x + 0.12, y + 0.06), 2.06, 0.5, fc="#e3f1e3", ec="#6aa66a", lw=0.8))
            ax.text(x + 1.15, y + 0.31, expl, ha="center", va="center", fontsize=6.6)
        ax.text(x + 1.15, y + 2.8, title, ha="center", fontsize=8.5)

    card(0.1, 0.0, "Conditions A and B")
    card(2.65, 0.0, "Condition C", "Produces 30% less CO$_2$\nthan the category median.")
    ax.text(5.4, 2.8, "Procedure", fontsize=9, fontweight="bold", ha="left")
    steps = ["Information and consent page", "Automatic allocation to one condition",
             "Three shopping tasks, in random order\n(10 product cards per task)", "Post-study questionnaire"]
    for i, s in enumerate(steps):
        y = 2.25 - i * 0.72
        ax.add_patch(FancyBboxPatch((5.4, y - 0.24), 2.5, 0.48, boxstyle="round,pad=0.02", fc="#f4f4f4", ec="#777", lw=0.8))
        ax.text(6.65, y, s, ha="center", va="center", fontsize=6.8)
        if i < 3:
            y_top_box_bottom = y - 0.24 - 0.02
            y_next_box_top = (y - 0.72) + 0.24 + 0.02
            ax.annotate("", xy=(6.65, y_next_box_top), xytext=(6.65, y_top_box_bottom),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                                        color="#555", lw=0.9, shrinkA=0, shrinkB=0))
    save(fig, "fig_interface")


# ------------------------------------------------------------------ offline results
def _top(values):
    return float(np.max(values)) if len(values) else 0.0


def fig_offline_quality(R):
    names = ["Std RS", "PostFilter", "ESRS"]
    labels = ["Std RS", "PostFilter", "ESRS"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    w = 0.25
    acc_top = 0.0
    for j, (m, lab, c) in enumerate([("P", "Precision@10", COL["P"]), ("R", "Recall@10", COL["R"]), ("NDCG", "NDCG@10", COL["NDCG"])]):
        mu = [mean_sd([r["test"][s][m] for r in R])[0] for s in names]
        sd = [mean_sd([r["test"][s][m] for r in R])[1] for s in names]
        acc_top = max(acc_top, _top(np.add(mu, sd)))
        ax[0].bar(np.arange(3) + (j - 1) * w, mu, w, yerr=sd, capsize=2, label=lab, color=c)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(labels); ax[0].set_ylim(0, acc_top * 1.25)
    ax[0].set_title("(a) Accuracy Metrics"); ax[0].set_ylabel(f"Mean Over {len(R)} Seeds")
    ax[0].legend(fontsize=7, frameon=False)
    for j, (m, lab, c) in enumerate([("AvgEco", "Avg. eco-score", COL["eco"]), ("GIR", "GIR", COL["gir"])]):
        mu = [mean_sd([r["test"][s][m] for r in R])[0] for s in names]
        sd = [mean_sd([r["test"][s][m] for r in R])[1] for s in names]
        ax[1].bar(np.arange(3) + (j - 0.5) * 0.35, mu, 0.35, yerr=sd, capsize=2, label=lab, color=c)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 1.1)
    ax[1].set_title("(b) Sustainability Metrics"); ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_offline_quality")


def fig_alpha(R):
    al = np.arange(0, 1.01, 0.1)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for m, lab, c, mk in [("AvgEco", "Avg. eco-score", COL["eco"], "^"), ("GIR", "GIR", COL["gir"], "s"),
                          ("P", "Precision@10", COL["P"], "o"), ("NDCG", "NDCG@10", COL["NDCG"], "D")]:
        mu = np.array([mean_sd([r["sweep"]["val"][i][m] for r in R])[0] for i in range(11)])
        sd = np.array([mean_sd([r["sweep"]["val"][i][m] for r in R])[1] for i in range(11)])
        ax.plot(al, mu, marker=mk, ms=4, color=c, label=lab)
        ax.fill_between(al, mu - sd, mu + sd, color=c, alpha=0.12)
    ax.axvline(0.6, color="grey", ls="--", lw=1)
    ax.set_xlabel(r"Trade-off Parameter $\alpha$")
    ax.set_ylabel(f"Mean Over {len(R)} Seeds (Band: $\\pm$1 SD)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_alpha_sweep")


def fig_category(R):
    cats = ["Electronics", "Home", "Clothing"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for k, (m, t) in enumerate([("NDCG", "(a) NDCG@10"), ("GIR", "(b) GIR")]):
        tops = []
        for j, (sname, c, lab) in enumerate([("Std RS", "#b0b0b0", "Std RS"), ("ESRS", "#4a86d8", "ESRS")]):
            mu = [np.mean([r["category"][cc][sname][m] for r in R if r["category"][cc][sname][m] is not None]) for cc in cats]
            tops.append(max(mu))
            ax[k].bar(np.arange(3) + (j - 0.5) * 0.35, mu, 0.35, color=c, label=lab)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(["Electronics", "Home goods", "Clothing"])
        ax[k].set_title(t)
        ax[k].set_ylim(0, 1.05 if m == "GIR" else max(0.05, max(tops) * 1.25))
        ax[k].spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig_category_wise")


# ------------------------------------------------------------------ user study
def user_study_means(data_dir=DATA_DIR):
    """Condition means computed from the user-study CSV files."""
    import pandas as pd
    d = Path(data_dir)
    p = pd.read_csv(d / "user_study_participants.csv")
    it = pd.read_csv(d / "user_study_items.csv")
    g = it[it["is_green"]].groupby("participant_id").agg(c=("clicked", "sum"), s=("clicked", "size"))
    p = p.merge((g["c"] / g["s"]).rename("ctr").reset_index(), on="participant_id", how="left")
    p["PI"] = p[["pi_1", "pi_2", "pi_3"]].mean(axis=1)
    p["Trust"] = p[["t_1", "t_2", "t_3"]].mean(axis=1)
    p["Perceived Transparency"] = p[["tr_1", "tr_2", "tr_3"]].mean(axis=1)
    m = p.groupby("condition")[["ctr", "PI", "Trust", "Perceived Transparency"]].mean()
    out = {"Click-through Rate": tuple(m.loc[c, "ctr"] for c in "ABC")}
    for k in ["PI", "Trust", "Perceived Transparency"]:
        out[{"PI": "Purchase Intention"}.get(k, k)] = tuple(m.loc[c, k] for c in "ABC")
    return out


def fig_user_study():
    means = user_study_means()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 3]})
    c3 = [COL["A"], COL["B"], COL["C"]]
    ax[0].bar(range(3), means["Click-through Rate"], color=c3)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["Std RS", "Sust RS", "ESRS"])
    ax[0].set_ylim(0, 1); ax[0].set_title("(a) Behavior")
    ax[0].set_ylabel("Click-through Rate (Sustainable Items)")
    for i, v in enumerate(means["Click-through Rate"]):
        ax[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    labs = ["Purchase Intention", "Trust", "Perceived Transparency"]
    for gi, lab in enumerate(labs):
        for i, v in enumerate(means[lab]):
            ax[1].bar(gi * 4 + i, v, color=c3[i])
            ax[1].text(gi * 4 + i, v + 0.05, f"{v:.1f}", ha="center", fontsize=7)
    ax[1].set_xticks([1, 5, 9]); ax[1].set_xticklabels(labs)
    ax[1].set_ylim(1, 5.3); ax[1].set_ylabel("Mean Rating (1 to 5)"); ax[1].set_title("(b) Questionnaire Measures")
    ax[1].legend(handles=[Patch(color=c3[0], label="Std RS"), Patch(color=c3[1], label="Sust RS"), Patch(color=c3[2], label="ESRS")],
                 fontsize=7, frameon=False, ncol=3, loc="upper left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_user_study")


def main(argv=None):
    global _OUT
    folder = Path(argv[0]) if argv else DEFAULT_RESULTS
    _OUT = folder.resolve().parent / "figures"
    _OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs(folder)
    fig_architecture()
    fig_interface()
    fig_offline_quality(runs)
    fig_alpha(runs)
    fig_category(runs)
    fig_user_study()
    print(f"Wrote figures to {_OUT}/ from {len(runs)} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
