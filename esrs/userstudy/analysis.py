"""Statistical analysis of the ESRS user study.

Input, exactly one of:
    --data DIR   folder with user_study_participants.csv and user_study_items.csv
                 (and user_study_qualitative.csv when present). Default: the
                 esrs/data folder of this package.
    --db FILE    SQLite database written by app.py. Opened read-only.

Definitions:
    CTR_p      clicks on green items / green items shown to participant p over
               the three tasks, green = eco_score > TAU. Undefined (0/0) when no
               green item was shown; such participants are left out of the CTR
               tests and counted in the output.
    PI, Trust, Transparency
               mean of the construct's three 5-point Likert items.
    Tests      two-sample t-tests for B vs A, C vs B and C vs A. Student's t
               (equal variances) is the primary test and Welch's t is printed as
               a sensitivity check. Bonferroni threshold 0.05 / 3. Cohen's d uses
               the pooled standard deviation.

The output describes the data it is given.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..config import TAU
from .store import SCHEMA_VERSION

CONDITIONS = ("A", "B", "C")
PAIRS = (("B", "A"), ("C", "B"), ("C", "A"))
ALPHA = 0.05
BONF_ALPHA = ALPHA / len(PAIRS)                       # 0.0167

CTR = "CTR (sustainable items)"
CONSTRUCTS = {                                        # construct -> item keys
    "Purchase Intention": ("PI1", "PI2", "PI3"),
    "Trust": ("T1", "T2", "T3"),
    "Perceived Transparency": ("Tr1", "Tr2", "Tr3"),
}
METRICS = (CTR, *CONSTRUCTS)
EXPLORATORY = {"Persuasiveness": "Pe", "Specificity": "Sp",
               "Coherence": "Co", "Fidelity": "Fi"}   # condition C only, not tested
ITEM_KEYS = [k for keys in CONSTRUCTS.values() for k in keys] + list(EXPLORATORY.values())

DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PARTICIPANTS = "user_study_participants.csv"
CSV_ITEMS = "user_study_items.csv"
CSV_QUALITATIVE = "user_study_qualitative.csv"
# participant columns of the CSV file -> item keys (*_part columns hold one value per participant)
CSV_ITEM_COLUMNS = {"pi_1": "PI1", "pi_2": "PI2", "pi_3": "PI3",
                    "t_1": "T1", "t_2": "T2", "t_3": "T3",
                    "tr_1": "Tr1", "tr_2": "Tr2", "tr_3": "Tr3",
                    "pe_part": "Pe", "sp_part": "Sp", "co_part": "Co", "fi_part": "Fi"}


@dataclass
class Study:
    kind: str                       # "csv" or "db"
    source: str                     # where the data came from
    people: pd.DataFrame            # one row per analysed (completed) participant
    impressions: pd.DataFrame       # one row per (participant, task, item) shown
    qualitative: pd.DataFrame | None = None   # CSV only: per-item C ratings
    n_unfinished: int = 0           # DB only: started, never submitted (excluded)
    n_orphan_clicks: int = 0        # DB only: clicks without a matching impression


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_csv(data_dir):
    part_path = os.path.join(data_dir, CSV_PARTICIPANTS)
    item_path = os.path.join(data_dir, CSV_ITEMS)
    for path in (part_path, item_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing file: {path}")

    raw = pd.read_csv(part_path)
    people = pd.DataFrame({
        "participant_id": raw["participant_id"].astype(str),
        "condition": raw["condition"].astype(str).str.strip(),
        "age": pd.to_numeric(raw["age"], errors="coerce"),
        "gender": raw["gender"].astype(str).str.strip().str.lower(),
        "country": raw["country"].astype(str).str.strip(),
    })
    for col, key in CSV_ITEM_COLUMNS.items():
        people[key] = pd.to_numeric(raw[col], errors="coerce")

    items = pd.read_csv(item_path)
    impressions = pd.DataFrame({
        "participant_id": items["participant_id"].astype(str),
        "condition": items["condition"].astype(str).str.strip(),
        "task_id": items["task_id"].astype(str),
        "item_id": items["item_id"].astype(str),
        "position": items["item_slot"],
        "eco_score": items["eco_score"].astype(float),
        "is_green": items["is_green"].astype(bool),
        "explanation_type": items["explanation_type"].astype(str).str.strip().str.lower(),
        "clicked": items["clicked"].astype(int),
    })

    qual = None
    qual_path = os.path.join(data_dir, CSV_QUALITATIVE)
    if os.path.isfile(qual_path):
        qual = pd.read_csv(qual_path)
        qual["participant_id"] = qual["participant_id"].astype(str)

    try:   # show a path relative to the working directory when possible
        shown = Path(data_dir).resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        shown = data_dir
    return Study(kind="csv", source=f"CSV files in {shown}",
                 people=people, impressions=impressions, qualitative=qual)


def load_db(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no database at {path}")
    # mode=ro: the analysis never creates or changes a database file
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(f"{path} has schema version {version}; "
                             f"this analysis needs version {SCHEMA_VERSION}")
        part = pd.read_sql_query("SELECT * FROM participants", con)
        imp = pd.read_sql_query(
            "SELECT i.pid, p.condition, i.task_id, i.item_id, i.position, "
            "       i.eco_score, i.was_green, i.explanation_type, "
            "       CASE WHEN c.pid IS NULL THEN 0 ELSE 1 END AS clicked "
            "FROM impressions i "
            "JOIN participants p ON p.pid = i.pid "
            "LEFT JOIN clicks c ON c.pid = i.pid AND c.task_id = i.task_id "
            "                  AND c.item_id = i.item_id", con)
        orphans = con.execute(
            "SELECT COUNT(*) FROM clicks c WHERE NOT EXISTS ("
            "  SELECT 1 FROM impressions i WHERE i.pid = c.pid "
            "  AND i.task_id = c.task_id AND i.item_id = c.item_id)").fetchone()[0]
        resp = pd.read_sql_query("SELECT pid, item_key, value FROM responses", con)
    finally:
        con.close()

    if len(resp):
        wide_resp = resp.pivot(index="pid", columns="item_key", values="value").reset_index()
        people = part.merge(wide_resp, on="pid", how="left")
    else:
        people = part.copy()
    for key in ITEM_KEYS:
        if key not in people.columns:
            people[key] = np.nan

    finished = people["finished_at"].notna()
    n_unfinished = int((~finished).sum())
    people = people[finished].copy()
    people = pd.DataFrame({
        "participant_id": people["pid"].astype(str),
        "condition": people["condition"].astype(str),
        "age": pd.to_numeric(people["age"], errors="coerce"),
        "gender": people["gender"].str.strip().str.lower(),
        "country": people["country"].str.strip(),
        **{key: pd.to_numeric(people[key], errors="coerce") for key in ITEM_KEYS},
    })

    impressions = pd.DataFrame({
        "participant_id": imp["pid"].astype(str),
        "condition": imp["condition"].astype(str),
        "task_id": imp["task_id"],
        "item_id": imp["item_id"].astype(str),
        "position": imp["position"],
        "eco_score": imp["eco_score"],
        "is_green": imp["was_green"].astype(bool),
        "explanation_type": imp["explanation_type"].fillna("none").str.strip().str.lower(),
        "clicked": imp["clicked"].astype(int),
    })
    impressions = impressions[impressions["participant_id"].isin(people["participant_id"])]

    return Study(kind="db", source=f"SQLite database {path}", people=people,
                 impressions=impressions, n_unfinished=n_unfinished,
                 n_orphan_clicks=int(orphans))


# ---------------------------------------------------------------------------
# Participant-level table: constructs and CTR
# ---------------------------------------------------------------------------
def participant_table(study):
    people = study.people.copy()
    for name, keys in CONSTRUCTS.items():
        # skipna=False: a construct is missing if any of its items is missing
        people[name] = people[list(keys)].astype(float).mean(axis=1, skipna=False)

    green = study.impressions[study.impressions["is_green"]]
    per_p = (green.groupby("participant_id")
             .agg(green_shown=("clicked", "size"), green_clicks=("clicked", "sum")))
    people = people.merge(per_p, left_on="participant_id", right_index=True, how="left")
    people["green_shown"] = people["green_shown"].fillna(0).astype(int)
    people["green_clicks"] = people["green_clicks"].fillna(0).astype(int)
    people[CTR] = (people["green_clicks"] / people["green_shown"]).where(
        people["green_shown"] > 0)          # NaN where 0/0
    return people


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def group_values(wide, metric):
    return {c: wide.loc[wide["condition"] == c, metric].dropna().to_numpy(dtype=float)
            for c in CONDITIONS}


def two_sample(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return None
    df = nx + ny - 2
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / df)
    diff = x.mean() - y.mean()
    se = sp * np.sqrt(1 / nx + 1 / ny)
    tcrit = stats.t.ppf(0.975, df)
    with warnings.catch_warnings():          # zero-variance groups give NaN, by design
        warnings.simplefilter("ignore", RuntimeWarning)
        t_stat, p_student = stats.ttest_ind(x, y, equal_var=True)
        _, p_welch = stats.ttest_ind(x, y, equal_var=False)
    return {
        "n1": nx, "n2": ny, "diff": float(diff),
        "ci": (float(diff - tcrit * se), float(diff + tcrit * se)),
        "t": float(t_stat), "df": df, "p": float(p_student),
        "p_welch": float(p_welch),
        "d": float(diff / sp) if sp > 0 else float("nan"),
    }


def one_way_anova(groups):
    if any(len(g) < 2 for g in groups.values()):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F, p = stats.f_oneway(*groups.values())
    df_between = len(groups) - 1
    df_within = sum(len(g) for g in groups.values()) - len(groups)
    return float(F), df_between, df_within, float(p)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def _num(x, nd=3, sign=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:{'+' if sign else ''}.{nd}f}"


def _pval(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "<.001" if p < 0.001 else f"{p:.3f}"


def _table(headers, rows):
    widths = [max(len(str(v)) for v in col) for col in zip(headers, *rows)] if rows \
        else [len(h) for h in headers]
    fmt = "  ".join("{:<%d}" % w for w in widths)
    lines = [fmt.format(*headers), fmt.format(*["-" * w for w in widths])]
    lines += [fmt.format(*[str(v) for v in r]) for r in rows]
    return "\n".join(line.rstrip() for line in lines)


def _cell(values):
    if len(values) == 0:
        return "n/a (n=0)"
    if len(values) < 2:
        return f"{values.mean():.3f} (n={len(values)})"
    return f"{values.mean():.3f} ({values.std(ddof=1):.3f}) n={len(values)}"


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def section_sample(study, wide):
    print("1. Sample")
    counts = {c: int((wide["condition"] == c).sum()) for c in CONDITIONS}
    print("   Analysed participants: " + str(len(wide)) + "  ("
          + ", ".join(f"{c} {n}" for c, n in counts.items()) + ")")
    if study.kind == "db":
        print(f"   Started but not submitted (excluded): {study.n_unfinished}")
    people = study.people
    gender = people["gender"].dropna()
    if len(gender):
        vc = gender.value_counts()
        female = int(vc.get("female", 0))
        others = "; ".join(f"{k} {v}" for k, v in vc.items() if k != "female")
        print(f"   Gender: female {female}/{len(gender)} "
              f"({100 * female / len(gender):.1f}%)" + (f"; {others}" if others else ""))
    age = people["age"].dropna()
    if len(age):
        print(f"   Age: mean {age.mean():.1f}, sd {age.std(ddof=1):.1f}, "
              f"range {age.min():.0f}-{age.max():.0f} (n={len(age)})")
    country = people["country"].dropna().value_counts()
    if len(country):
        print(f"   Countries: {len(country)} ("
              + ", ".join(f"{k} {v}" for k, v in country.items()) + ")")
    if study.kind == "csv":
        print("   The CSV file holds age, gender and country only; shopping frequency,")
        print("   sustainability attitude, device and prior exposure are not in it.")
    print()


def section_means(wide):
    print("2. Outcome means by condition: mean (sd) n")
    rows = []
    for m in METRICS:
        rows.append([m] + [_cell(wide.loc[wide["condition"] == c, m].dropna())
                           for c in CONDITIONS])
    print(_table(["Metric", *CONDITIONS], rows))
    undefined = wide.loc[wide[CTR].isna()].groupby("condition").size()
    if len(undefined):
        parts = ", ".join(f"{c} {int(undefined.get(c, 0))}" for c in CONDITIONS)
        print(f"   CTR undefined (no green item shown; excluded from CTR tests): {parts}")
    print("   CTR = mean over participants of clicks / green items shown.")
    print()


def section_anova(wide):
    print("3. One-way ANOVA across A, B and C")
    rows = []
    for m in METRICS:
        res = one_way_anova(group_values(wide, m))
        if res is None:
            rows.append([m, "n/a", "n/a", "n/a", "n/a"])
            continue
        F, dfb, dfw, p = res
        rows.append([m, _num(F, 2), f"{dfb}, {dfw}", _pval(p),
                     "yes" if np.isfinite(p) and p < ALPHA else "no"])
    print(_table(["Metric", "F", "df", "p", f"p<{ALPHA}"], rows))
    print()


def section_pairwise(wide):
    print("4. Pairwise two-sample t-tests")
    print(f"   Primary: Student's t (equal variances). Sensitivity: Welch's t.")
    print(f"   Bonferroni threshold for 3 comparisons: {ALPHA}/3 = {BONF_ALPHA:.4f}.")
    print("   d = (mean of first - mean of second) / pooled SD.")
    rows = []
    for m in METRICS:
        groups = group_values(wide, m)
        for x, y in PAIRS:
            res = two_sample(groups[x], groups[y])
            if res is None:
                rows.append([m, f"{x} vs {y}", "n/a", "", "", "", "", "", "", ""])
                continue
            rows.append([
                m, f"{x} vs {y}", f"{res['n1']}/{res['n2']}",
                _num(res["diff"], 3, sign=True),
                f"[{_num(res['ci'][0], 3, sign=True)}, {_num(res['ci'][1], 3, sign=True)}]",
                f"{_num(res['t'], 2, sign=True)} ({res['df']})",
                _pval(res["p"]),
                "yes" if np.isfinite(res["p"]) and res["p"] < BONF_ALPHA else "no",
                _pval(res["p_welch"]),
                _num(res["d"], 2, sign=True),
            ])
    print(_table(["Metric", "Pair", "n", "Diff", "95% CI", "t (df)", "p Student",
                  f"p<{BONF_ALPHA:.4f}", "p Welch", "d"], rows))
    print()


def section_conditions_c(study, wide):
    print("5. Explanation types, condition C (impressions pooled over participants)")
    c_imp = study.impressions[study.impressions["condition"] == "C"]
    if c_imp.empty:
        print("   No condition C impressions.")
    else:
        g = (c_imp.groupby("explanation_type")
             .agg(impressions=("clicked", "size"), clicks=("clicked", "sum"),
                  green=("is_green", "sum"))
             .reset_index())
        rows = [[r.explanation_type, int(r.impressions), int(r.green), int(r.clicks),
                 f"{r.clicks / r.impressions:.3f}"] for r in g.itertuples()]
        print(_table(["Explanation type", "Impressions", "Green", "Clicks", "Click rate"], rows))
        if len(g) == 1:
            print("   Only one explanation type occurs in the data, so no comparison is possible.")
    print()
    print("   Exploratory C-only ratings (descriptive only; not tested):")
    c_people = wide[wide["condition"] == "C"]
    rows = [[name, _cell(c_people[key].dropna())] for name, key in EXPLORATORY.items()]
    print(_table(["Statement", "C mean (sd) n"], rows))
    print()


def section_checks(study, wide):
    print("6. Data checks")
    imp = study.impressions

    per_task = imp.groupby(["participant_id", "task_id"]).size()
    print(f"   Items shown per participant and task: min {per_task.min()}, max {per_task.max()}"
          f" (design: 10)")

    sets = (imp.groupby(["condition", "task_id", "participant_id"])["item_id"]
            .apply(lambda s: frozenset(s)))
    distinct = sets.groupby(level=[0, 1]).nunique()
    print(f"   Distinct item sets per condition and task: min {distinct.min()}, max {distinct.max()}")
    if distinct.max() > 1:
        print("   WARNING: the study design shows the same ten items per task to every")
        print("   participant of a condition. The data contain more than one item set in some cells.")

    share = imp.groupby("condition")["is_green"].mean()
    print("   Green share of impressions: "
          + ", ".join(f"{c} {100 * share.get(c, float('nan')):.1f}%" for c in CONDITIONS))

    if "eco_score" in imp and imp["eco_score"].notna().any():
        mismatch = int(((imp["eco_score"] > TAU) != imp["is_green"]).sum())
        print(f"   Rows where is_green disagrees with eco_score > TAU ({TAU}): {mismatch}")

    if study.kind == "db":
        print(f"   Started but not submitted, excluded: {study.n_unfinished}")
        print(f"   Clicks without a matching impression: {study.n_orphan_clicks}")

    no_green = int(wide[CTR].isna().sum())
    if no_green:
        a_ctr = wide.loc[wide["condition"] == "A", CTR]
        print(f"   Participants with no green item shown: {no_green}. Their CTR is undefined")
        print("   and they are excluded from the CTR tests. For reference only: if they were")
        print(f"   counted as CTR 0, the mean CTR of A would be {a_ctr.fillna(0.0).mean():.3f} (not used).")

    constructs_missing = int(wide[list(CONSTRUCTS)].isna().any(axis=1).sum())
    print(f"   Participants with a missing item in a construct: {constructs_missing}")

    if study.qualitative is not None and len(study.qualitative):
        q = study.qualitative
        print(f"   Per-item C ratings file: {len(q)} rows, {q['participant_id'].nunique()} participants.")
        qm = q.groupby("participant_id")[["pe", "sp", "co", "fi"]].mean()
        pp = wide.set_index("participant_id").reindex(qm.index)
        pairs = {"pe": "Pe", "sp": "Sp", "co": "Co", "fi": "Fi"}
        diffs = pd.concat({k: (qm[k] - pp[v]).abs() for k, v in pairs.items()}, axis=1)
        mismatched = int((diffs.max(axis=1) > 0.01).sum())
        print(f"   Participants whose per-item means differ from their participant-level C ratings: "
              f"{mismatched} of {len(qm)} (max gap {np.nanmax(diffs.to_numpy()):.2f}).")
        print("   The per-item file is not used in any test.")
    print()


def analyse(study):
    print("ESRS user study: analysis")
    print(f"Input: {study.source}")
    print()
    wide = participant_table(study)
    if wide.empty:
        print("No completed participants; nothing to analyse.")
        return wide
    section_sample(study, wide)
    section_means(wide)
    section_anova(wide)
    section_pairwise(wide)
    section_conditions_c(study, wide)
    section_checks(study, wide)
    return wide


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Analyse the ESRS user study: the CSV files (default) "
                    "or a SQLite database written by the study app.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data", metavar="DIR",
                     help=f"folder with the CSV files (default: {DEFAULT_DATA_DIR})")
    src.add_argument("--db", metavar="FILE",
                     help="SQLite database written by the study app (read-only)")
    args = ap.parse_args(argv)
    try:
        study = load_db(args.db) if args.db else load_csv(args.data or DEFAULT_DATA_DIR)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    analyse(study)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
