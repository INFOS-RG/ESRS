"""Post-study questionnaire (20 items).

    9 attitude items  (PI, Trust, Transparency)      shown in A, B and C
    4 explanation items (Pe, Sp, Co, Fi)             shown in C only
    7 demographic and control items                  shown in A, B and C

Every rating is stored one row per item (store.responses); construct scores
are computed later by analysis.py.
"""
from __future__ import annotations

LIKERT = [
    ("PI1", "PI",           "I would consider buying one of these products."),
    ("PI2", "PI",           "I found the product suggestions appealing."),
    ("PI3", "PI",           "I would return to a store that recommends like this."),
    ("T1",  "Trust",        "I trust the recommendations I was shown."),
    ("T2",  "Trust",        "The recommendations seemed fair and unbiased."),
    ("T3",  "Trust",        "I believe the system has my interests in mind."),
    ("Tr1", "Transparency", "The system explained why each item was shown."),
    ("Tr2", "Transparency", "I understood the reason behind each recommendation."),
    ("Tr3", "Transparency", "The recommendation logic was clear to me."),
]

C_ONLY = [
    ("Pe", "Persuasiveness", "The explanations were persuasive."),
    ("Sp", "Specificity",    "The explanations gave specific, verifiable information."),
    ("Co", "Coherence",      "The explanations matched the products shown."),
    ("Fi", "Fidelity",       "The explanations reflected how the products were ranked."),
]

# (key, kind, text, choices). kind: integer | text | choice | likert
DEMOGRAPHICS = [
    ("age",                     "integer", "Age (years)", ()),
    ("gender",                  "choice",  "Gender",
     ("Female", "Male", "Other", "Prefer not to say")),
    ("country",                 "text",    "Country of residence", ()),
    ("shopping_freq",           "choice",  "Online shopping frequency",
     ("Several times a week", "Weekly", "Monthly", "Rarely", "Never")),
    ("sustainability_attitude", "likert",  "I try to choose sustainable products when I shop.", ()),
    ("device",                  "choice",  "Device used",
     ("Desktop", "Laptop", "Tablet", "Phone")),
    ("prior_exposure",          "choice",  "Have you seen this type of study before?",
     ("Yes", "No", "Not sure")),
]

AGE_RANGE = (16, 99)          # form constraint only
COUNTRY_MAX_LEN = 60


def likert_items_for_condition(condition):
    """PI/Trust/Transparency for every condition; Pe/Sp/Co/Fi only for C."""
    items = list(LIKERT)
    if condition == "C":
        items += list(C_ONLY)
    return items


def parse_submission(form, condition):
    """Validate a questionnaire POST.

    Returns (responses, demographics, errors): responses maps item key to an
    int 1..5 for every item shown in this condition; demographics maps the
    DEMOGRAPHICS keys to cleaned values. errors is a list of messages; the
    submission is complete only when it is empty.
    """
    responses, demographics, errors = {}, {}, []

    for key, _construct, text in likert_items_for_condition(condition):
        raw = (form.get(key) or "").strip()
        if raw in {"1", "2", "3", "4", "5"}:
            responses[key] = int(raw)
        else:
            errors.append(f"Please answer: {text}")

    for key, kind, text, choices in DEMOGRAPHICS:
        raw = (form.get(key) or "").strip()
        if kind == "integer":
            if raw.isdigit() and AGE_RANGE[0] <= int(raw) <= AGE_RANGE[1]:
                demographics[key] = int(raw)
            else:
                errors.append(f"Please give a valid age ({AGE_RANGE[0]}-{AGE_RANGE[1]}).")
        elif kind == "likert":
            if raw in {"1", "2", "3", "4", "5"}:
                demographics[key] = int(raw)
            else:
                errors.append(f"Please answer: {text}")
        elif kind == "choice":
            if raw in choices:
                demographics[key] = raw
            else:
                errors.append(f"Please answer: {text}")
        elif kind == "text":
            if 1 <= len(raw) <= COUNTRY_MAX_LEN:
                demographics[key] = raw
            else:
                errors.append(f"Please answer: {text}")

    return responses, demographics, errors
