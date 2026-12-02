"""Flask web app for the participant study.

Run from the folder that should hold the database (the default is
./esrs_userstudy.sqlite; override with the ESRS_DB environment variable):

    cd <repository root>
    ESRS_DB=esrs_userstudy.sqlite python3 -m esrs.userstudy.app

Then open http://127.0.0.1:5000/ . The first start builds the product slices
(see load_slices), which trains the item encoder with the offline pipeline's
settings (NumPy, or torch when it is installed).
"""
from __future__ import annotations

import atexit
import os
import random
import secrets
import threading

import numpy as np
from flask import (Flask, abort, jsonify, redirect, render_template_string,
                   request, session, url_for)

from ..config import D_EMB, N_USERS, SEED
from .questionnaire import (DEMOGRAPHICS, likert_items_for_condition,
                            parse_submission)
from .store import Store
from .tasks import (TASKS, CONDITIONS, build_task_slices, grid_order,
                    product_card_html)

DB_PATH = os.environ.get("ESRS_DB", "esrs_userstudy.sqlite")
_STORE = None
_STORE_LOCK = threading.Lock()


def _store():
    """The study database, opened on first use, so importing this module creates no file."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = Store(DB_PATH)
        return _STORE

app = Flask(__name__)
app.secret_key = os.environ.get("ESRS_SECRET") or secrets.token_hex(32)

_SLICES = None
_SLICES_LOCK = threading.Lock()
_ASSIGN_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# One-time slice build, mirroring the offline pipeline (experiment.main)
# ---------------------------------------------------------------------------
def load_slices():
    """Build {task_id: {condition: [items]}} once per process.

    Mirrors the offline pipeline: the catalog is data/catalog.csv, sustainable popularity is
    computed from the histories in data/users.json, and the item encoder is trained with the
    offline settings (seed SEED).
    """
    global _SLICES
    with _SLICES_LOCK:
        if _SLICES is not None:
            return _SLICES
        from ..data import load_catalog_csv, prepare_catalog, load_user_histories
        from ..encoder import build_item_features, train_encoder
        from ..interactions import sustainable_popularity

        print("[app] building catalog and embeddings ...")
        items = prepare_catalog(load_catalog_csv())
        interactions, _, _ = load_user_histories(n_items=len(items), n_users=N_USERS)
        items = sustainable_popularity(items, interactions)
        for it in items:
            it["item_id"] = f"i{it['item_id']:05d}"
        X = build_item_features(items)
        E = train_encoder(X, d=D_EMB, seed=SEED, verbose=False)
        _SLICES = build_task_slices(items, E)
        return _SLICES


# ---------------------------------------------------------------------------
# Templates (inline, no external assets)
# ---------------------------------------------------------------------------
BASE_CSS = """
body{font-family:system-ui,Segoe UI,Roboto,sans-serif;margin:0;background:#f7f8fa;color:#222}
header{background:#1f2a44;color:#fff;padding:14px 24px}
main{max-width:1100px;margin:24px auto;padding:0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:14px}
.card{background:#fff;border:1px solid #e5e6ea;border-radius:10px;padding:12px;
      display:flex;flex-direction:column;gap:6px}
.card h4{margin:0;font-size:14px;line-height:1.25}
.price{color:#0d5bd7;font-weight:600}
.expl{font-size:12px;color:#4a5568;background:#f0f7ff;border-left:3px solid #4a90d9;
      padding:6px 8px;border-radius:4px;margin:6px 0 0}
.thumb{display:flex;justify-content:center}
.click-btn{margin-top:auto;padding:8px;border:0;border-radius:6px;
           background:#1f2a44;color:#fff;cursor:pointer}
.click-btn.clicked{background:#2e9c52}
.nav{margin-top:22px;display:flex;justify-content:space-between;align-items:center}
.btn{background:#1f2a44;color:#fff;border:0;border-radius:6px;
     padding:10px 18px;cursor:pointer;text-decoration:none;display:inline-block}
.q{background:#fff;border:1px solid #e5e6ea;border-radius:10px;
   padding:14px 18px;margin-bottom:12px}
.q label{margin-right:16px}
.err{border-color:#d9534f;background:#fdf2f2;color:#8a1f1f}
.small{color:#666;font-size:13px}
"""

WELCOME = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESRS Study</title><style>{{css}}</style></head>
<body><header><h1>ESRS User Study</h1></header><main>
<h2>Welcome</h2>
<p>This is a short research study about product recommendations. It takes
about 8-10 minutes and is anonymous.</p>
<p>You will complete <b>three shopping tasks</b> in a simulated e-commerce
interface, then a short questionnaire.</p>
<p class="small">Participation is voluntary and unpaid. You may stop at any
time. The products and their environmental and financial claims are synthetic
and are presented for research purposes only; no purchase takes place.</p>
<form method="post" action="{{url}}">
  <button class="btn" type="submit">I understand and consent - begin</button>
</form>
</main></body></html>
"""

TASK_PAGE = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESRS - Task {{idx}}/3</title>
<style>{{css}}</style>
<script>
function recordClick(btn, itemId){
  fetch('{{click_url}}', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({item_id:itemId})});
  btn.classList.add('clicked'); btn.textContent='Selected';
}
</script></head>
<body><header><h1>{{label}}</h1></header><main>
<p class="small">Click the product you would choose. When you are done,
press <b>Continue</b>.</p>
<div class="grid">{{cards|safe}}</div>
<div class="nav">
  <span class="small">Task {{idx}} of 3</span>
  <a class="btn" href="{{next_url}}">Continue</a>
</div>
</main></body></html>
"""

QUESTIONNAIRE = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESRS - Questionnaire</title><style>{{css}}</style></head>
<body><header><h1>Post-study questionnaire</h1></header><main>
{% if errors %}
<div class="q err">{% for e in errors %}<div>{{e}}</div>{% endfor %}</div>
{% endif %}
<form method="post" action="{{post_url}}">
<h3>Please rate the following statements (1 = strongly disagree,
5 = strongly agree).</h3>
{% for key, metric, text in likert %}
  <div class="q">
    <div>{{text}}</div>
    {% for v in [1,2,3,4,5] %}
      <label><input type="radio" name="{{key}}" value="{{v}}" required
        {% if values.get(key) == v|string %}checked{% endif %}> {{v}}</label>
    {% endfor %}
  </div>
{% endfor %}

<h3>About you</h3>
{% for key, kind, text, choices in demo %}
  <div class="q">
    <div>{{text}}</div>
    {% if kind == 'integer' %}
      <input type="number" name="{{key}}" min="16" max="99" required
        value="{{ values.get(key, '') }}">
    {% elif kind == 'text' %}
      <input type="text" name="{{key}}" maxlength="60" required
        value="{{ values.get(key, '') }}">
    {% elif kind == 'likert' %}
      {% for v in [1,2,3,4,5] %}
        <label><input type="radio" name="{{key}}" value="{{v}}" required
          {% if values.get(key) == v|string %}checked{% endif %}> {{v}}</label>
      {% endfor %}
    {% elif kind == 'choice' %}
      <select name="{{key}}" required>
        <option value="">Please choose</option>
        {% for c in choices %}
          <option value="{{c}}" {% if values.get(key) == c %}selected{% endif %}>{{c}}</option>
        {% endfor %}
      </select>
    {% endif %}
  </div>
{% endfor %}

<div class="nav"><button class="btn" type="submit">Submit</button></div>
</form>
</main></body></html>
"""

THANKS = """
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESRS - Thanks</title><style>{{css}}</style></head>
<body><header><h1>Thank you</h1></header><main>
<p>Your responses have been recorded anonymously.</p>
<p class="small">You may now close this window.</p>
</main></body></html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def _assign_condition():
    """Least-populated condition among started participants; ties at random.
    Must be called with _ASSIGN_LOCK held so that count and insert are atomic."""
    counts = _store().condition_counts()
    n = {c: counts.get(c, 0) for c in CONDITIONS}
    least = min(n.values())
    return random.choice([c for c in CONDITIONS if n[c] == least])


@app.route("/")
def index():
    return render_template_string(WELCOME, css=BASE_CSS,
                                  url=url_for("begin"))


@app.route("/begin", methods=["POST"])
def begin():
    with _ASSIGN_LOCK:
        condition = _assign_condition()
        pid = _store().create_participant(condition)
    session.clear()
    session["pid"] = pid
    session["condition"] = condition
    session["task_order"] = random.sample([t["id"] for t in TASKS], k=len(TASKS))
    session["progress"] = -1         # highest task index opened so far (-1: none)
    return redirect(url_for("task", idx=0))


def _task_cards(pid, condition, tid):
    sl = load_slices()[tid][condition]
    order = grid_order(pid, tid, len(sl))      # random grid order per (pid, task)
    cards = []
    for pos, j in enumerate(order):
        it = dict(sl[j])
        it["position"] = pos
        _store().record_impression(pid, tid, it)
        cards.append(product_card_html(it, pos, condition))
    return cards


@app.route("/task/<int:idx>")
def task(idx):
    pid = session.get("pid")
    if not pid:
        return redirect(url_for("index"))
    if _store().is_finished(pid):
        return redirect(url_for("thanks"))
    if not 0 <= idx < len(TASKS):
        abort(404)
    progress = session.get("progress", -1)
    if idx > progress + 1:           # no skipping ahead: only the next task is open
        return redirect(url_for("task", idx=min(progress + 1, len(TASKS) - 1)))
    session["progress"] = max(progress, idx)

    tid = session["task_order"][idx]
    task_obj = next(t for t in TASKS if t["id"] == tid)
    cards = _task_cards(pid, session["condition"], tid)
    nxt = url_for("task", idx=idx + 1) if idx < len(TASKS) - 1 else url_for("questionnaire")
    return render_template_string(
        TASK_PAGE, css=BASE_CSS,
        idx=idx + 1, label=task_obj["label"],
        cards="".join(cards),
        click_url=url_for("click", tid=tid),
        next_url=nxt)


@app.route("/click/<tid>", methods=["POST"])
def click(tid):
    pid = session.get("pid")
    if not pid or tid not in session.get("task_order", []):
        return jsonify(ok=False, error="no active task"), 403
    if _store().is_finished(pid):
        return jsonify(ok=False, error="study finished"), 409
    payload = request.get_json(silent=True) or {}
    item_id = payload.get("item_id")
    if not isinstance(item_id, str) or not item_id:
        return jsonify(ok=False, error="item_id required"), 400
    status = _store().record_click(pid, tid, item_id)
    if status == "not_shown":
        return jsonify(ok=False, error="item was not shown in this task"), 400
    return jsonify(ok=True, status=status)


@app.route("/questionnaire", methods=["GET", "POST"])
def questionnaire():
    pid = session.get("pid")
    if not pid:
        return redirect(url_for("index"))
    if _store().is_finished(pid):
        return redirect(url_for("thanks"))
    progress = session.get("progress", -1)
    if progress < len(TASKS) - 1:    # the last task must have been opened
        return redirect(url_for("task", idx=min(progress + 1, len(TASKS) - 1)))

    condition = session["condition"]
    if request.method == "POST":
        responses, demographics, errors = parse_submission(request.form, condition)
        if errors:
            return render_template_string(
                QUESTIONNAIRE, css=BASE_CSS, errors=errors, values=request.form,
                likert=likert_items_for_condition(condition), demo=DEMOGRAPHICS,
                post_url=url_for("questionnaire")), 400
        _store().finalize_participant(pid, demographics, responses)
        session.clear()
        return redirect(url_for("thanks"))

    return render_template_string(
        QUESTIONNAIRE, css=BASE_CSS, errors=[], values={},
        likert=likert_items_for_condition(condition), demo=DEMOGRAPHICS,
        post_url=url_for("questionnaire"))


@app.route("/thanks")
def thanks():
    return render_template_string(THANKS, css=BASE_CSS)


def _shutdown():
    if _STORE is not None:
        _STORE.close()


atexit.register(_shutdown)


if __name__ == "__main__":
    load_slices()
    app.run(host="127.0.0.1", port=5000, debug=False)
