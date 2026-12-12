"""Hotel Booking Cancellation Explainer: Streamlit app.

Owner: Uroos. Run from the repo root:
    streamlit run app/app.py

The app never trains anything. It loads the saved model and explainers from artifacts/
(through src/explain.py) once, then predicts and explains one booking at a time.
"""
import sys
from pathlib import Path

import altair as alt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import get_pipeline  # noqa: E402

st.set_page_config(page_title="Booking Cancellation Explainer", layout="wide")

# ---------------------------------------------------------------- palette (validated for colour-blind readers)
RAISE, LOWER = "#a8443f", "#2f6aa8"          # claret raises risk / sapphire lowers it
C_LIME, C_SHAP = "#b5893a", "#6a4c93"        # champagne gold / plum
NAVY, GOLD, IVORY, PAPER = "#14213d", "#b5893a", "#f7f3ec", "#fbf9f4"
INK, INK_2, HAIR = "#1c1f26", "#6b6457", "#e3dacb"
STATUS = {"Low": "#4f7d5c", "Moderate": "#b5893a", "High": "#a8443f"}
SERIF, SANS = "Cormorant Garamond", "Jost"


@alt.theme.register("ledger", enable=True)
def _altair_theme():
    return alt.theme.ThemeConfig({"config": {
        "background": PAPER, "font": SANS,
        "view": {"stroke": None},
        "axis": {"labelColor": INK_2, "titleColor": INK_2, "gridColor": "#ece5d8", "domainColor": HAIR,
                 "tickColor": HAIR, "labelFont": SANS, "titleFont": SANS, "titleFontWeight": 400,
                 "labelFontSize": 12, "titleFontSize": 12},
        "legend": {"labelColor": INK, "labelFont": SANS, "labelFontSize": 12, "symbolType": "square"},
        "title": {"font": SERIF, "fontSize": 20, "fontWeight": 600, "color": INK, "anchor": "start",
                  "offset": 14},
    }})

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Jost:wght@300;400;500&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"], button, input, label,
[data-baseweb="select"] {{font-family: '{SANS}', sans-serif !important;}}
[data-testid="stAppViewContainer"] {{background: {IVORY};}}
[data-testid="stHeader"] {{background: transparent;}}
.block-container {{padding-top: 3rem; max-width: 1180px;}}
h1, h2, h3, h4, h5 {{font-family: '{SERIF}', serif !important; color: {INK};}}

.hero {{background: {NAVY}; color: {IVORY}; padding: 46px 52px 40px 52px; margin-bottom: 2.2rem;
        border: 1px solid {GOLD}; outline: 1px solid {GOLD}; outline-offset: 6px;}}
.eyebrow {{font-family: '{SANS}'; letter-spacing: .32em; text-transform: uppercase; font-size: .72rem;
           color: {GOLD}; margin-bottom: 14px;}}
.hero h1 {{font-family: '{SERIF}', serif !important; color: {IVORY}; font-weight: 500; font-size: 3rem;
           line-height: 1.05; margin: 0; padding: 0; letter-spacing: .01em;}}
.hero .rule {{width: 72px; height: 1px; background: {GOLD}; margin: 20px 0 18px 0;}}
.hero p {{color: #d9d3c7; font-size: 1.02rem; font-weight: 300; margin: 0; max-width: 720px; line-height: 1.6;}}
.facts {{display: flex; gap: 38px; margin-top: 26px; flex-wrap: wrap;}}
.fact .k {{font-size: .66rem; letter-spacing: .24em; text-transform: uppercase; color: #a39d90;}}
.fact .v {{font-family: '{SERIF}', serif; font-size: 1.45rem; color: {IVORY};}}

.section {{display: flex; align-items: baseline; gap: 16px; margin: 2.6rem 0 1.1rem 0;
           border-bottom: 1px solid {HAIR}; padding-bottom: 10px;}}
.section .num {{font-family: '{SERIF}', serif; color: {GOLD}; font-size: 1.5rem; font-style: italic;}}
.section .title {{font-family: '{SERIF}', serif; color: {INK}; font-size: 1.95rem; font-weight: 600;}}
.section .note {{margin-left: auto; color: {INK_2}; font-size: .85rem; font-weight: 300;}}

.group {{font-size: .7rem; letter-spacing: .26em; text-transform: uppercase; color: {GOLD};
         border-bottom: 1px solid {HAIR}; padding-bottom: 8px; margin: 2px 0 14px 0;}}
div[data-testid="stForm"] {{background: {PAPER}; border: 1px solid {HAIR}; border-radius: 2px; padding: 30px 30px 22px 30px;}}
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input {{border-radius: 2px !important;}}
button[kind="primaryFormSubmit"], button[kind="primary"] {{background: {NAVY} !important; color: {IVORY} !important;
         border: 1px solid {GOLD} !important;}}
button[kind="primaryFormSubmit"]:hover, button[kind="primary"]:hover {{background: {GOLD} !important; color: {NAVY} !important;}}
button[kind="primaryFormSubmit"], button[kind="primary"] {{border-radius: 2px !important; letter-spacing: .2em;
         text-transform: uppercase; font-size: .78rem !important; padding: 12px 0 !important;}}
button[kind="secondary"] {{border-radius: 2px !important; letter-spacing: .14em; text-transform: uppercase;
         font-size: .74rem !important; border-color: {GOLD} !important; color: {INK} !important; background: transparent !important;}}

.card {{background: {PAPER}; border: 1px solid {HAIR}; padding: 18px 22px; height: 100%;}}
.card .label {{color: {INK_2}; font-size: .66rem; letter-spacing: .22em; text-transform: uppercase;}}
.card .value {{font-family: '{SERIF}', serif; color: {INK}; font-size: 2.1rem; font-weight: 600; line-height: 1.2; margin-top: 4px;}}
.card .sub {{color: {INK_2}; font-size: .82rem; font-weight: 300; margin-top: 2px;}}
.badge {{display: inline-block; font-family: '{SANS}'; font-size: .78rem; letter-spacing: .2em; text-transform: uppercase;
         padding: 5px 14px; border: 1px solid; margin-top: 8px;}}

.story {{background: {PAPER}; border-left: 2px solid {GOLD}; padding: 22px 28px; margin-top: 1.4rem;
         font-family: '{SERIF}', serif; font-size: 1.3rem; line-height: 1.55; color: {INK};}}
.story b {{font-weight: 700;}}
.dot {{display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin: 0 6px 1px 2px;}}
.note-box {{border: 1px solid {HAIR}; background: {PAPER}; padding: 14px 20px; font-size: .95rem; color: {INK};}}
.note-box .tag {{font-size: .66rem; letter-spacing: .22em; text-transform: uppercase; margin-right: 10px;}}
.caption {{color: {INK_2}; font-size: .86rem; font-weight: 300; line-height: 1.55;}}

div[data-testid="stTabs"] [role="tablist"] {{border-bottom: 1px solid {HAIR}; gap: 30px;}}
div[data-testid="stTabs"] button p {{font-size: .74rem; letter-spacing: .24em; text-transform: uppercase; font-weight: 500;}}
div[data-testid="stExpander"] {{border: 1px solid {HAIR}; border-radius: 2px; background: {PAPER};}}
div[data-testid="stExpander"] summary p {{font-family: '{SERIF}', serif; font-size: 1.15rem; font-weight: 600;}}
footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- readable names
LABELS = {
    "hotel": "Hotel", "lead_time": "Lead time (days between booking and arrival)",
    "arrival_date_month": "Arrival month", "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Week nights", "adults": "Adults", "children": "Children",
    "babies": "Babies", "meal": "Meal plan", "country": "Guest's country",
    "market_segment": "Market segment", "distribution_channel": "Distribution channel",
    "is_repeated_guest": "Repeat guest", "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous bookings not cancelled",
    "reserved_room_type": "Reserved room type", "booking_changes": "Booking changes",
    "deposit_type": "Deposit type", "days_in_waiting_list": "Days on waiting list",
    "customer_type": "Customer type", "adr": "Average daily rate (EUR)",
    "total_of_special_requests": "Special requests",
}
SHORT = {
    "lead_time": "lead time", "arrival_date_month": "arrival month",
    "stays_in_weekend_nights": "weekend nights", "stays_in_week_nights": "week nights",
    "meal": "meal plan", "country": "country", "market_segment": "market segment",
    "distribution_channel": "distribution channel", "is_repeated_guest": "repeat guest",
    "previous_cancellations": "previous cancellations",
    "previous_bookings_not_canceled": "previous non-cancelled bookings",
    "reserved_room_type": "room type", "booking_changes": "booking changes",
    "deposit_type": "deposit type", "days_in_waiting_list": "days on waiting list",
    "customer_type": "customer type", "adr": "daily rate",
    "total_of_special_requests": "special requests",
}
MEAL_NAMES = {"BB": "BB: Bed & breakfast", "HB": "HB: Half board", "FB": "FB: Full board",
              "SC": "SC: No meal", "Undefined": "Undefined"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
WHAT_IF_NUMERIC = ["lead_time", "adr", "total_of_special_requests", "previous_cancellations",
                   "booking_changes", "stays_in_week_nights", "stays_in_weekend_nights",
                   "days_in_waiting_list", "adults"]
WHAT_IF_CAT = ["deposit_type", "market_segment", "customer_type", "hotel", "arrival_date_month",
               "distribution_channel", "meal"]


def short(f):
    return SHORT.get(f, f.replace("_", " "))


def fmt_value(f, v):
    if f == "is_repeated_guest":
        return "yes" if int(v) == 1 else "no"
    if f == "adr":
        return f"€{float(v):.0f}"
    if f == "lead_time":
        return f"{int(v)} days"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def card(label, value, sub="", color=None):
    style = f"color:{color};" if color else ""
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value" style="{style}">{value}</div><div class="sub">{sub}</div></div>')


def section(num, title, note=""):
    st.markdown(f'<div class="section"><span class="num">{num}</span><span class="title">{title}</span>'
                f'<span class="note">{note}</span></div>', unsafe_allow_html=True)


def note_box(tag, text, color):
    st.markdown(f'<div class="note-box"><span class="tag" style="color:{color}">{tag}</span>{text}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- load once
@st.cache_resource(show_spinner="Loading the saved model and explainers…")
def load():
    ep = get_pipeline()
    examples = pd.read_csv(ROOT / "artifacts" / "background.csv")[ep.features]
    sample = pd.read_csv(ROOT / "artifacts" / "lime_train_sample.csv")[ep.features]
    return ep, examples, sample


ep, examples, sample = load()
meta = ep.meta
FEATURES, NUMERIC = meta["features"], meta["numeric"]
RANGES, CATS = meta["numeric_ranges"], meta["categories"]
tm = meta["test_metrics"]

if "booking" not in st.session_state:
    st.session_state.booking = examples.iloc[0].to_dict()


def load_example():
    st.session_state.booking = examples.iloc[np.random.randint(len(examples))].to_dict()
    for f in FEATURES:
        st.session_state.pop(f"in_{f}", None)
    st.session_state.pop("result", None)


# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Reservation Intelligence</div>
  <h1>Booking Cancellation<br>Explainer</h1>
  <div class="rule"></div>
  <p>Describe a single reservation to see how likely it is to be cancelled, and why.
     Every prediction is explained twice, with LIME and with SHAP, so the reasoning can be compared.</p>
  <div class="facts">
    <div class="fact"><div class="k">Model</div><div class="v">{meta['final_model']}</div></div>
    <div class="fact"><div class="k">Test ROC-AUC</div><div class="v">{tm['roc_auc']:.2f}</div></div>
    <div class="fact"><div class="k">Booking details</div><div class="v">{len(FEATURES)}</div></div>
    <div class="fact"><div class="k">Data</div><div class="v">Two hotels in Portugal, 2015 to 2017</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- input form
top_l, top_r = st.columns([3, 1], vertical_alignment="bottom")
with top_l:
    section("I.", "The reservation", "")
top_r.button("Sample reservation", on_click=load_example, width="stretch")
b = st.session_state.booking

with st.form("booking_form"):
    c1, c2, c3 = st.columns(3)
    vals = {}

    def num(col, f, step=1):
        lo, hi = RANGES[f]
        cast = float if f == "adr" else int
        default = min(max(cast(b[f]), cast(lo)), cast(hi))
        vals[f] = col.number_input(LABELS[f], min_value=cast(lo), max_value=cast(hi), value=default,
                                   step=cast(step), key=f"in_{f}")

    def cat(col, f, options=None, fmt=None):
        options = options or CATS[f]
        idx = options.index(b[f]) if b[f] in options else 0
        vals[f] = col.selectbox(LABELS[f], options, index=idx, format_func=fmt or str, key=f"in_{f}")

    with c1:
        st.markdown('<div class="group">The stay</div>', unsafe_allow_html=True)
        cat(c1, "hotel")
        cat(c1, "arrival_date_month", options=[m for m in MONTHS if m in CATS["arrival_date_month"]])
        num(c1, "lead_time")
        num(c1, "stays_in_weekend_nights")
        num(c1, "stays_in_week_nights")
        cat(c1, "reserved_room_type")
        cat(c1, "meal", fmt=lambda m: MEAL_NAMES.get(m, m))
    with c2:
        st.markdown('<div class="group">The guests</div>', unsafe_allow_html=True)
        num(c2, "adults")
        num(c2, "children")
        num(c2, "babies")
        cat(c2, "country")
        cat(c2, "customer_type")
        vals["is_repeated_guest"] = int(c2.radio(LABELS["is_repeated_guest"], ["no", "yes"],
                                                 index=int(b["is_repeated_guest"]), horizontal=True,
                                                 key="in_is_repeated_guest") == "yes")
        num(c2, "total_of_special_requests")
    with c3:
        st.markdown('<div class="group">Booking and history</div>', unsafe_allow_html=True)
        cat(c3, "market_segment")
        cat(c3, "distribution_channel")
        cat(c3, "deposit_type")
        num(c3, "adr", step=5)
        num(c3, "booking_changes")
        num(c3, "days_in_waiting_list")
        num(c3, "previous_cancellations")
        num(c3, "previous_bookings_not_canceled")

    submitted = st.form_submit_button("Predict and explain", type="primary", width="stretch")


# ---------------------------------------------------------------- validation
def validate(v):
    errors = []
    for f in NUMERIC:
        lo, hi = RANGES[f]
        if not (lo <= v[f] <= hi):
            errors.append(f"{LABELS[f]} must be between {lo} and {hi}.")
    for f in meta["categorical"]:
        if v[f] not in CATS[f]:
            errors.append(f"{LABELS[f]}: '{v[f]}' is not a known category.")
    if v["adults"] + v["children"] + v["babies"] == 0:
        errors.append("A booking needs at least one guest.")
    if v["stays_in_weekend_nights"] + v["stays_in_week_nights"] == 0:
        errors.append("A booking needs at least one night (weekend or week night).")
    if v["adr"] <= 0:
        errors.append("The average daily rate must be above 0.")
    return errors


def to_row(v):
    row = pd.DataFrame([v])[FEATURES]
    for f in NUMERIC:
        row[f] = row[f].astype(float if f == "adr" else int)
    return row


if submitted:
    st.session_state.booking = vals
    errors = validate(vals)
    if errors:
        st.session_state.pop("result", None)
        for e in errors:
            note_box("Please check", e, RAISE)
        st.stop()
    row = to_row(vals)
    with st.spinner("Explaining the prediction…"):
        st.session_state.result = (row, ep.explain(row))

if "result" not in st.session_state:
    st.markdown('<p class="caption" style="text-align:center;margin-top:1.4rem">Complete the reservation above, '
                'or load a sample, then select <b>Predict and explain</b>.</p>', unsafe_allow_html=True)
    st.stop()

row, r = st.session_state.result
p = r["model_probability"]
lime_r, shap_r, ag = r["lime"], r["shap"], r["agreement"]
fv = r["feature_values"]
risk = "High" if p >= 0.6 else "Moderate" if p >= 0.35 else "Low"
risk_color = STATUS[risk]

# ---------------------------------------------------------------- II. prediction
section("II.", "The prediction", "decision threshold 50%")
g, k = st.columns([1, 2], gap="large")
with g:
    gauge_df = pd.DataFrame({"part": ["cancel", "rest"], "v": [p, 1 - p]})
    arc = alt.Chart(gauge_df).mark_arc(innerRadius=92, outerRadius=100, padAngle=0.01).encode(
        theta=alt.Theta("v:Q", stack=True, sort=None),
        color=alt.Color("part:N", scale=alt.Scale(domain=["cancel", "rest"], range=[risk_color, "#e8e0d2"]),
                        legend=None),
        order=alt.Order("part:N", sort="ascending"),
        tooltip=[alt.Tooltip("v:Q", title="probability", format=".1%")])
    center = alt.Chart(pd.DataFrame({"t": [f"{p:.0%}"]})).mark_text(
        font=SERIF, fontSize=52, fontWeight=500, color=INK, dy=-4).encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["likelihood of cancellation"]})).mark_text(
        font=SANS, fontSize=11, color=INK_2, dy=30).encode(text="t:N")
    st.altair_chart((arc + center + sub).properties(height=240), width="stretch")
with k:
    predicted = "Cancelled" if p >= 0.5 else "Not cancelled"
    cA, cB = st.columns(2)
    cA.markdown(card("Predicted outcome", predicted, "probability of 50% or more counts as cancelled"),
                unsafe_allow_html=True)
    cB.markdown(card("Risk level", f'<span class="badge" style="color:{risk_color};border-color:{risk_color}">'
                     f'{risk} risk</span>', "low below 35% · moderate 35–60% · high above 60%"),
                unsafe_allow_html=True)
    st.write("")
    cC, cD = st.columns(2)
    cC.markdown(card("Probability: cancelled", f"{p:.1%}"), unsafe_allow_html=True)
    cD.markdown(card("Probability: not cancelled", f"{1 - p:.1%}"), unsafe_allow_html=True)

sv = shap_r["values"]
top = sorted(sv, key=lambda f: -abs(sv[f]))[:3]
up = [f"<b>{short(f)}</b> ({fmt_value(f, fv[f])})" for f in top if sv[f] > 0]
down = [f"<b>{short(f)}</b> ({fmt_value(f, fv[f])})" for f in top if sv[f] < 0]
story = f"This reservation carries a <b>{p:.0%} likelihood</b> of cancellation, a {risk.lower()} risk. "
if up:
    story += f'<span class="dot" style="background:{RAISE}"></span>Raising it most: ' + ", ".join(up) + ". "
if down:
    story += f'<span class="dot" style="background:{LOWER}"></span>Lowering it most: ' + ", ".join(down) + ". "
shared = [short(f) for f in ag["shared"]]
story += ("Both LIME and SHAP place " + " and ".join(f"<b>{s}</b>" for s in shared) + " among their three main reasons."
          if shared else "LIME and SHAP share none of their three main reasons here, so read the explanation with care.")
st.markdown(f'<div class="story">{story}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- charts
def contrib_chart(contrib, n, title):
    df = pd.DataFrame({"feature": list(contrib), "effect": list(contrib.values())})
    df["abs"] = df["effect"].abs()
    df = df.sort_values("abs", ascending=False).head(n)
    df["label"] = [f"{short(f)} = {fmt_value(f, fv[f])}" for f in df["feature"]]
    df["direction"] = np.where(df["effect"] > 0, "raises risk", "lowers risk")
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height={"band": 0.72}).encode(
        x=alt.X("effect:Q", title="Effect on P(cancelled)", axis=alt.Axis(format="+.2f", grid=True)),
        y=alt.Y("label:N", sort=alt.SortField("abs", order="descending"), title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                                       range=[RAISE, LOWER]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="feature"), alt.Tooltip("effect:Q", format="+.4f"),
                 alt.Tooltip("direction:N")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK_2).encode(x="x:Q")
    return (bars + zero).properties(title=title, height=max(240, 34 * len(df)))


def waterfall_chart(values, base, n):
    s = pd.Series(values)
    order = s.abs().sort_values(ascending=False).index
    keep, rest = list(order[:n]), list(order[n:])
    items = [(f"{short(f)} = {fmt_value(f, fv[f])}", s[f]) for f in keep]
    if rest:
        items.append((f"{len(rest)} other features", s[rest].sum()))
    rows, run = [], base
    for i, (lab, v) in enumerate(items):
        rows.append({"step": i, "label": lab, "start": run, "end": run + v, "effect": v,
                     "direction": "raises risk" if v > 0 else "lowers risk"})
        run += v
    df = pd.DataFrame(rows)
    df["running"] = df["end"]
    bars = alt.Chart(df).mark_bar(cornerRadius=3, height={"band": 0.7}).encode(
        x=alt.X("start:Q", title="P(cancelled)", scale=alt.Scale(zero=False), axis=alt.Axis(format=".0%")),
        x2="end:Q",
        y=alt.Y("label:N", sort=alt.SortField("step"), title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                                       range=[RAISE, LOWER]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="feature"), alt.Tooltip("effect:Q", format="+.4f"),
                 alt.Tooltip("running:Q", title="running total", format=".3f")],
    )
    refs = pd.DataFrame({"x": [base, run], "what": [f"base value {base:.3f}", f"prediction {run:.3f}"]})
    rules = alt.Chart(refs).mark_rule(strokeDash=[4, 3], color=INK_2).encode(
        x="x:Q", tooltip=[alt.Tooltip("what:N", title="")])
    refs["align"] = ["right", "left"] if base <= run else ["left", "right"]
    tag_l = alt.Chart(refs[refs["align"] == "left"]).mark_text(
        align="left", dx=5, dy=-8, color=INK_2, fontSize=11).encode(x="x:Q", y=alt.value(0), text="what:N")
    tag_r = alt.Chart(refs[refs["align"] == "right"]).mark_text(
        align="right", dx=-5, dy=-8, color=INK_2, fontSize=11).encode(x="x:Q", y=alt.value(0), text="what:N")
    tags = tag_l + tag_r
    return (bars + rules + tags).properties(title="SHAP waterfall: from the average booking to this one",
                                             height=max(260, 34 * len(df)))


section("III.", "The reasoning", f"both methods explain the {r['scale']}")
n_show = st.slider("Number of booking details shown in the charts", 5, len(FEATURES), 10)
st.markdown('<p class="caption">Hover over any bar for the exact figure.</p>', unsafe_allow_html=True)

t_lime, t_shap, t_cmp, t_whatif = st.tabs(["LIME", "SHAP", "Side by side", "What if"])

with t_lime:
    a, bcol = st.columns([2, 1])
    a.altair_chart(contrib_chart(lime_r["weights"], n_show, "LIME: local feature weights"), width="stretch")
    with bcol:
        r2 = lime_r["fidelity_r2"]
        fid = "good" if r2 >= 0.6 else "fair" if r2 >= 0.3 else "weak"
        st.markdown(card("Local fidelity (R²)", f"{r2:.3f}", f"{fid}: how well LIME's simple model "
                         "imitates the real one near this booking (1 = perfect)"), unsafe_allow_html=True)
        st.write("")
        st.markdown(card("Black-box prediction", f"{p:.3f}", "the real model's P(cancelled)"),
                    unsafe_allow_html=True)
        st.write("")
        st.markdown(card("LIME surrogate prediction", f"{lime_r['surrogate_pred']:.3f}",
                         f"{lime_r['surrogate_pred'] - p:+.3f} vs the real model"), unsafe_allow_html=True)
    st.markdown('<p class="caption">LIME creates thousands of slightly changed copies of this reservation, asks '
                "the model about each, and fits a simple linear model to the answers. The weights above come "
                "from that simple model.</p>", unsafe_allow_html=True)

with t_shap:
    a, bcol = st.columns([2, 1])
    a.altair_chart(waterfall_chart(shap_r["values"], shap_r["base_value"], n_show), width="stretch")
    with bcol:
        st.markdown(card("Base value (expected output)", f"{shap_r['base_value']:.3f}",
                         "average P(cancelled) over a background sample of bookings"), unsafe_allow_html=True)
        st.write("")
        st.markdown(card("Base + sum of SHAP values", f"{shap_r['reconstructed']:.3f}",
                         f"model output: {p:.3f}"), unsafe_allow_html=True)
        st.write("")
        st.markdown(card("|Reconstructed − model output|", f"{shap_r['abs_error']:.1e}",
                         "≈ 0, so SHAP adds up exactly to the prediction"), unsafe_allow_html=True)
    with st.expander("Show the classic SHAP waterfall plot (shap library)"):
        exp = shap.Explanation(
            values=np.array([shap_r["values"][f] for f in FEATURES]),
            base_values=shap_r["base_value"],
            data=np.array([fmt_value(f, fv[f]) for f in FEATURES], dtype=object),
            feature_names=[short(f) for f in FEATURES])
        shap.plots.waterfall(exp, max_display=min(n_show + 1, len(FEATURES)), show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 0.42 * min(n_show + 1, len(FEATURES)) + 1.6)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
    st.markdown(f'<p class="caption"><b>Scale:</b> {r["scale"]}. Each bar moves the prediction on from the base '
                "value; together they arrive exactly at the model's output.</p>", unsafe_allow_html=True)

with t_cmp:
    m1, m2, m3 = st.columns(3)
    agree_txt = ("strong" if ag["top3"] >= 2 / 3 else "partial" if ag["top3"] >= 1 / 3 else "weak")
    m1.markdown(card("Top-3 agreement", f"{ag['top3']:.2f}", f"{agree_txt}: shared top features ÷ 3"),
                unsafe_allow_html=True)
    m2.markdown(card("Directional agreement",
                     "n/a" if ag["directional"] is None else f"{ag['directional']:.2f}",
                     "shared features pushing the same way"), unsafe_allow_html=True)
    m3.markdown(card("Shared top features", len(ag["shared"]),
                     ", ".join(short(f) for f in ag["shared"]) or "none"), unsafe_allow_html=True)
    st.write("")
    feats = list(dict.fromkeys(lime_r["top3"] + shap_r["top3"] +
                               sorted(sv, key=lambda f: -abs(sv[f]))[:6]))[:8]
    cmp = pd.DataFrame(
        [{"feature": f"{short(f)} = {fmt_value(f, fv[f])}", "method": "LIME", "effect": lime_r["weights"][f]}
         for f in feats] +
        [{"feature": f"{short(f)} = {fmt_value(f, fv[f])}", "method": "SHAP", "effect": sv[f]} for f in feats])
    chart = alt.Chart(cmp).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12)),
        yOffset="method:N",
        x=alt.X("effect:Q", title="Effect on P(cancelled)", axis=alt.Axis(format="+.2f")),
        color=alt.Color("method:N", scale=alt.Scale(domain=["LIME", "SHAP"], range=[C_LIME, C_SHAP]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["feature:N", "method:N", alt.Tooltip("effect:Q", format="+.4f")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK_2).encode(x="x:Q")
    st.altair_chart((chart + zero).properties(title="Same features, two methods: do the bars point the same way?",
                                              height=60 * len(feats)), width="stretch")
    st.dataframe(pd.DataFrame({"Rank": [1, 2, 3], "LIME top 3": [short(f) for f in lime_r["top3"]],
                               "SHAP top 3": [short(f) for f in shap_r["top3"]]}),
                 hide_index=True, width="stretch")
    st.write("")
    if ag["top3"] >= 2 / 3 and (ag["directional"] or 0) == 1:
        note_box("Strong agreement", "The two methods largely agree on what drives this prediction.", STATUS["Low"])
    elif ag["top3"] >= 1 / 3:
        note_box("Partial agreement", "The methods partly agree. The details they share are the most reliable signal.",
                 STATUS["Moderate"])
    else:
        note_box("Disagreement", "The methods disagree on the main drivers, so read this explanation with extra care.",
                 STATUS["High"])

with t_whatif:
    st.markdown('<p class="caption" style="font-size:.95rem;color:#1c1f26">Change <b>one</b> detail of this '
                "reservation and watch the predicted likelihood of cancellation respond. Everything else stays "
                "as entered.</p>", unsafe_allow_html=True)
    feat = st.selectbox("Detail to vary", WHAT_IF_NUMERIC + WHAT_IF_CAT, format_func=lambda f: LABELS[f])
    if feat in NUMERIC:
        lo, hi = RANGES[feat]
        q_hi = float(sample[feat].quantile(0.99))
        hi_eff = max(q_hi, float(row[feat].iloc[0]))
        grid = (np.unique(np.linspace(lo, hi_eff, 60).round(0)) if feat != "adr"
                else np.linspace(max(lo, 1), hi_eff, 60))
        grid = np.unique(np.append(grid, float(row[feat].iloc[0])))   # include this booking's value
        sims = pd.concat([row] * len(grid), ignore_index=True)
        sims[feat] = grid.astype(float if feat == "adr" else int)
        probs = ep.pipe.predict_proba(sims[FEATURES])[:, 1]
        wdf = pd.DataFrame({"value": grid, "p": probs})
        hover = alt.selection_point(fields=["value"], nearest=True, on="pointerover", empty=False)
        line = alt.Chart(wdf).mark_line(strokeWidth=2, color=NAVY).encode(
            x=alt.X("value:Q", title=LABELS[feat]), y=alt.Y("p:Q", title="P(cancelled)",
                                                           axis=alt.Axis(format=".0%")))
        pts = line.mark_point(size=70, filled=True, color=NAVY).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("value:Q", title=short(feat)), alt.Tooltip("p:Q", title="P(cancelled)",
                                                                             format=".1%")]).add_params(hover)
        rule = alt.Chart(wdf).mark_rule(color=HAIR).encode(x="value:Q").transform_filter(hover)
        now = alt.Chart(pd.DataFrame({"value": [float(row[feat].iloc[0])], "p": [p]})).mark_point(
            size=170, filled=True, color=GOLD, shape="diamond", stroke=NAVY, strokeWidth=1).encode(
            x="value:Q", y="p:Q", tooltip=[alt.Tooltip("p:Q", title="this booking", format=".1%")])
        thr = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 3], color=INK_2).encode(y="y:Q")
        st.altair_chart((rule + line + pts + now + thr).properties(
            height=330, title=f"Likelihood of cancellation as {short(feat)} changes"),
            width="stretch")
        st.markdown('<p class="caption">Gold diamond: this reservation. Dashed line: the 50% decision threshold.</p>',
                    unsafe_allow_html=True)
    else:
        opts = [m for m in MONTHS if m in CATS[feat]] if feat == "arrival_date_month" else CATS[feat]
        sims = pd.concat([row] * len(opts), ignore_index=True)
        sims[feat] = opts
        probs = ep.pipe.predict_proba(sims[FEATURES])[:, 1]
        wdf = pd.DataFrame({"option": opts, "p": probs,
                            "this": ["this booking" if o == row[feat].iloc[0] else "alternative" for o in opts]})
        bars = alt.Chart(wdf).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("option:N", sort=None, title=LABELS[feat], axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12)),
            x=alt.X("p:Q", title="P(cancelled)", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("this:N", scale=alt.Scale(domain=["this booking", "alternative"],
                                                      range=[GOLD, "#cfc6b6"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["option:N", alt.Tooltip("p:Q", title="P(cancelled)", format=".1%")])
        thr = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 3], color=INK_2).encode(x="x:Q")
        st.altair_chart((bars + thr).properties(height=max(180, 34 * len(opts)),
                                                title=f"Likelihood of cancellation for each {short(feat)}"),
                        width="stretch")
    st.markdown('<p class="caption">This shows how the model responds, not what would happen in reality. '
                "A change here is not a guaranteed effect on a real guest.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- IV. notes
section("IV.", "Notes", "")
l1, l2 = st.columns(2, gap="large")
with l1.expander("Limitations of these explanations", expanded=True):
    st.markdown(
        "- They show **what the model relies on**, not what *causes* cancellations. The patterns come from "
        "past bookings at two Portuguese hotels (2015–2017) and may not hold elsewhere.\n"
        "- **LIME** is an approximation built from random samples: a low R² means it imitates the model "
        "poorly for this booking, and different random seeds can reorder its features slightly.\n"
        "- **SHAP** is exact for this model, but depends on the background sample used as the \"average booking\", "
        "and correlated features (e.g. market segment and distribution channel) can share credit.\n"
        f"- The model is not perfect: on unseen bookings it reached ROC-AUC {tm['roc_auc']:.2f} and caught "
        f"about {tm['recall']:.0%} of actual cancellations. Use it to support decisions, not replace them.")
with l2.expander("About the model", expanded=True):
    st.markdown(
        f"- **{meta['final_model']}** (gradient-boosted trees), chosen over logistic regression and other "
        "tree models with 5-fold cross-validation.\n"
        f"- **Held-out test set:** ROC-AUC {tm['roc_auc']:.3f} · accuracy {tm['accuracy']:.3f} · "
        f"precision {tm['precision']:.3f} · recall {tm['recall']:.3f} · F1 {tm['f1']:.3f}\n"
        "- **Data:** Hotel Booking Demand (Antonio, de Almeida & Nunes, 2019), after removing duplicates, "
        "invalid rows and columns that leak the outcome.\n"
        "- The app only **loads** the saved model; it never retrains.")
