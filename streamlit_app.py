"""Logistic Analytics - Databricks App.

Workforce overtime and vessel delay predictions (Model Serving) with an
embedded Databricks Genie assistant on every page.
"""
from datetime import date, datetime
import html
import json
import os
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import DataframeSplitInput

st.set_page_config(
    page_title="Logistic Analytics",
    page_icon=":material/directions_boat:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OVERTIME_ENDPOINT = "employee-overtime-predictor"
VESSEL_ENDPOINT = "vessel_delay_predictor"
GENIE_SPACE_ID = "01f1c7b251aa12e3ba2411c717833019"
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")

# Design tokens: slate gray + sky blue
SKY_900 = "#0c4a6e"
SKY_700 = "#0369a1"
SKY_600 = "#0284c7"
SKY_400 = "#38bdf8"
SKY_200 = "#bae6fd"
SKY_50 = "#f0f9ff"
GRAY_900 = "#0f172a"
GRAY_700 = "#334155"
GRAY_500 = "#64748b"
GRAY_400 = "#94a3b8"
GRAY_300 = "#cbd5e1"
GRAY_200 = "#e2e8f0"
GRAY_100 = "#f1f5f9"
SEQ_SCALE = [SKY_200, SKY_400, SKY_600, SKY_900]

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, button, input, textarea, select {{ font-family: 'Inter', system-ui, sans-serif; }}

.stApp {{ background: #f5f7fa; color: {GRAY_900}; }}
[data-testid="stHeader"] {{ background: rgba(245,247,250,0.9); }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ color: {GRAY_900}; letter-spacing: -0.01em; }}
p {{ color: {GRAY_700}; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {GRAY_200}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.brand {{ display: flex; align-items: center; gap: 10px; padding: 2px 0 6px 0; }}
.brand-mark {{
    width: 34px; height: 34px; border-radius: 8px; background: {SKY_600}; color: #fff;
    font-weight: 700; font-size: 0.85rem; display: flex; align-items: center; justify-content: center;
}}
.brand-name {{ font-weight: 700; font-size: 0.98rem; color: {GRAY_900}; line-height: 1.15; }}
.brand-sub {{ font-size: 0.75rem; color: {GRAY_500}; }}
.nav-label {{ font-size: 0.7rem; font-weight: 600; color: {GRAY_400}; letter-spacing: 0.08em; text-transform: uppercase; margin: 14px 0 6px 2px; }}

[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
    width: 100%; padding: 8px 10px; border-radius: 6px; border-left: 3px solid transparent; margin: 0;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ color: {GRAY_700}; font-weight: 500; font-size: 0.9rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {GRAY_100}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {SKY_50}; border-left-color: {SKY_600}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {SKY_700}; font-weight: 600; }}

.side-stat {{ display: flex; justify-content: space-between; font-size: 0.82rem; color: {GRAY_500}; padding: 5px 2px; border-bottom: 1px solid {GRAY_100}; }}
.side-stat b {{ color: {GRAY_900}; font-weight: 600; }}
.status-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: {SKY_600}; margin-right: 6px; vertical-align: middle; }}

/* Page header */
.page-header {{ border-bottom: 1px solid {GRAY_200}; padding-bottom: 14px; margin-bottom: 20px; }}
.crumb {{ font-size: 0.78rem; color: {GRAY_500}; margin-bottom: 4px; }}
.crumb span {{ color: {GRAY_400}; margin: 0 6px; }}
.page-header h1 {{ font-size: 1.6rem; font-weight: 700; margin: 0; padding: 0; color: {GRAY_900}; }}
.page-header p {{ margin: 4px 0 0 0; color: {GRAY_500}; font-size: 0.93rem; }}

/* KPI cards */
.kpi {{ background: #fff; border: 1px solid {GRAY_200}; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; min-height: 96px; }}
.kpi-label {{ font-size: 0.76rem; font-weight: 500; color: {GRAY_500}; }}
.kpi-value {{ font-size: 1.45rem; font-weight: 600; color: {GRAY_900}; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi-sub {{ font-size: 0.76rem; color: {GRAY_400}; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi.accent {{ border-top: 3px solid {SKY_600}; }}

/* Section titles */
.section-title {{ font-size: 0.95rem; font-weight: 600; color: {GRAY_900}; margin: 0 0 2px 0; }}
.section-sub {{ font-size: 0.8rem; color: {GRAY_500}; margin: 0 0 10px 0; }}

/* Bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: #fff; border-color: {GRAY_200} !important; border-radius: 8px; }}

/* Badges */
.badge {{ display: inline-block; padding: 2px 9px; border-radius: 4px; font-size: 0.74rem; font-weight: 600; margin: 2px 6px 2px 0; border: 1px solid; }}
.badge.neutral {{ background: {GRAY_100}; color: {GRAY_700}; border-color: {GRAY_200}; }}
.badge.info {{ background: {SKY_50}; color: {SKY_700}; border-color: {SKY_200}; }}
.badge.warn {{ background: #fffbeb; color: #b45309; border-color: #fde68a; }}
.badge.risk {{ background: #fef2f2; color: #b91c1c; border-color: #fecaca; }}

/* Result panel */
.result {{ background: #fff; border: 1px solid {GRAY_200}; border-left: 4px solid var(--c); border-radius: 8px; padding: 16px 20px; margin: 14px 0; }}
.result-title {{ font-size: 1rem; font-weight: 600; color: {GRAY_900}; margin: 6px 0 4px 0; }}
.result p {{ margin: 2px 0; font-size: 0.9rem; color: {GRAY_700}; }}

/* Rate bar */
.rate {{ margin: 6px 0 14px 0; }}
.rate-head {{ display: flex; justify-content: space-between; font-size: 0.8rem; color: {GRAY_500}; margin-bottom: 6px; }}
.rate-head b {{ color: {GRAY_900}; font-weight: 600; }}
.rate-track {{ height: 8px; background: {GRAY_100}; border-radius: 4px; overflow: hidden; }}
.rate-fill {{ height: 100%; background: {SKY_600}; border-radius: 4px; }}

/* Buttons */
div.stButton > button, div.stFormSubmitButton > button {{
    border-radius: 6px; font-weight: 500; font-size: 0.88rem; transition: background .12s, border-color .12s;
}}
div.stButton > button[kind="secondary"] {{ background: #fff; color: {GRAY_700}; border: 1px solid {GRAY_300}; }}
div.stButton > button[kind="secondary"]:hover {{ border-color: {SKY_600}; color: {SKY_700}; background: {SKY_50}; }}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button {{ background: {SKY_600}; color: #fff; border: 1px solid {SKY_600}; }}
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {{ background: {SKY_700}; border-color: {SKY_700}; color: #fff; }}
div.stButton > button p, div.stFormSubmitButton > button p {{ color: inherit !important; }}

/* Inputs */
[data-baseweb="select"] > div, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input {{
    border-radius: 6px !important; background: #fff !important;
}}
label, [data-testid="stWidgetLabel"] p {{ color: {GRAY_700} !important; font-weight: 500; font-size: 0.85rem; }}

/* Chat, tabs, expander, tables */
[data-testid="stChatMessage"] {{ background: #fff; border: 1px solid {GRAY_200}; border-radius: 8px; padding: 10px 14px; }}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {{ color: {GRAY_900} !important; font-size: 0.92rem; }}
[data-testid="stExpander"] {{ border: 1px solid {GRAY_200}; border-radius: 6px; background: #fff; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 18px; border-bottom: 1px solid {GRAY_200}; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 2px; font-weight: 500; color: {GRAY_500}; }}
.stTabs [aria-selected="true"] {{ color: {SKY_700} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {SKY_600}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {GRAY_200}; border-radius: 6px; }}

.genie-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }}
.genie-title {{ font-size: 0.95rem; font-weight: 600; color: {GRAY_900}; }}
.genie-tag {{ font-size: 0.72rem; color: {SKY_700}; background: {SKY_50}; border: 1px solid {SKY_200}; padding: 1px 8px; border-radius: 4px; font-weight: 600; }}
.empty {{ text-align: center; padding: 28px 10px 18px 10px; }}
.empty h3 {{ font-size: 1.15rem; font-weight: 600; margin: 0 0 4px 0; padding: 0; }}
.empty p {{ color: {GRAY_500}; font-size: 0.9rem; margin: 0; }}
.group-label {{ font-size: 0.78rem; font-weight: 600; color: {GRAY_500}; text-transform: uppercase; letter-spacing: 0.06em; margin: 6px 0 8px 0; }}
hr {{ border-color: {GRAY_200}; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("genie", {})

# ---------------------------------------------------------------------------
# Bundled data
# ---------------------------------------------------------------------------
_DATA_DIR = Path(__file__).parent
with open(_DATA_DIR / "vessel_data.json") as _f:
    _vdata = json.load(_f)
VESSEL_RECORDS = _vdata["records"]
VESSEL_STATS = _vdata["stats"]
VESSEL_LOOKUP = {r["l"]: r for r in VESSEL_RECORDS}

with open(_DATA_DIR / "employee_data.json") as _ef:
    _edata = json.load(_ef)
_EMP_SUMMARIES = _edata["employees"]
_EMP_RECORD_MAP = {}
for _rec in _edata["records"]:
    _EMP_RECORD_MAP.setdefault(_rec["g"], []).append(_rec)


@st.cache_data
def vessel_stats_frame():
    rows = [
        {"vessel": n, "schedules": float(s[0]), "late": float(s[1]),
         "delay_rate": float(s[2]), "avg_delay": float(s[3])}
        for n, s in VESSEL_STATS.items()
    ]
    return pd.DataFrame(rows)


@st.cache_data
def employee_frame():
    df = pd.DataFrame(_EMP_SUMMARIES)
    for c in ("p", "t", "o"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def get_employee_list():
    return [
        {
            "user_guid": e["g"],
            "total_shifts": e["t"],
            "overtime_shifts": e["o"],
            "overtime_pct": e["p"],
            "first_date": e["fd"],
            "last_date": e["ld"],
            "label": f"{e['g'][:8]}  ·  {e['t']} shifts  ·  {e['p']}% overtime",
        }
        for e in _EMP_SUMMARIES
    ]


def get_employee_history(user_guid, before_date_str):
    recs = [r for r in _EMP_RECORD_MAP.get(user_guid, []) if r["d"] < before_date_str]
    if not recs:
        return None
    work_days = len({r["d"] for r in recs})
    if work_days == 0:
        return None
    overtime_days = sum(1 for r in recs if r["ol"] == 1)
    return {
        "work_days": work_days,
        "overtime_days": overtime_days,
        "overtime_rate": round(overtime_days / work_days, 4),
    }


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value))


def page_header(title, subtitle):
    st.markdown(
        f'<div class="page-header"><div class="crumb">Logistic Analytics<span>/</span>{esc(title)}</div>'
        f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title, subtitle=None):
    sub = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="section-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def kpi_html(label, value, sub="", accent=False):
    cls = "kpi accent" if accent else "kpi"
    return (
        f'<div class="{cls}"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value" title="{esc(value)}">{esc(value)}</div>'
        f'<div class="kpi-sub">{esc(sub) if sub else "&nbsp;"}</div></div>'
    )


def kpi_row(items):
    cols = st.columns(len(items))
    for i, (col, item) in enumerate(zip(cols, items)):
        label, value = item[0], item[1]
        sub = item[2] if len(item) > 2 else ""
        col.markdown(kpi_html(label, value, sub, accent=(i == 0)), unsafe_allow_html=True)


def badges(items):
    st.markdown(
        "".join(f'<span class="badge {kind}">{esc(text)}</span>' for text, kind in items),
        unsafe_allow_html=True,
    )


def rate_bar(label, pct):
    pct = max(0.0, min(100.0, float(pct)))
    st.markdown(
        f'<div class="rate"><div class="rate-head"><span>{esc(label)}</span><b>{pct:.1f}%</b></div>'
        f'<div class="rate-track"><div class="rate-fill" style="width:{pct:.1f}%"></div></div></div>',
        unsafe_allow_html=True,
    )


def result_panel(title, prediction, description, detail, positive):
    color = "#dc2626" if positive else SKY_600
    status = ("Positive", "risk") if positive else ("Negative", "info")
    st.markdown(
        f'<div class="result" style="--c:{color}">'
        f'<span class="badge {status[1]}">{status[0]}</span><span class="badge neutral">Class {esc(prediction)}</span>'
        f'<div class="result-title">{esc(title)}</div>'
        f'<p><strong>{esc(description)}</strong></p><p>{esc(detail)}</p></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=320):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=GRAY_700),
        legend=dict(orientation="h", y=-0.2, title=None),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRAY_300, font_color=GRAY_900),
        coloraxis_showscale=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRAY_300, tickfont=dict(color=GRAY_500))
    fig.update_yaxes(gridcolor=GRAY_100, zeroline=False, linecolor=GRAY_300, tickfont=dict(color=GRAY_500))
    return fig


# ---------------------------------------------------------------------------
# Model Serving
# ---------------------------------------------------------------------------
def predict(endpoint, features):
    client = WorkspaceClient()
    columns = list(features.keys())
    response = client.serving_endpoints.query(
        name=endpoint,
        dataframe_split=DataframeSplitInput(columns=columns, data=[[features[c] for c in columns]]),
    )
    predictions = getattr(response, "predictions", None)
    if not predictions:
        raise RuntimeError("The serving endpoint returned no prediction.")
    return int(predictions[0])


def save_result(module, prediction, description):
    st.session_state.history.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "module": module,
        "prediction": int(prediction),
        "result": description,
    })


# ---------------------------------------------------------------------------
# Databricks Genie
# ---------------------------------------------------------------------------
def genie_state(ctx):
    store = st.session_state.genie
    if ctx not in store:
        store[ctx] = {"conv": None, "messages": [], "pending": None}
    return store[ctx]


def _to_frame(statement_response):
    columns = [c.name for c in statement_response.manifest.schema.columns]
    df = pd.DataFrame(statement_response.result.data_array, columns=columns)
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df


def ask_genie(question, ctx):
    """Send a question to the Genie space. Each page keeps its own conversation."""
    state = genie_state(ctx)
    client = WorkspaceClient()
    result = {"text": "", "sql": None, "data": None, "suggestions": []}

    try:
        if state["conv"] is None:
            msg = client.genie.start_conversation_and_wait(space_id=GENIE_SPACE_ID, content=question)
            state["conv"] = msg.conversation_id
        else:
            msg = client.genie.create_message_and_wait(
                space_id=GENIE_SPACE_ID, conversation_id=state["conv"], content=question
            )
    except Exception as err:
        state["conv"] = None
        result["text"] = (
            "Genie could not answer this question.\n\n"
            f"`{err}`\n\n"
            "Try rephrasing the question or clearing the conversation. If the problem continues, "
            "confirm the app's service principal can read the tables used by the Genie space."
        )
        return result

    for att in msg.attachments or []:
        if att.text and att.text.content:
            result["text"] += att.text.content + "\n\n"
        if att.query:
            if att.query.description:
                result["text"] += att.query.description + "\n\n"
            if att.query.query:
                result["sql"] = att.query.query
            for attempt in range(6):
                try:
                    qr = client.genie.get_message_query_result_by_attachment(
                        space_id=GENIE_SPACE_ID,
                        conversation_id=msg.conversation_id,
                        message_id=msg.message_id,
                        attachment_id=att.attachment_id,
                    )
                    sr = qr.statement_response
                    if sr and sr.result and sr.result.data_array:
                        result["data"] = _to_frame(sr)
                        break
                    state_value = getattr(getattr(getattr(sr, "status", None), "state", None), "value", None)
                    if state_value in ("SUCCEEDED", "FAILED", "CANCELED", "CLOSED"):
                        break
                except Exception:
                    pass
                if attempt < 5:
                    time.sleep(3)
        suggested = getattr(att, "suggested_questions", None)
        if suggested is not None:
            result["suggestions"].extend(list(getattr(suggested, "questions", None) or []))

    if not result["text"].strip():
        result["text"] = f"Genie could not process that question: {msg.error}" if msg.error else "Results:"
    return result


def auto_chart(df):
    """Return a chart for a Genie result when the shape suits one."""
    if df is None or df.empty or df.shape[1] < 2 or len(df) > 500:
        return None
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in df.columns if c not in num]
    if not num:
        return None
    if cat:
        x, y = cat[0], num[-1]
    elif len(num) >= 2:
        x, y = num[0], num[1]
    else:
        return None
    data = df.head(30)
    if any(k in str(x).lower() for k in ("date", "month", "year", "week", "day", "time", "period")):
        fig = px.line(data.sort_values(x), x=x, y=y, markers=True)
        fig.update_traces(line=dict(color=SKY_600, width=2), marker=dict(color=SKY_600, size=6))
    else:
        fig = px.bar(data, x=x, y=y)
        fig.update_traces(marker_color=SKY_600, marker_line_width=0)
    return style_fig(fig, height=300)


def render_answer(message, key):
    st.markdown(message["content"])
    df = message.get("data")
    if df is not None and not df.empty:
        fig = auto_chart(df)
        if fig is not None:
            t_table, t_chart = st.tabs(["Table", "Chart"])
            with t_table:
                st.dataframe(df, use_container_width=True, hide_index=True)
            with t_chart:
                st.plotly_chart(fig, use_container_width=True, key=f"chart_{key}", config={"displaylogo": False})
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df):,} rows")
    if message.get("sql"):
        with st.expander("View SQL"):
            st.code(message["sql"], language="sql")


def append_answer(state, r):
    state["messages"].append({
        "role": "assistant",
        "content": r["text"].strip() or "Results:",
        "sql": r["sql"],
        "data": r["data"],
        "suggestions": r["suggestions"],
    })


USER_AVATAR = ":material/person:"
GENIE_AVATAR = ":material/auto_awesome:"


def genie_panel(ctx, suggestions, title="Ask Genie"):
    """Embedded Genie assistant shown on every page."""
    state = genie_state(ctx)
    with st.container(border=True):
        st.markdown(
            f'<div class="genie-head"><span class="genie-title">{esc(title)}</span>'
            f'<span class="genie-tag">Databricks Genie</span></div>',
            unsafe_allow_html=True,
        )
        if not state["messages"]:
            st.caption("Ask a question in plain language. Genie queries your Databricks tables and returns the answer with its SQL.")

        for i, m in enumerate(state["messages"]):
            with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else GENIE_AVATAR):
                if m["role"] == "user":
                    st.markdown(m["content"])
                else:
                    render_answer(m, f"{ctx}_{i}")

        ideas = suggestions
        if state["messages"] and state["messages"][-1].get("suggestions"):
            ideas = state["messages"][-1]["suggestions"]
        ideas = list(ideas)[:3]
        if ideas:
            cols = st.columns(len(ideas))
            for j, (col, q) in enumerate(zip(cols, ideas)):
                if col.button(q, key=f"gs_{ctx}_{len(state['messages'])}_{j}", use_container_width=True):
                    state["pending"] = q

        with st.form(key=f"gf_{ctx}", clear_on_submit=True, border=False):
            c1, c2 = st.columns([7, 1])
            q = c1.text_input("Question", placeholder="Ask a question about your logistics data", label_visibility="collapsed")
            sent = c2.form_submit_button("Ask", use_container_width=True)
        if sent and q and q.strip():
            state["pending"] = q.strip()

        if state["messages"] and st.button("Clear conversation", key=f"gc_{ctx}", icon=":material/refresh:"):
            state.update(conv=None, messages=[], pending=None)
            st.rerun()

        if state["pending"]:
            question = state["pending"]
            state["pending"] = None
            state["messages"].append({"role": "user", "content": question})
            with st.spinner("Querying Genie..."):
                append_answer(state, ask_genie(question, ctx))
            st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
PAGES = {
    "Dashboard": ":material/dashboard:",
    "Employee Overtime": ":material/groups:",
    "Vessel Delay": ":material/directions_boat:",
    "Prediction Trends": ":material/monitoring:",
    "Genie Assistant": ":material/chat:",
}

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">LA</div><div>'
        '<div class="brand-name">Logistic Analytics</div>'
        '<div class="brand-sub">Operations intelligence</div></div></div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("navigation_target"):
        st.session_state["nav_page"] = st.session_state.pop("navigation_target")

    st.markdown('<div class="nav-label">Menu</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        key="nav_page",
        format_func=lambda p: f"{PAGES[p]} {p}",
        label_visibility="collapsed",
    )

    st.markdown('<div class="nav-label">Quick question</div>', unsafe_allow_html=True)
    with st.form("sidebar_genie", clear_on_submit=True, border=False):
        quick_q = st.text_input("Quick question", placeholder="Ask Genie", label_visibility="collapsed")
        quick_send = st.form_submit_button("Ask Genie", use_container_width=True)
    if quick_send and quick_q and quick_q.strip():
        genie_state("main")["pending"] = quick_q.strip()
        st.session_state["navigation_target"] = "Genie Assistant"
        st.rerun()

    genie_count = sum(
        sum(1 for m in s["messages"] if m["role"] == "user") for s in st.session_state.genie.values()
    )
    st.markdown('<div class="nav-label">Session</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-stat"><span>Predictions</span><b>{len(st.session_state.history)}</b></div>'
        f'<div class="side-stat"><span>Genie questions</span><b>{genie_count}</b></div>'
        f'<div class="side-stat"><span><span class="status-dot"></span>Genie space</span><b>Connected</b></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Shared: prediction trends
# ---------------------------------------------------------------------------
def show_trends():
    df = pd.DataFrame(st.session_state.history)
    total = len(df)
    ot = int((df["module"] == "Employee Overtime").sum()) if total else 0
    vd = int((df["module"] == "Vessel Delay").sum()) if total else 0
    pos = int(df["prediction"].sum()) if total else 0

    kpi_row([
        ("Total predictions", total, "Current session"),
        ("Overtime predictions", ot, "Employee model"),
        ("Vessel predictions", vd, "Vessel model"),
        ("Positive results", pos, "Overtime or late"),
    ])

    if not total:
        st.info("No predictions in this session yet. Run a prediction from Employee Overtime or Vessel Delay.")
        return

    df["#"] = df.groupby("module").cumcount() + 1
    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            section_title("Prediction history", "Predicted class per request")
            fig = px.line(
                df, x="#", y="prediction", color="module", markers=True, line_shape="hv",
                color_discrete_map={"Employee Overtime": GRAY_500, "Vessel Delay": SKY_600},
            )
            fig.update_yaxes(tickvals=[0, 1], range=[-0.2, 1.2], title="Class")
            fig.update_xaxes(title="Request #")
            st.plotly_chart(style_fig(fig, 280), use_container_width=True, key="trend_line", config={"displaylogo": False})
    with right:
        with st.container(border=True):
            section_title("Outcome by model", "Count of results")
            counts = df.assign(outcome=df["prediction"].map({1: "Positive", 0: "Negative"})) \
                .groupby(["module", "outcome"]).size().reset_index(name="count")
            fig = px.bar(
                counts, x="module", y="count", color="outcome", barmode="group",
                color_discrete_map={"Positive": SKY_600, "Negative": GRAY_300},
            )
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            st.plotly_chart(style_fig(fig, 280), use_container_width=True, key="trend_bar", config={"displaylogo": False})

    with st.container(border=True):
        section_title("Recent predictions")
        st.dataframe(
            df.drop(columns=["#"]).iloc[::-1].rename(columns=str.title),
            use_container_width=True, hide_index=True,
        )


CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Dashboard":
    page_header("Dashboard", "Overview of fleet punctuality and workforce overtime.")

    vs = vessel_stats_frame()
    emp = employee_frame()
    total_sched = vs["schedules"].sum()
    late_rate = (vs["late"].sum() / total_sched * 100) if total_sched else 0

    kpi_row([
        ("Vessels tracked", f"{len(vs):,}", f"{int(total_sched):,} schedules"),
        ("Late arrival rate", f"{late_rate:.1f}%", "All schedules"),
        ("Employees", f"{len(emp):,}", f"{int(emp['t'].sum()):,} shifts"),
        ("Average overtime rate", f"{emp['p'].mean():.1f}%", "Per employee"),
    ])

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            section_title("Highest delay rate by vessel", "Vessels with at least 3 schedules")
            top = vs[vs["schedules"] >= 3]
            top = (top if not top.empty else vs).sort_values("delay_rate", ascending=False).head(10).sort_values("delay_rate")
            fig = px.bar(
                top, x="delay_rate", y="vessel", orientation="h", text="delay_rate",
                hover_data={"schedules": True, "late": True, "avg_delay": ":.1f"},
                labels={"delay_rate": "Delay rate (%)", "vessel": "", "avg_delay": "Avg delay (days)"},
            )
            fig.update_traces(marker_color=SKY_600, texttemplate="%{text:.0f}%", textposition="outside",
                              textfont_color=GRAY_700, marker_line_width=0)
            st.plotly_chart(style_fig(fig, 360), use_container_width=True, key="dash_vessels", config=CHART_CONFIG)
    with right:
        with st.container(border=True):
            section_title("Employees by overtime level", "Share of shifts worked as overtime")
            bands = pd.DataFrame({
                "level": ["Low (<25%)", "Moderate (25-50%)", "High (>50%)"],
                "employees": [
                    int((emp["p"] < 25).sum()),
                    int(((emp["p"] >= 25) & (emp["p"] <= 50)).sum()),
                    int((emp["p"] > 50).sum()),
                ],
            })
            fig = px.bar(bands, x="level", y="employees", text="employees", color="level",
                         color_discrete_sequence=[SKY_200, SKY_400, SKY_700])
            fig.update_traces(textposition="outside", textfont_color=GRAY_700, marker_line_width=0)
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
            st.plotly_chart(style_fig(fig, 360), use_container_width=True, key="dash_emp", config=CHART_CONFIG)

    c1, c2, c3 = st.columns(3)
    for col, (title, text, target, icon) in zip((c1, c2, c3), [
        ("Employee Overtime", "Predict overtime for an employee from shift history.", "Employee Overtime", ":material/groups:"),
        ("Vessel Delay", "Predict whether a vessel schedule will arrive late.", "Vessel Delay", ":material/directions_boat:"),
        ("Genie Assistant", "Ask questions about your data in plain language.", "Genie Assistant", ":material/chat:"),
    ]):
        with col:
            with st.container(border=True):
                section_title(title, text)
                if st.button(f"Open {title}", key=f"go_{target}", icon=icon, use_container_width=True):
                    st.session_state["navigation_target"] = target
                    st.rerun()

    genie_panel("dashboard", [
        "Which vessels arrived late this year?",
        "Show late arrivals by month this year",
        "Top 10 customers by cargo tonnage",
    ])

elif page == "Employee Overtime":
    page_header("Employee Overtime", "Predict whether an employee will work overtime on a given date and shift.")

    employees = get_employee_list()
    emp_map = {e["label"]: e for e in employees}
    selected_label = st.selectbox("Employee", list(emp_map.keys()), index=None, placeholder="Search by employee ID")

    ideas = [
        "How many overtime shifts happened each month?",
        "Top 10 employees by overtime shifts",
        "Overtime rate by day of week",
    ]

    if selected_label:
        emp = emp_map[selected_label]
        ideas = [
            f"How many overtime shifts did employee {emp['user_guid']} work each month?",
            "Overtime rate by day of week",
            "Top 10 employees by overtime shifts",
        ]

        kpi_row([
            ("Employee ID", emp["user_guid"][:8], emp["user_guid"]),
            ("Total shifts", f"{emp['total_shifts']:,}", f"{emp['first_date']} to {emp['last_date']}"),
            ("Overtime shifts", f"{emp['overtime_shifts']:,}", "Historical"),
            ("Overtime rate", f"{emp['overtime_pct']}%", "Of all shifts"),
        ])

        with st.container(border=True):
            section_title("Prediction inputs")
            c1, c2 = st.columns(2)
            pred_date = c1.date_input("Work date", value=date.today())
            shift = c2.number_input("Shift number", min_value=1, max_value=48, value=1, help="Valid range: 1-48")

            is_weekend = pred_date.weekday() >= 5
            history = get_employee_history(emp["user_guid"], str(pred_date))

            if history:
                rate = history["overtime_rate"]
                k1, k2, k3 = st.columns(3)
                k1.markdown(kpi_html("Previous work days", history["work_days"]), unsafe_allow_html=True)
                k2.markdown(kpi_html("Previous overtime days", history["overtime_days"]), unsafe_allow_html=True)
                k3.markdown(kpi_html("Previous overtime rate", f"{rate:.1%}"), unsafe_allow_html=True)

                notes = [("Weekend shift" if is_weekend else "Weekday shift", "warn" if is_weekend else "neutral")]
                if rate > 0.5:
                    notes.append(("High overtime history", "risk"))
                elif rate > 0.25:
                    notes.append(("Moderate overtime history", "warn"))
                else:
                    notes.append(("Low overtime history", "info"))
                if shift >= 8:
                    notes.append((f"Shift {shift}: late-shift range", "warn"))
                badges(notes)

                run = st.button("Run prediction", type="primary", icon=":material/play_arrow:")
            else:
                run = False
                st.info("No history found for this employee before the selected date. Choose a later date.")

        if history and run:
            features = {
                "previous_overtime_days": history["overtime_days"],
                "previous_work_days": history["work_days"],
                "previous_overtime_rate": history["overtime_rate"],
                "shift_number": int(shift),
                "work_month": pred_date.month,
                "work_day_of_week": pred_date.weekday(),
                "work_day_of_month": pred_date.day,
            }
            with st.spinner("Requesting prediction..."):
                try:
                    result = predict(OVERTIME_ENDPOINT, features)
                    description = (
                        "Likely to work overtime." if result == 1 else "Not expected to work overtime."
                    )
                    save_result("Employee Overtime", result, f"{emp['user_guid'][:8]}: {description}")
                    left, right = st.columns([3, 2])
                    with left:
                        result_panel(
                            f"Employee {emp['user_guid'][:8]} on {pred_date:%d %b %Y}, shift {shift}",
                            result, description,
                            f"Based on {history['work_days']} previous work days with "
                            f"{history['overtime_days']} overtime days.",
                            positive=(result == 1),
                        )
                    with right:
                        with st.container(border=True):
                            section_title("Reference rates")
                            rate_bar("Employee historical overtime", history["overtime_rate"] * 100)
                            rate_bar("Typical weekend overtime" if is_weekend else "Typical weekday overtime",
                                     50 if is_weekend else 15)
                except Exception as error:
                    st.error("Prediction failed. See details below.")
                    st.exception(error)
    else:
        with st.container(border=True):
            section_title("Overtime rate distribution", "Number of employees by share of overtime shifts")
            fig = px.histogram(employee_frame(), x="p", nbins=20, labels={"p": "Overtime rate (%)"})
            fig.update_traces(marker_color=SKY_600, marker_line_color="#ffffff", marker_line_width=1)
            fig.update_layout(yaxis_title="Employees", bargap=0.04)
            st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="ot_hist", config=CHART_CONFIG)

    genie_panel("overtime", ideas)

elif page == "Vessel Delay":
    page_header("Vessel Delay", "Predict whether a scheduled vessel will arrive later than planned.")

    selected = st.selectbox(
        "Vessel schedule",
        [r["l"] for r in VESSEL_RECORDS],
        index=None,
        placeholder="Search by vessel, customer or date",
    )

    ideas = [
        "Which vessels arrived late this year?",
        "Average delay days by vessel",
        "Vessel count by terminal",
    ]

    if selected:
        rec = VESSEL_LOOKUP[selected]
        total_sch, late_count, delay_rate, avg_delay = VESSEL_STATS.get(rec["n"], [0, 0, 0, 0])
        ideas = [
            f"Show all arrivals for vessel {rec['n']} with delay days",
            f"Average delay for {rec['n']} by year",
            "Which vessels arrived late this year?",
        ]

        kpi_row([
            ("Vessel", rec["n"]),
            ("Customer", rec["c"]),
            ("Scheduled arrival", rec["d"]),
            ("Cargo", f"{rec['t']:,.0f} MT"),
        ])

        with st.container(border=True):
            section_title("Historical performance", f"All recorded schedules for {rec['n']}")
            left, right = st.columns([3, 2])
            with left:
                k1, k2, k3 = st.columns(3)
                k1.markdown(kpi_html("Schedules", total_sch), unsafe_allow_html=True)
                k2.markdown(kpi_html("Late arrivals", late_count), unsafe_allow_html=True)
                k3.markdown(kpi_html("Avg delay", f"{avg_delay:.1f} days"), unsafe_allow_html=True)
            with right:
                rate_bar("Historical delay rate", delay_rate)
                fleet = vessel_stats_frame()
                fleet_rate = fleet["late"].sum() / fleet["schedules"].sum() * 100 if fleet["schedules"].sum() else 0
                rate_bar("Fleet average", fleet_rate)

            run = st.button("Run prediction", type="primary", icon=":material/play_arrow:")

        if run:
            with st.spinner("Requesting prediction..."):
                try:
                    result = predict(VESSEL_ENDPOINT, rec["f"])
                    description = (
                        "High delay risk: predicted to arrive late." if result == 1
                        else "Low delay risk: no calendar-day delay predicted."
                    )
                    save_result("Vessel Delay", result, f"{rec['n']}: {description}")
                    result_panel(
                        f"{rec['n']}, arriving {rec['d']}",
                        result, description,
                        f"Historical delay rate {delay_rate}% across {total_sch} schedules. "
                        "The model predicts calendar-day lateness, not hours of delay.",
                        positive=(result == 1),
                    )
                except Exception as error:
                    st.error("Prediction failed. See details below.")
                    st.exception(error)
    else:
        with st.container(border=True):
            section_title("Fleet delay overview", "Each point is a vessel. Point size shows average delay in days.")
            vs = vessel_stats_frame()
            fig = px.scatter(
                vs, x="schedules", y="delay_rate", size=vs["avg_delay"].clip(lower=0) + 1,
                hover_name="vessel", size_max=26,
                hover_data={"schedules": True, "late": True, "avg_delay": ":.1f", "delay_rate": ":.1f"},
                labels={"schedules": "Schedules", "delay_rate": "Delay rate (%)", "late": "Late", "avg_delay": "Avg delay (days)"},
            )
            fig.update_traces(marker=dict(color=SKY_600, opacity=0.55, line=dict(width=1, color=SKY_700)))
            st.plotly_chart(style_fig(fig, 360), use_container_width=True, key="vd_scatter", config=CHART_CONFIG)

    genie_panel("vessel", ideas)

elif page == "Prediction Trends":
    page_header("Prediction Trends", "Predictions submitted during the current session.")
    show_trends()
    genie_panel("trends", [
        "Compare late arrivals by year",
        "Overtime shifts by month for the last 12 months",
        "Average delay days by arrival month",
    ])

elif page == "Genie Assistant":
    page_header("Genie Assistant", "Ask questions about vessels, overtime and cargo. Answers come from your Databricks tables.")
    state = genie_state("main")

    if state["messages"]:
        _, right = st.columns([6, 1])
        if right.button("New chat", icon=":material/add:", use_container_width=True):
            state.update(conv=None, messages=[], pending=None)
            st.rerun()

    for i, m in enumerate(state["messages"]):
        with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else GENIE_AVATAR):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_answer(m, f"main_{i}")

    GROUPS = {
        "Vessels": [
            "Which vessels arrived late this year?",
            "Average delay days by vessel",
            "Late arrivals by month this year",
        ],
        "Workforce": [
            "How many overtime shifts happened each month?",
            "Top 10 employees by overtime shifts",
            "Overtime rate by day of week",
        ],
        "Cargo and customers": [
            "Top 10 customers by cargo tonnage",
            "Average cargo tonnage by arrival month",
            "Vessel count by terminal",
        ],
    }

    if not state["messages"] and not state["pending"]:
        with st.container(border=True):
            st.markdown(
                '<div class="empty"><h3>What would you like to know?</h3>'
                '<p>Choose a suggested question or type your own below.</p></div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(3)
            for col, (group, questions) in zip(cols, GROUPS.items()):
                with col:
                    st.markdown(f'<div class="group-label">{esc(group)}</div>', unsafe_allow_html=True)
                    for k, q in enumerate(questions):
                        if st.button(q, key=f"quick_{group}_{k}", use_container_width=True):
                            state["pending"] = q
                            st.rerun()
    elif state["messages"] and state["messages"][-1].get("suggestions"):
        ideas = state["messages"][-1]["suggestions"][:3]
        st.caption("Suggested follow-ups")
        cols = st.columns(len(ideas))
        for k, (col, q) in enumerate(zip(cols, ideas)):
            if col.button(q, key=f"follow_{len(state['messages'])}_{k}", use_container_width=True):
                state["pending"] = q
                st.rerun()

    prompt = st.chat_input("Ask a question about your logistics data")
    if prompt:
        state["pending"] = prompt

    if state["pending"]:
        question = state["pending"]
        state["pending"] = None
        state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(question)
        with st.chat_message("assistant", avatar=GENIE_AVATAR):
            with st.spinner("Querying Genie..."):
                append_answer(state, ask_genie(question, "main"))
        st.rerun()
