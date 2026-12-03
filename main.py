from datetime import datetime, date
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
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

OVERTIME_ENDPOINT = "employee-overtime-predictor"
VESSEL_ENDPOINT = "vessel_delay_predictor"
GENIE_SPACE_ID = "01f1c7b251aa12e3ba2411c717833019"
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")

GRADIENT_SCALE = ["#06b6d4", "#6366f1", "#a855f7", "#ec4899", "#f43f5e"]

# =====================================================================
# Theme
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, button, input, textarea { font-family: 'Inter', sans-serif; }

.stApp {
    background:
        radial-gradient(circle at 0% 0%, #e0e7ff 0%, transparent 35%),
        radial-gradient(circle at 100% 0%, #fce7f3 0%, transparent 35%),
        linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    color: #0f172a;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1400px; }
h1, h2, h3, h4 { color: #1e1b4b; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1b4b 0%, #312e81 55%, #581c87 100%);
}
[data-testid="stSidebar"] * { color: #e0e7ff; }
[data-testid="stSidebar"] input { color: #0f172a !important; background: #ffffff !important; border-radius: 10px !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 12px;
    padding: 10px 12px;
    width: 100%;
    transition: all .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,0.14); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #6366f1, #ec4899);
    border-color: transparent;
    box-shadow: 0 6px 18px rgba(236,72,153,0.35);
}
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 600; }
.brand { display: flex; gap: 12px; align-items: center; padding: 4px 2px 10px 2px; }
.brand .logo {
    width: 46px; height: 46px; border-radius: 14px;
    background: linear-gradient(135deg, #6366f1, #ec4899);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.45rem; box-shadow: 0 6px 18px rgba(236,72,153,0.4);
}
.brand .name { font-weight: 800; color: #ffffff !important; font-size: 1.12rem; line-height: 1.2; }
.brand .tag { font-size: 0.76rem; color: #c7d2fe !important; }
.side-pill {
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(255,255,255,0.08); border-radius: 12px;
    padding: 9px 12px; margin-bottom: 6px; font-size: 0.85rem;
}
.side-pill b { color: #ffffff !important; }
.side-title { font-size: 0.72rem; letter-spacing: .08em; font-weight: 700; color: #a5b4fc !important; margin: 6px 0 6px 2px; }
.live-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #34d399; box-shadow: 0 0 0 3px rgba(52,211,153,0.25); margin-right: 6px; }

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden; color: #ffffff;
    padding: 30px 34px; border-radius: 22px; margin-bottom: 22px;
    box-shadow: 0 14px 34px rgba(79,70,229,0.22);
}
.hero h1 { color: #ffffff !important; margin: 0 0 6px 0; font-weight: 800; font-size: 2rem; padding: 0; }
.hero p { color: rgba(255,255,255,0.92); margin: 0; font-size: 1.02rem; }
.hero .badge {
    display: inline-block; background: rgba(255,255,255,0.22); color: #ffffff;
    padding: 4px 12px; border-radius: 999px; font-size: 0.74rem;
    font-weight: 700; margin-bottom: 10px; letter-spacing: .06em;
}
.hero::after { content: ""; position: absolute; right: -70px; top: -70px; width: 240px; height: 240px; border-radius: 50%; background: rgba(255,255,255,0.12); }
.hero::before { content: ""; position: absolute; right: 120px; bottom: -90px; width: 180px; height: 180px; border-radius: 50%; background: rgba(255,255,255,0.08); }
.g-indigo { background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%); }
.g-amber { background: linear-gradient(120deg, #f59e0b 0%, #f97316 50%, #e11d48 100%); }
.g-ocean { background: linear-gradient(120deg, #0891b2 0%, #2563eb 55%, #4f46e5 100%); }
.g-emerald { background: linear-gradient(120deg, #059669 0%, #0d9488 50%, #0891b2 100%); }
.g-genie { background: linear-gradient(120deg, #7c3aed 0%, #c026d3 50%, #f43f5e 100%); }

/* ---------- KPI cards ---------- */
.kpi {
    background: #ffffff; border-radius: 18px; padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06); border: 1px solid #eef2f7;
    position: relative; overflow: hidden; min-height: 112px; margin-bottom: 12px;
}
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px; background: var(--c); }
.kpi .icon {
    position: absolute; right: 16px; top: 16px; width: 44px; height: 44px; border-radius: 14px;
    display: flex; align-items: center; justify-content: center; font-size: 1.35rem; background: var(--bg);
}
.kpi .label { font-size: 0.76rem; color: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; padding-right: 54px; }
.kpi .value { font-size: 1.65rem; font-weight: 800; color: #0f172a; margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-right: 54px; }
.kpi .sub { font-size: 0.8rem; color: #94a3b8; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---------- Section titles ---------- */
.section { display: flex; align-items: center; gap: 10px; margin: 26px 0 12px 0; font-size: 1.18rem; font-weight: 800; color: #1e1b4b; }
.section .dot { width: 12px; height: 12px; border-radius: 50%; background: linear-gradient(135deg, #6366f1, #ec4899); box-shadow: 0 0 0 4px rgba(99,102,241,0.15); }

/* ---------- Tool cards ---------- */
.tool {
    background: #ffffff; border-radius: 18px; padding: 20px; border: 1px solid #eef2f7;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06); min-height: 150px; position: relative; overflow: hidden; margin-bottom: 10px;
}
.tool::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 5px; background: linear-gradient(90deg, var(--c1), var(--c2)); }
.tool .ticon {
    width: 46px; height: 46px; border-radius: 14px; background: linear-gradient(135deg, var(--c1), var(--c2));
    display: flex; align-items: center; justify-content: center; font-size: 1.35rem; margin-bottom: 12px;
}
.tool h4 { margin: 0 0 4px 0; color: #0f172a; font-weight: 800; padding: 0; }
.tool p { color: #64748b; font-size: 0.9rem; margin: 0; }

/* ---------- Result cards ---------- */
.result { border-radius: 18px; padding: 22px 26px; margin: 18px 0; color: #ffffff; box-shadow: 0 12px 28px rgba(15,23,42,0.15); }
.result.bad { background: linear-gradient(120deg, #ef4444, #f97316); }
.result.good { background: linear-gradient(120deg, #10b981, #06b6d4); }
.result h3 { color: #ffffff !important; margin: 0 0 6px 0; font-weight: 800; padding: 0; }
.result p { color: rgba(255,255,255,0.96); margin: 3px 0; }
.result .cls { display: inline-block; background: rgba(255,255,255,0.22); padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.8rem; margin-bottom: 8px; }

/* ---------- Chips ---------- */
.chip { display: inline-block; padding: 7px 14px; border-radius: 999px; font-size: 0.86rem; font-weight: 600; margin: 4px 6px 4px 0; }
.chip.red { background: #fee2e2; color: #b91c1c; }
.chip.amber { background: #fef3c7; color: #b45309; }
.chip.green { background: #d1fae5; color: #047857; }
.chip.blue { background: #dbeafe; color: #1d4ed8; }
.chip.violet { background: #ede9fe; color: #6d28d9; }

/* ---------- Buttons ---------- */
div.stButton > button[kind="secondary"] {
    background: #ffffff; color: #4338ca; border: 1px solid #c7d2fe; border-radius: 12px;
    font-weight: 500; transition: all .15s ease; text-align: left;
}
div.stButton > button[kind="secondary"]:hover { background: #eef2ff; border-color: #818cf8; color: #3730a3; transform: translateY(-1px); }
div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #6366f1, #ec4899); color: #ffffff; border: 0; border-radius: 12px;
    font-weight: 700; padding: 0.6rem 1.2rem; box-shadow: 0 6px 18px rgba(236,72,153,0.28); transition: all .15s ease;
}
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {
    color: #ffffff; transform: translateY(-1px); box-shadow: 0 10px 24px rgba(236,72,153,0.38); border: 0;
}
div.stButton > button p, div.stFormSubmitButton > button p { color: inherit !important; }

/* ---------- Inputs ---------- */
[data-baseweb="select"] > div { border-radius: 12px !important; border-color: #c7d2fe !important; background: #ffffff !important; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input { border-radius: 10px; background: #ffffff; }
label, [data-testid="stWidgetLabel"] p { color: #334155 !important; font-weight: 600; }

/* ---------- Containers, chat, tabs ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; }
[data-testid="stExpander"] { border-radius: 14px; border: 1px solid #e9d5ff; background: #ffffff; }
[data-testid="stChatMessage"] { background: #ffffff; border: 1px solid #eef2f7; border-radius: 16px; padding: 12px 16px; box-shadow: 0 2px 10px rgba(15,23,42,0.04); }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: #111827 !important; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: #f1f5f9; border-radius: 10px 10px 0 0; padding: 6px 14px; font-weight: 600; }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg, #ede9fe, #fce7f3); color: #6d28d9 !important; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }

/* ---------- Genie panel ---------- */
.genie-head {
    display: flex; align-items: center; justify-content: space-between;
    background: linear-gradient(90deg, #f5f3ff, #fdf2f8); border: 1px solid #e9d5ff;
    border-radius: 16px; padding: 12px 18px; margin: 30px 0 10px 0;
}
.genie-head .t { font-weight: 800; color: #6d28d9; font-size: 1.05rem; }
.genie-head .p { font-size: 0.72rem; font-weight: 700; color: #ffffff; background: linear-gradient(90deg, #7c3aed, #db2777); padding: 4px 11px; border-radius: 999px; letter-spacing: .03em; }
.welcome {
    background: #ffffff; border: 1px solid #eef2f7; border-radius: 20px; padding: 26px 28px;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06); margin-bottom: 16px;
}
.welcome h3 { margin: 0 0 6px 0; padding: 0; }
.welcome p { color: #64748b; margin: 0; }
.group-title { font-weight: 800; margin: 8px 0 8px 2px; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# Session state
# =====================================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "genie" not in st.session_state:
    st.session_state.genie = {}

# =====================================================================
# Bundled data
# =====================================================================
_DATA_DIR = Path(__file__).parent
with open(_DATA_DIR / "vessel_data.json") as _f:
    _vdata = json.load(_f)
VESSEL_RECORDS = _vdata["records"]
VESSEL_STATS = _vdata["stats"]
VESSEL_LOOKUP = {r["l"]: r for r in VESSEL_RECORDS}

with open(_DATA_DIR / "employee_data.json") as _ef:
    _edata = json.load(_ef)
_EMP_SUMMARIES = _edata["employees"]
_EMP_RECORDS = _edata["records"]
_EMP_RECORD_MAP = {}
for _rec in _EMP_RECORDS:
    _EMP_RECORD_MAP.setdefault(_rec["g"], []).append(_rec)


@st.cache_data
def vessel_stats_frame():
    rows = []
    for name, s in VESSEL_STATS.items():
        rows.append({
            "vessel": name,
            "schedules": float(s[0]),
            "late": float(s[1]),
            "delay_rate": float(s[2]),
            "avg_delay": float(s[3]),
        })
    return pd.DataFrame(rows)


@st.cache_data
def employee_frame():
    df = pd.DataFrame(_EMP_SUMMARIES)
    df["p"] = pd.to_numeric(df["p"], errors="coerce").fillna(0)
    df["t"] = pd.to_numeric(df["t"], errors="coerce").fillna(0)
    df["o"] = pd.to_numeric(df["o"], errors="coerce").fillna(0)
    return df


def get_employee_list():
    employees = []
    for e in _EMP_SUMMARIES:
        short_id = e["g"][:8]
        employees.append({
            "user_guid": e["g"],
            "total_shifts": e["t"],
            "overtime_shifts": e["o"],
            "overtime_pct": e["p"],
            "first_date": e["fd"],
            "last_date": e["ld"],
            "label": f"{short_id}... | {e['t']} shifts | {e['p']}% OT",
        })
    return employees


def get_employee_history(user_guid, before_date_str):
    recs = _EMP_RECORD_MAP.get(user_guid, [])
    filtered = [r for r in recs if r["d"] < before_date_str]
    if not filtered:
        return None
    work_days = len(set(r["d"] for r in filtered))
    if work_days == 0:
        return None
    overtime_days = sum(1 for r in filtered if r["ol"] == 1)
    return {
        "work_days": work_days,
        "overtime_days": overtime_days,
        "overtime_rate": round(overtime_days / work_days, 4),
        "total_ot_records": sum(r["or"] for r in filtered),
        "total_records": sum(r["ar"] for r in filtered),
    }


# =====================================================================
# UI helpers
# =====================================================================
def esc(value):
    return html.escape(str(value))


def hero(title, subtitle, cls, badge):
    st.markdown(
        f'<div class="hero {cls}"><span class="badge">{esc(badge)}</span>'
        f'<h1>{title}</h1><p>{esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section"><span class="dot"></span>{title}</div>', unsafe_allow_html=True)


def kpi_html(label, value, icon, color, sub=""):
    return (
        f'<div class="kpi" style="--c:{color};--bg:{color}1f">'
        f'<div class="icon">{icon}</div>'
        f'<div class="label">{esc(label)}</div>'
        f'<div class="value" title="{esc(value)}">{esc(value)}</div>'
        f'<div class="sub">{esc(sub)}</div></div>'
    )


def kpi_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value, icon, color = item[:4]
        sub = item[4] if len(item) > 4 else ""
        col.markdown(kpi_html(label, value, icon, color, sub), unsafe_allow_html=True)


def tool_card(icon, title, text, c1, c2):
    st.markdown(
        f'<div class="tool" style="--c1:{c1};--c2:{c2}"><div class="ticon">{icon}</div>'
        f'<h4>{esc(title)}</h4><p>{esc(text)}</p></div>',
        unsafe_allow_html=True,
    )


def result_card(title, prediction, description, explanation, bad):
    cls = "bad" if bad else "good"
    icon = "⚠️" if bad else "✅"
    st.markdown(
        f'<div class="result {cls}"><span class="cls">Predicted class {esc(prediction)}</span>'
        f'<h3>{icon} {esc(title)}</h3><p><strong>{esc(description)}</strong></p>'
        f'<p>{esc(explanation)}</p></div>',
        unsafe_allow_html=True,
    )


def chips(items):
    st.markdown(
        "".join(f'<span class="chip {color}">{esc(text)}</span>' for text, color in items),
        unsafe_allow_html=True,
    )


def style_fig(fig, height=330, axes=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#334155"),
        legend=dict(orientation="h", y=-0.18),
        hoverlabel=dict(bgcolor="#1e1b4b", font_color="#ffffff"),
    )
    if axes:
        fig.update_xaxes(showgrid=False, zeroline=False)
        fig.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    return fig


def gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(float(value), 1),
        number={"suffix": "%", "font": {"size": 38, "color": color}},
        title={"text": title, "font": {"size": 14, "color": "#475569"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#cbd5e1"},
            "bar": {"color": color, "thickness": 0.32},
            "bgcolor": "#ffffff",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "#d1fae5"},
                {"range": [25, 50], "color": "#fef3c7"},
                {"range": [50, 75], "color": "#ffedd5"},
                {"range": [75, 100], "color": "#fee2e2"},
            ],
        },
    ))
    return style_fig(fig, height=250, axes=False)


# =====================================================================
# Model serving
# =====================================================================
def predict(endpoint, features):
    client = WorkspaceClient()
    columns = list(features.keys())
    row = [features[c] for c in columns]
    response = client.serving_endpoints.query(
        name=endpoint,
        dataframe_split=DataframeSplitInput(columns=columns, data=[row]),
    )
    predictions = getattr(response, "predictions", None)
    if predictions is None or len(predictions) == 0:
        raise RuntimeError("The serving endpoint returned no prediction.")
    return int(predictions[0])


def save_result(module, prediction, description):
    st.session_state.history.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "module": module,
        "prediction": int(prediction),
        "result": description,
    })


# =====================================================================
# Databricks Genie integration
# =====================================================================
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
    """Send a question to the Genie space, keeping one conversation per page."""
    state = genie_state(ctx)
    client = WorkspaceClient()
    result = {"text": "", "sql": None, "data": None, "suggestions": []}

    try:
        if state["conv"] is None:
            msg = client.genie.start_conversation_and_wait(space_id=GENIE_SPACE_ID, content=question)
            state["conv"] = msg.conversation_id
        else:
            msg = client.genie.create_message_and_wait(
                space_id=GENIE_SPACE_ID,
                conversation_id=state["conv"],
                content=question,
            )
    except Exception as err:
        state["conv"] = None
        result["text"] = (
            "⚠️ Genie could not answer this question.\n\n"
            f"**Details:** {err}\n\n"
            "Try rephrasing the question or starting a new conversation. If this keeps happening, "
            "check that the app's service principal can read the tables used by the Genie space."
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
        result["text"] = f"Sorry, I couldn't process that question: {msg.error}" if msg.error else "Here are the results:"
    return result


def auto_chart(df):
    """Build a colourful chart from a Genie result when the shape allows it."""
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
    time_like = any(k in str(x).lower() for k in ("date", "month", "year", "week", "day", "time", "period"))
    if time_like:
        fig = px.area(data.sort_values(x), x=x, y=y, markers=True)
        fig.update_traces(line_color="#8b5cf6", fillcolor="rgba(139,92,246,0.18)", marker=dict(color="#ec4899", size=8))
    else:
        fig = px.bar(data, x=x, y=y, color=y, color_continuous_scale=GRADIENT_SCALE)
        fig.update_layout(coloraxis_showscale=False)
        fig.update_traces(marker_line_width=0)
    return style_fig(fig, height=340)


def render_answer(message, key):
    st.markdown(message["content"])
    df = message.get("data")
    if df is not None and not df.empty:
        fig = auto_chart(df)
        if fig is not None:
            tab_chart, tab_table = st.tabs(["📊 Chart", "📋 Table"])
            with tab_chart:
                st.plotly_chart(fig, use_container_width=True, key=f"chart_{key}")
            with tab_table:
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{len(df):,} rows returned")
    if message.get("sql"):
        with st.expander("🧾 Generated SQL"):
            st.code(message["sql"], language="sql")


def run_pending(ctx):
    """Process a queued Genie question for a page, then refresh."""
    state = genie_state(ctx)
    question = state["pending"]
    if not question:
        return
    state["pending"] = None
    state["messages"].append({"role": "user", "content": question})
    with st.spinner("✨ Genie is analysing your data..."):
        r = ask_genie(question, ctx)
    state["messages"].append({
        "role": "assistant",
        "content": r["text"].strip() or "Here are the results:",
        "sql": r["sql"],
        "data": r["data"],
        "suggestions": r["suggestions"],
    })
    st.rerun()


def genie_panel(ctx, title, suggestions, placeholder="Ask Genie anything about your logistics data..."):
    """Embedded Genie assistant shown at the bottom of every page."""
    state = genie_state(ctx)
    st.markdown(
        f'<div class="genie-head"><span class="t">✨ {esc(title)}</span>'
        f'<span class="p">DATABRICKS GENIE</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        if not state["messages"]:
            st.caption("Pick a question or type your own. Answers come live from your Databricks tables.")
        for i, m in enumerate(state["messages"]):
            with st.chat_message(m["role"], avatar="👤" if m["role"] == "user" else "✨"):
                if m["role"] == "user":
                    st.markdown(m["content"])
                else:
                    render_answer(m, f"{ctx}_{i}")

        ideas = list(suggestions)
        if state["messages"] and state["messages"][-1].get("suggestions"):
            ideas = state["messages"][-1]["suggestions"]
        ideas = ideas[:3]
        if ideas:
            cols = st.columns(len(ideas))
            for j, (col, q) in enumerate(zip(cols, ideas)):
                with col:
                    if st.button(f"💡 {q}", key=f"gs_{ctx}_{len(state['messages'])}_{j}", use_container_width=True):
                        state["pending"] = q
                        st.rerun()

        with st.form(key=f"gf_{ctx}", clear_on_submit=True, border=False):
            c1, c2 = st.columns([6, 1])
            with c1:
                q = st.text_input("Ask Genie", placeholder=placeholder, label_visibility="collapsed")
            with c2:
                sent = st.form_submit_button("Ask ✨", use_container_width=True)
        if sent and q and q.strip():
            state["pending"] = q.strip()

        if state["messages"]:
            if st.button("↺ Clear conversation", key=f"gc_{ctx}"):
                state.update(conv=None, messages=[], pending=None)
                st.rerun()

        run_pending(ctx)


# =====================================================================
# Sidebar
# =====================================================================
PAGES = ["Dashboard", "Employee Overtime", "Vessel Delay", "Prediction Trends", "Genie Assistant"]
PAGE_ICONS = {
    "Dashboard": "🏠",
    "Employee Overtime": "👥",
    "Vessel Delay": "🚢",
    "Prediction Trends": "📈",
    "Genie Assistant": "✨",
}

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo">🚢</div><div>'
        '<div class="name">Logistic Analytics</div>'
        '<div class="tag">Operations intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.divider()

    if st.session_state.get("navigation_target"):
        st.session_state["nav_page"] = st.session_state.pop("navigation_target")

    st.markdown('<div class="side-title">NAVIGATION</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        PAGES,
        key="nav_page",
        format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown('<div class="side-title">QUICK ASK GENIE</div>', unsafe_allow_html=True)
    with st.form("sidebar_genie", clear_on_submit=True, border=False):
        quick_q = st.text_input("Quick question", placeholder="e.g. Late vessels this month", label_visibility="collapsed")
        quick_send = st.form_submit_button("Ask Genie ✨", use_container_width=True)
    if quick_send and quick_q and quick_q.strip():
        genie_state("main")["pending"] = quick_q.strip()
        st.session_state["navigation_target"] = "Genie Assistant"
        st.rerun()

    st.divider()
    genie_count = sum(
        sum(1 for m in s["messages"] if m["role"] == "user") for s in st.session_state.genie.values()
    )
    st.markdown('<div class="side-title">THIS SESSION</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-pill"><span>🔮 Predictions</span><b>{len(st.session_state.history)}</b></div>'
        f'<div class="side-pill"><span>💬 Genie questions</span><b>{genie_count}</b></div>'
        f'<div class="side-pill"><span><span class="live-dot"></span>Genie space</span><b>Live</b></div>',
        unsafe_allow_html=True,
    )
    st.caption("Powered by Databricks Model Serving and Genie")


# =====================================================================
# Prediction trends (shared)
# =====================================================================
def show_trends():
    history = st.session_state.history
    df = pd.DataFrame(history)
    total = len(df)
    ot = int((df["module"] == "Employee Overtime").sum()) if total else 0
    vd = int((df["module"] == "Vessel Delay").sum()) if total else 0
    positives = int(df["prediction"].sum()) if total else 0

    kpi_row([
        ("Total predictions", total, "🔮", "#6366f1", "this session"),
        ("Overtime predictions", ot, "👥", "#f97316", "employee model"),
        ("Vessel predictions", vd, "🚢", "#0891b2", "vessel model"),
        ("Positive class", positives, "🚨", "#ec4899", "overtime / late"),
    ])

    if not total:
        st.info("No predictions yet in this session. Open the Employee Overtime or Vessel Delay page to get started.")
        return

    df["#"] = df.groupby("module").cumcount() + 1
    left, right = st.columns([2, 1])
    with left:
        fig = px.line(
            df, x="#", y="prediction", color="module", markers=True, line_shape="hv",
            color_discrete_map={"Employee Overtime": "#f97316", "Vessel Delay": "#2563eb"},
            title="Prediction class history",
        )
        fig.update_traces(marker=dict(size=10))
        fig.update_yaxes(tickvals=[0, 1], range=[-0.2, 1.2], title="Predicted class")
        fig.update_xaxes(title="Prediction #")
        st.plotly_chart(style_fig(fig), use_container_width=True, key="trend_line")
    with right:
        outcome = df.assign(outcome=df["prediction"].map({1: "Positive (1)", 0: "Negative (0)"}))
        counts = outcome.groupby("outcome").size().reset_index(name="count")
        fig = px.pie(
            counts, names="outcome", values="count", hole=0.62, title="Outcome mix",
            color="outcome", color_discrete_map={"Positive (1)": "#ec4899", "Negative (0)": "#10b981"},
        )
        st.plotly_chart(style_fig(fig, axes=False), use_container_width=True, key="trend_pie")

    section("Recent predictions")
    st.dataframe(df.drop(columns=["#"]).iloc[::-1], use_container_width=True, hide_index=True)


# =====================================================================
# Pages
# =====================================================================
if page == "Dashboard":
    hero(
        "Logistic Analytics",
        "Monitor workforce overtime, predict vessel delays and ask your data anything with Genie.",
        "g-indigo",
        "OPERATIONS COMMAND CENTER",
    )

    vs = vessel_stats_frame()
    emp = employee_frame()
    total_sched = vs["schedules"].sum()
    late_rate = (vs["late"].sum() / total_sched * 100) if total_sched else 0
    avg_ot = emp["p"].mean() if not emp.empty else 0

    kpi_row([
        ("Vessels tracked", f"{len(vs):,}", "🚢", "#0891b2", f"{int(total_sched):,} schedules"),
        ("Late arrival rate", f"{late_rate:.1f}%", "⏱️", "#ec4899", "across all schedules"),
        ("Employees", f"{len(emp):,}", "👥", "#f97316", f"{int(emp['t'].sum()):,} shifts"),
        ("Avg overtime rate", f"{avg_ot:.1f}%", "🔥", "#8b5cf6", "per employee"),
    ])

    left, right = st.columns([3, 2])
    with left:
        section("Vessels with the highest delay rate")
        top = vs[vs["schedules"] >= 3]
        if top.empty:
            top = vs
        top = top.sort_values("delay_rate", ascending=False).head(10).sort_values("delay_rate")
        fig = px.bar(
            top, x="delay_rate", y="vessel", orientation="h", color="delay_rate",
            color_continuous_scale=GRADIENT_SCALE, text="delay_rate",
            hover_data={"schedules": True, "late": True, "avg_delay": ":.1f"},
        )
        fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside", marker_line_width=0)
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Late arrivals (%)", yaxis_title=None)
        st.plotly_chart(style_fig(fig, height=380), use_container_width=True, key="dash_vessels")
    with right:
        section("Employee overtime profile")
        bands = pd.DataFrame({
            "band": ["Low (<25%)", "Moderate (25-50%)", "High (>50%)"],
            "count": [
                int((emp["p"] < 25).sum()),
                int(((emp["p"] >= 25) & (emp["p"] <= 50)).sum()),
                int((emp["p"] > 50).sum()),
            ],
        })
        fig = px.pie(
            bands, names="band", values="count", hole=0.62, color="band",
            color_discrete_map={"Low (<25%)": "#10b981", "Moderate (25-50%)": "#f59e0b", "High (>50%)": "#ef4444"},
        )
        fig.update_traces(textinfo="percent", textfont_size=13)
        fig.add_annotation(text=f"<b>{len(emp)}</b><br>employees", showarrow=False, font=dict(size=16, color="#1e1b4b"))
        st.plotly_chart(style_fig(fig, height=380, axes=False), use_container_width=True, key="dash_emp")

    section("Tools")
    t1, t2, t3 = st.columns(3)
    with t1:
        tool_card("👥", "Employee Overtime", "Predict overtime for a worker using their real shift history.", "#f59e0b", "#e11d48")
        if st.button("Open Overtime Prediction", use_container_width=True, type="primary", key="go_ot"):
            st.session_state["navigation_target"] = "Employee Overtime"
            st.rerun()
    with t2:
        tool_card("🚢", "Vessel Delay", "Estimate whether a vessel schedule is likely to arrive late.", "#06b6d4", "#4f46e5")
        if st.button("Open Vessel Prediction", use_container_width=True, type="primary", key="go_vd"):
            st.session_state["navigation_target"] = "Vessel Delay"
            st.rerun()
    with t3:
        tool_card("✨", "Genie Assistant", "Ask questions in plain English and get answers, charts and SQL.", "#7c3aed", "#f43f5e")
        if st.button("Open Genie Assistant", use_container_width=True, type="primary", key="go_genie"):
            st.session_state["navigation_target"] = "Genie Assistant"
            st.rerun()

    if st.session_state.history:
        latest = st.session_state.history[-1]
        section("Latest prediction")
        chips([
            (latest["module"], "violet"),
            (latest["result"], "red" if latest["prediction"] == 1 else "green"),
            (latest["time"], "blue"),
        ])

    genie_panel(
        "dashboard",
        "Ask Genie about your operations",
        [
            "Which vessels arrived late this year?",
            "Show late arrivals by month this year",
            "Show top 10 customers by cargo tonnage",
        ],
    )

elif page == "Employee Overtime":
    hero(
        "👥 Employee Overtime Prediction",
        "Select an employee and work date to predict overtime from their actual history.",
        "g-amber",
        "WORKFORCE INTELLIGENCE",
    )

    employees = get_employee_list()
    emp_map = {e["label"]: e for e in employees}
    selected_label = st.selectbox(
        "Select employee",
        list(emp_map.keys()),
        index=None,
        placeholder="🔍 Search by employee ID...",
    )

    genie_ideas = [
        "How many overtime shifts happened each month?",
        "Top 10 employees by overtime shifts",
        "Overtime rate by day of week",
    ]

    if selected_label:
        emp = emp_map[selected_label]
        genie_ideas = [
            f"How many overtime shifts did employee {emp['user_guid']} work each month?",
            "Overtime rate by day of week",
            "Top 10 employees by overtime shifts",
        ]

        section("Employee profile")
        kpi_row([
            ("Employee ID", f"{emp['user_guid'][:8]}…", "🪪", "#6366f1", emp["user_guid"]),
            ("Total shifts", emp["total_shifts"], "📅", "#0891b2", f"{emp['first_date']} → {emp['last_date']}"),
            ("Overtime shifts", emp["overtime_shifts"], "🔥", "#f97316", "historical"),
            ("Overtime rate", f"{emp['overtime_pct']}%", "📊", "#ec4899", "of all shifts"),
        ])

        section("Prediction parameters")
        c1, c2 = st.columns(2)
        with c1:
            pred_date = st.date_input("Work date", value=date.today())
        with c2:
            shift = st.number_input("Shift number", min_value=1, max_value=48, value=1, help="Data range: 1-48")

        is_weekend = pred_date.weekday() >= 5
        if is_weekend:
            st.warning("🗓️ **Weekend shift** — weekend shifts historically have ~50% overtime rate vs ~15% on weekdays.")

        history = get_employee_history(emp["user_guid"], str(pred_date))

        if history:
            section("Features computed from real history")
            kpi_row([
                ("Previous work days", history["work_days"], "🗂️", "#10b981"),
                ("Previous overtime days", history["overtime_days"], "⏰", "#f59e0b"),
                ("Previous OT rate", f"{history['overtime_rate']:.1%}", "📈", "#e11d48"),
            ])

            if history["overtime_rate"] > 0.5:
                st.error(f"🔴 **High overtime employee** — overtime on {history['overtime_rate']:.0%} of past shifts.")
            elif history["overtime_rate"] > 0.25:
                st.warning(f"🟠 **Moderate overtime employee** — {history['overtime_rate']:.0%} historical overtime rate.")

            if st.button("🔮 Predict Overtime", use_container_width=True, type="primary"):
                features = {
                    "previous_overtime_days": history["overtime_days"],
                    "previous_work_days": history["work_days"],
                    "previous_overtime_rate": history["overtime_rate"],
                    "shift_number": int(shift),
                    "work_month": pred_date.month,
                    "work_day_of_week": pred_date.weekday(),
                    "work_day_of_month": pred_date.day,
                }
                with st.spinner("Requesting prediction from the model..."):
                    try:
                        result = predict(OVERTIME_ENDPOINT, features)
                        description = (
                            "This employee is likely to work overtime." if result == 1
                            else "This employee is not expected to work overtime."
                        )
                        save_result("Employee Overtime", result, f"{emp['user_guid'][:8]}: {description}")

                        left, right = st.columns([3, 2])
                        with left:
                            result_card(
                                f"Overtime prediction for {emp['user_guid'][:8]}…",
                                result,
                                description,
                                f"Based on {history['work_days']} previous work days and "
                                f"{history['overtime_days']} overtime days ({history['overtime_rate']:.1%} rate).",
                                bad=(result == 1),
                            )
                            st.markdown("**Business rules**")
                            rules = [(
                                "Weekend shift: ~50% historical OT" if is_weekend else "Weekday shift: ~15% historical OT",
                                "amber" if is_weekend else "blue",
                            )]
                            rate = history["overtime_rate"]
                            if rate > 0.5:
                                rules.append((f"High-OT employee: {rate:.0%}", "red"))
                            elif rate > 0.25:
                                rules.append((f"Moderate-OT employee: {rate:.0%}", "amber"))
                            else:
                                rules.append((f"Low-OT employee: {rate:.0%}", "green"))
                            if shift >= 8:
                                rules.append((f"Shift {shift}: 8+ shifts show 27-100% OT", "red"))
                            chips(rules)
                        with right:
                            st.plotly_chart(
                                gauge(history["overtime_rate"] * 100, "Historical overtime rate",
                                      "#ef4444" if result == 1 else "#10b981"),
                                use_container_width=True,
                                key="ot_gauge",
                            )
                    except Exception as error:
                        st.error("Overtime prediction failed.")
                        st.exception(error)
        else:
            st.info("No history found for this employee before the selected date. Try a later date.")
    else:
        section("Overtime rate distribution")
        emp_df = employee_frame()
        fig = px.histogram(emp_df, x="p", nbins=20, color_discrete_sequence=["#f97316"])
        fig.update_traces(marker_line_color="#ffffff", marker_line_width=1.5, opacity=0.9)
        fig.update_layout(xaxis_title="Overtime rate (%)", yaxis_title="Employees", bargap=0.05)
        st.plotly_chart(style_fig(fig), use_container_width=True, key="ot_hist")
        st.info("👆 Select an employee above to view their profile and predict overtime.")

    genie_panel("overtime", "Ask Genie about workforce overtime", genie_ideas)

elif page == "Vessel Delay":
    hero(
        "🚢 Vessel Delay Prediction",
        "Select a vessel schedule to view its details and predict delay risk.",
        "g-ocean",
        "FLEET INTELLIGENCE",
    )

    selected = st.selectbox(
        "Select a vessel schedule",
        [r["l"] for r in VESSEL_RECORDS],
        index=None,
        placeholder="🔍 Search by vessel name, customer, or date...",
    )

    genie_ideas = [
        "Which vessels arrived late this year?",
        "Average delay days by vessel",
        "Show vessel count by terminal",
    ]

    if selected:
        rec = VESSEL_LOOKUP[selected]
        stats = VESSEL_STATS.get(rec["n"], [0, 0, 0, 0])
        total_sch, late_count, delay_rate, avg_delay = stats[0], stats[1], stats[2], stats[3]
        genie_ideas = [
            f"Show all arrivals for vessel {rec['n']} with delay days",
            f"What is the average delay for {rec['n']} by year?",
            "Which vessels arrived late this year?",
        ]

        section("Vessel details")
        kpi_row([
            ("Vessel", rec["n"], "🚢", "#0891b2"),
            ("Customer", rec["c"], "🏢", "#6366f1"),
            ("Arrival date", rec["d"], "📅", "#8b5cf6"),
            ("Cargo tonnage", f"{rec['t']:,.0f} MT", "📦", "#f59e0b"),
        ])

        left, right = st.columns([3, 2])
        with left:
            section("Historical performance")
            k1, k2 = st.columns(2)
            k1.markdown(kpi_html("Total schedules", total_sch, "🗓️", "#10b981"), unsafe_allow_html=True)
            k2.markdown(kpi_html("Late arrivals", late_count, "⏱️", "#ef4444"), unsafe_allow_html=True)
            k3, k4 = st.columns(2)
            k3.markdown(kpi_html("Delay rate", f"{delay_rate}%", "📉", "#ec4899"), unsafe_allow_html=True)
            k4.markdown(kpi_html("Avg delay days", f"{avg_delay:.1f}", "⌛", "#f97316"), unsafe_allow_html=True)
        with right:
            rate_color = "#ef4444" if delay_rate >= 50 else "#f59e0b" if delay_rate >= 25 else "#10b981"
            st.plotly_chart(gauge(delay_rate, "Historical delay rate", rate_color), use_container_width=True, key="vd_hist_gauge")

        if st.button("🔮 Predict Delay Risk", use_container_width=True, type="primary"):
            with st.spinner("Analysing delay risk..."):
                try:
                    result = predict(VESSEL_ENDPOINT, rec["f"])
                    description = (
                        "High delay risk — vessel predicted to arrive late." if result == 1
                        else "Low delay risk — no calendar-day delay predicted."
                    )
                    save_result("Vessel Delay", result, f"{rec['n']}: {description}")
                    result_card(
                        f"Delay prediction for {rec['n']}",
                        result,
                        description,
                        f"Historical delay rate: {delay_rate}% across {total_sch} schedules. "
                        "The model predicts calendar-day lateness, not hours delayed.",
                        bad=(result == 1),
                    )
                except Exception as error:
                    st.error("Vessel prediction failed.")
                    st.exception(error)
    else:
        section("Fleet overview")
        vs = vessel_stats_frame()
        fig = px.scatter(
            vs, x="schedules", y="delay_rate", size=vs["avg_delay"].clip(lower=0) + 1,
            color="delay_rate", hover_name="vessel", color_continuous_scale=GRADIENT_SCALE,
            hover_data={"schedules": True, "late": True, "avg_delay": ":.1f", "delay_rate": ":.1f"},
        )
        fig.update_traces(marker=dict(line=dict(width=1, color="#ffffff"), opacity=0.85))
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Schedules", yaxis_title="Delay rate (%)")
        st.plotly_chart(style_fig(fig, height=380), use_container_width=True, key="vd_scatter")
        st.caption("Bubble size = average delay days. Hover a bubble to see the vessel.")
        st.info("👆 Select a vessel schedule above to view details and predict delay risk.")

    genie_panel("vessel", "Ask Genie about vessels", genie_ideas)

elif page == "Prediction Trends":
    hero(
        "📈 Prediction Trends",
        "Review the predictions submitted during this app session.",
        "g-emerald",
        "SESSION INSIGHTS",
    )
    show_trends()
    genie_panel(
        "trends",
        "Compare with historical data using Genie",
        [
            "Compare late arrivals by year",
            "Overtime shifts by month for the last 12 months",
            "Average delay days by arrival month",
        ],
    )

elif page == "Genie Assistant":
    hero(
        "✨ Genie Assistant",
        "Ask natural-language questions about vessels, overtime and cargo. Get answers, charts and SQL.",
        "g-genie",
        "POWERED BY DATABRICKS GENIE",
    )

    state = genie_state("main")

    if state["messages"]:
        _, right = st.columns([5, 1])
        with right:
            if st.button("✨ New chat", use_container_width=True, type="primary"):
                state.update(conv=None, messages=[], pending=None)
                st.rerun()

    for i, m in enumerate(state["messages"]):
        with st.chat_message(m["role"], avatar="👤" if m["role"] == "user" else "✨"):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_answer(m, f"main_{i}")

    QUICK = {
        "🚢 Vessels": ("#0891b2", [
            "Which vessels arrived late this year?",
            "Average delay days by vessel",
            "Late arrivals by month this year",
        ]),
        "👥 Workforce": ("#f97316", [
            "How many overtime shifts happened each month?",
            "Top 10 employees by overtime shifts",
            "Overtime rate by day of week",
        ]),
        "📦 Cargo & customers": ("#8b5cf6", [
            "Show top 10 customers by cargo tonnage",
            "Average cargo tonnage by arrival month",
            "Show vessel count by terminal",
        ]),
    }

    if not state["messages"] and not state["pending"]:
        st.markdown(
            '<div class="welcome"><h3>👋 Hi! What would you like to know?</h3>'
            '<p>Genie turns your question into SQL, runs it on your Databricks tables and visualises the answer.</p></div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        for col, (group, (color, questions)) in zip(cols, QUICK.items()):
            with col:
                st.markdown(f'<div class="group-title" style="color:{color}">{group}</div>', unsafe_allow_html=True)
                for k, q in enumerate(questions):
                    if st.button(q, key=f"quick_{group}_{k}", use_container_width=True):
                        state["pending"] = q
                        st.rerun()
    elif state["messages"] and state["messages"][-1].get("suggestions"):
        st.markdown("**💡 Follow-up ideas**")
        ideas = state["messages"][-1]["suggestions"][:3]
        cols = st.columns(len(ideas))
        for k, (col, q) in enumerate(zip(cols, ideas)):
            with col:
                if st.button(q, key=f"follow_{len(state['messages'])}_{k}", use_container_width=True):
                    state["pending"] = q
                    st.rerun()

    prompt = st.chat_input("Ask Genie about vessels, overtime, cargo...")
    if prompt:
        state["pending"] = prompt

    if state["pending"]:
        question = state["pending"]
        state["pending"] = None
        state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="✨"):
            with st.spinner("✨ Genie is analysing your data..."):
                r = ask_genie(question, "main")
        state["messages"].append({
            "role": "assistant",
            "content": r["text"].strip() or "Here are the results:",
            "sql": r["sql"],
            "data": r["data"],
            "suggestions": r["suggestions"],
        })
        st.rerun()
