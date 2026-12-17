"""Logistic Analytics - Databricks App.

Workforce overtime and vessel delay predictions (Model Serving) with an
embedded Databricks Genie assistant on every page.
"""
from datetime import date, datetime
import html
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import DataframeSplitInput
from data_access import dashboard_vessel_frame, dashboard_employee_frame, employee_history, vessel_schedule_frame, overtime_prediction_frame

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
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "01f1ef13334e1edf96631f2a396972fb")

# Shared Plotly configuration used by all charts.
CHART_CONFIG = {"displaylogo": False}
OVERTIME_LOW_MAX = 25.0
OVERTIME_HIGH_MIN = 33.0
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")

# Design tokens: warm ivory + plum + amber
SKY_900 = "#3B1D5A"
SKY_700 = "#3D8798"
SKY_600 = "#69B6C5"
SKY_400 = "#91CDD6"
SKY_200 = "#C6E7EA"
SKY_50 = "#EAF6F7"
GRAY_900 = "#282333"
GRAY_700 = "#514A5F"
GRAY_500 = "#777184"
GRAY_400 = "#A49EAF"
GRAY_300 = "#D6D1DE"
GRAY_200 = "#E8E3ED"
GRAY_100 = "#F3F0F6"
SEQ_SCALE = ["#C5DCEB", "#79AFC4", "#438CA8", "#245B78"]

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
st.markdown("""
<style>
:root { color-scheme:dark; }
html,body,.stApp,button,input,textarea,select { font-family:Inter,system-ui,sans-serif; }
.stApp { background:radial-gradient(ellipse 46% 78% at 100% 42%, rgba(94,132,177,.20) 0%, rgba(56,86,124,.10) 38%, rgba(23,36,58,0) 76%), #17243A; color:#E9EFF7; }
[data-testid="stHeader"] { background:rgba(23,36,58,.82); backdrop-filter:blur(12px); }
[data-testid="stAppViewContainer"] { background:transparent; }
.block-container { max-width:1500px; padding:1.55rem 2.1rem 3rem; }
[data-testid="stHorizontalBlock"] { column-gap:1.35rem !important; row-gap:1.35rem !important; align-items:stretch; }
[data-testid="stVerticalBlock"] { gap:1.35rem !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px !important; border-color:#3A506D !important; overflow:hidden; }
/* Keep the four dashboard KPI cards on one desktop row. */
[data-testid="stHorizontalBlock"]:has(.kpi) { flex-wrap:nowrap !important; gap:.85rem !important; }
[data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="column"] { min-width:0 !important; flex:1 1 0% !important; width:0 !important; }
@media(max-width:700px) { [data-testid="stHorizontalBlock"]:has(.kpi) { flex-wrap:wrap !important; } [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="column"] { flex:1 1 45% !important; } }
h1,h2,h3,h4 { color:#F4F7FB; letter-spacing:-.02em; } p,li { color:#BCC9D8; }
[data-testid="stSidebar"] { background:#111C2D; border-right:1px solid #2D405B; }
[data-testid="stSidebar"] .block-container { padding:1rem .9rem 2rem; }
.brand { display:flex; flex-direction:column; align-items:flex-start; gap:10px; padding:12px 7px 18px; border-bottom:1px solid #34465F; margin-bottom:15px; }
.brand-logo { display:block; width:100%; max-width:218px; height:auto; object-fit:contain; background:#F2F3F4; padding:7px 9px; border-radius:8px; }
.brand-app { color:#F5F7FA; font-size:1rem; font-weight:750; line-height:1.25; }
.brand-app span { display:block; color:#E35A61; font-size:.67rem; font-weight:700; text-transform:uppercase; letter-spacing:.12em; margin-top:4px; }
.nav-label { font-size:.67rem; font-weight:750; color:#8294AC; letter-spacing:.12em; text-transform:uppercase; margin:20px 0 8px 8px; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:5px; }
[data-testid="stSidebar"] [role="radiogroup"] label { width:100%; padding:9px 11px; border-radius:8px; border:1px solid transparent; margin:0; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { color:#C1CDDC; font-size:.87rem; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#22334B; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#293B55; border-color:#536D8D; box-shadow:inset 3px 0 #D94B50; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#FFFFFF; font-weight:700; }
.side-stat { display:flex; justify-content:space-between; color:#9EADC0; padding:8px 3px; border-bottom:1px solid #2D405B; }
.side-stat b { color:#EDF2F8; } .status-dot { background:#D94B50; }
.sidebar-ask-spacer { height:1.2rem; }
/* Persistent red Ask AI launcher at the lower-right. */
div[class*="st-key-floating_ask_ai"] {
  position:fixed !important; right:26px !important; bottom:22px !important;
  z-index:10002 !important; width:142px !important;
}
div[class*="st-key-floating_ask_ai"] button {
  width:142px !important; min-height:48px; border-radius:26px !important;
  background:#C9424B !important; color:#FFFFFF !important;
  border:1px solid #D94B50 !important; font-weight:750 !important;
  box-shadow:0 8px 24px rgba(0,0,0,.34) !important;
}
div[class*="st-key-floating_ask_ai"] button:hover { background:#AD343D !important; color:#FFFFFF !important; }
/* Right-side assistant drawer; page remains visible beside it. */
div[class*="st-key-ask_ai_drawer"] {
  position:fixed !important; top:76px !important; right:18px !important;
  bottom:84px !important; width:min(480px, calc(100vw - 36px)) !important;
  z-index:10001 !important; overflow-y:auto !important;
  padding:18px !important; border-radius:18px !important;
  background:#1B2A40 !important; border:1px solid #C9424B !important;
  box-shadow:0 16px 48px rgba(0,0,0,.48) !important;
}
.ask-ai-drawer-heading {
  display:flex; align-items:center; justify-content:space-between; gap:12px;
  color:#F4F7FB; font-size:1.05rem; font-weight:800;
  padding:4px 2px 14px; margin-bottom:14px; border-bottom:1px solid #40536D;
}
.ask-ai-drawer-tag {
  color:#FFDDE0; background:#71323B; border:1px solid #A64A54;
  border-radius:20px; padding:4px 9px; font-size:.68rem; font-weight:700;
}
div[class*="st-key-ask_ai_drawer"] [data-testid="stVerticalBlockBorderWrapper"] {
  background:#263A56 !important; border-color:#526780 !important;
}
div[class*="st-key-ask_ai_drawer"] input,
div[class*="st-key-ask_ai_drawer"] textarea {
  background:#17243A !important; color:#F4F7FB !important;
}
@media(max-width:700px) {
  div[class*="st-key-ask_ai_drawer"] { top:62px !important; right:8px !important; bottom:78px !important; width:calc(100vw - 16px) !important; }
}
.help-dot { display:inline-flex; align-items:center; justify-content:center; color:#8FC5D8; font-size:.78rem; cursor:help; margin-left:4px; }
.kpi { cursor:help; }
.kpi-label { display:flex; align-items:center; gap:5px; }

.page-header { display:block; width:100%; box-sizing:border-box; border:1px solid #3A506D; border-radius:24px !important; overflow:hidden; padding:22px 24px; margin:0 0 1.4rem !important; background:linear-gradient(112deg,rgba(30,48,73,.97) 0%,rgba(39,60,88,.92) 100%); box-shadow:0 10px 28px rgba(4,12,24,.16); }
.dashboard-kpi-gap { display:block; height:1.15rem; width:100%; }
.crumb { color:#A4B4C8; font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
.page-header h1 { color:#F4F7FB; font-size:1.72rem; font-weight:800; margin:0; }
.page-header p { color:#B8C8DA; margin-top:6px; }
.kpi { background:rgba(35,53,78,.94); border:1px solid #3A506D; border-radius:11px; padding:16px 17px; min-height:106px; box-shadow:0 7px 20px rgba(5,14,27,.13); }
.kpi-label { color:#AABBD0; } .kpi-value { color:#F5F8FC; font-size:1.65rem; font-weight:800; } .kpi-sub { color:#91A4BC; }
.kpi.accent { border-top:1px solid #3A506D; }
.section-title { color:#F0F4FA; font-weight:750; } .section-sub { color:#91A4BC; }
.insight-card { background:linear-gradient(120deg,rgba(37,58,84,.96),rgba(30,47,70,.96)); border:1px solid #3A506D; border-radius:12px; padding:15px 17px; min-height:92px; }
.insight-label { color:#9FB3C9; font-size:.7rem; font-weight:750; text-transform:uppercase; letter-spacing:.09em; }
.insight-value { color:#F4F7FB; font-size:1.08rem; font-weight:750; margin-top:7px; }
.insight-detail { color:#A9BBD0; font-size:.8rem; margin-top:3px; }
.overview-section { display:block; height:1.6rem; width:100%; clear:both; }

[data-testid="stVerticalBlockBorderWrapper"] { background:rgba(31,48,72,.94); border:1px solid #394F6C !important; border-radius:12px; box-shadow:0 7px 22px rgba(5,14,27,.12); margin-bottom:.2rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div { padding:1.15rem 1.2rem; }
/* Give each dashboard visual its own breathing room. */
[data-testid="stPlotlyChart"] { padding-top:.35rem; padding-bottom:.35rem; }
.insight-card { min-height:112px; }
.page-header { margin-bottom:1.4rem !important; }
.kpi { border-radius:14px; }
.kpi { min-height:116px; }
[data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width:0; }
[data-testid="stPlotlyChart"] { width:100%; }
@media(max-width:900px) {
  [data-testid="stHorizontalBlock"] { column-gap:.9rem !important; row-gap:1rem !important; }
  [data-testid="stVerticalBlock"] { gap:1rem !important; }
}
hr { border-color:#344A66; }
.badge.neutral { background:#2B405D; color:#D0DBE8; border-color:#435B79; }
.badge.info { background:#213F5A; color:#A9D7F2; border-color:#3C688A; }
.badge.warn { background:#4A3D2D; color:#F2D49D; border-color:#80643C; }
.badge.risk { background:#482D39; color:#FFC0C2; border-color:#81505A; }
.result { background:rgba(35,53,78,.96); border:1px solid #3A506D; border-left:4px solid var(--c); border-radius:11px; padding:18px 20px; box-shadow:0 7px 20px rgba(5,14,27,.13); }
.result-title { color:#F4F7FB; } .result p { color:#BCC9D8; }
.rate-head { color:#AABBD0; } .rate-head b { color:#F4F7FB; }
.rate-track { background:#344A66; } .rate-fill { background:linear-gradient(90deg,#E77B80,#D94B50); }
div.stButton > button,div.stFormSubmitButton > button { border-radius:8px; font-weight:650; }
div.stButton > button[kind="secondary"] { background:#293D59; color:#E0E8F1; border:1px solid #4A6281; }
div.stButton > button[kind="secondary"]:hover { border-color:#D94B50; color:#FFF; background:#3B394C; }
div.stButton > button[kind="primary"],div.stFormSubmitButton > button { background:#C9424B; color:#FFF; border:1px solid #D94B50; }
div.stButton > button[kind="primary"]:hover,div.stFormSubmitButton > button:hover { background:#AD343D; }
[data-baseweb="select"] > div,[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stDateInput"] input,[data-testid="stTextArea"] textarea { background:#263A56 !important; color:#F4F7FB !important; border-color:#455D7B !important; }
label,[data-testid="stWidgetLabel"] p { color:#C0CCDA !important; }
[data-testid="stDataFrame"],[data-testid="stExpander"] { border:1px solid #3A506D; background:#1F3048; }
[data-testid="stChatMessage"] { background:#263A56; border:1px solid #405875; border-radius:10px; }
[data-testid="stChatMessage"] p,[data-testid="stChatMessage"] li { color:#E8EFF7 !important; }
.stTabs [data-baseweb="tab"] { color:#A6B6C9; }
.stTabs [aria-selected="true"] { color:#FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"] { background:#D94B50; }
.genie-title { color:#F0F4FA; font-size:1.02rem; font-weight:750; }
.genie-tag { color:#B9DCEB; background:#203D53; border:1px solid #42677F; border-radius:999px; padding:4px 10px; font-size:.68rem; font-weight:700; letter-spacing:.04em; }
.genie-head { display:flex; align-items:center; justify-content:space-between; gap:12px; padding-bottom:12px; border-bottom:1px solid #3A506D; margin-bottom:14px; }
.genie-intro { color:#AFC0D2; font-size:.9rem; margin:4px 0 14px; }
.genie-answer-label { color:#8FC5D8; font-size:.68rem; font-weight:800; letter-spacing:.11em; text-transform:uppercase; margin-bottom:8px; }
.genie-result-note { color:#9FB1C6; font-size:.78rem; }
[data-testid="stChatMessage"] { padding:14px 16px; margin-bottom:12px; }
[data-testid="stChatMessage"]:has([data-testid="stMarkdownContainer"]) { border-radius:12px; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height:1.62; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong { color:#F5F8FC; }
[data-testid="stTabs"] button { font-weight:650; }
[data-testid="stDataFrame"] { border:1px solid #3A506D; border-radius:9px; }
div[data-testid="stExpander"] summary { color:#D7E3EF; font-weight:650; }

.empty h3 { color:#F4F7FB; } .empty p,.group-label { color:#A4B4C8; }
@media(max-width:900px) { .block-container { padding:1rem; } .page-header { padding:16px; } }

/* Dashboard KPI and information-icon refinement */
.kpi {
  box-sizing:border-box; display:flex; flex-direction:column; align-items:stretch;
  min-height:132px !important; height:100%; padding:17px 18px 16px !important;
  border:1px solid #405873 !important; border-radius:15px !important;
  background:linear-gradient(145deg,rgba(39,61,88,.98),rgba(29,46,69,.98)) !important;
  box-shadow:0 8px 22px rgba(4,12,24,.18) !important;
  transition:border-color .18s ease, transform .18s ease, box-shadow .18s ease;
}
.kpi:hover { border-color:#6485A5 !important; box-shadow:0 11px 26px rgba(4,12,24,.24) !important; transform:translateY(-2px); }
.kpi-label { display:flex; align-items:center; gap:8px; min-height:23px; color:#C0CDDC !important; font-size:.88rem; font-weight:600; line-height:1.35; }
.kpi-label-text { min-width:0; }
.kpi-info,.help-dot {
  display:inline-flex !important; flex:0 0 17px; width:17px; height:17px;
  align-items:center; justify-content:center; box-sizing:border-box;
  border:1px solid #7895B2; border-radius:50%; background:rgba(112,151,185,.12);
  color:#C7DFEF !important; font-family:Inter,system-ui,sans-serif; font-size:10px !important;
  font-style:normal; font-weight:750; line-height:1; margin:0 !important;
  cursor:help; vertical-align:middle; transition:background .18s ease,border-color .18s ease,color .18s ease;
}
.kpi-info:hover,.help-dot:hover { color:#FFFFFF !important; background:#426987; border-color:#A9CBE0; }
.kpi-value { margin-top:9px; color:#F7FAFD !important; font-size:1.8rem !important; font-weight:800; letter-spacing:-.035em; line-height:1.12; }
.kpi-sub { margin-top:auto; padding-top:9px; color:#A9BBD0 !important; font-size:.78rem; line-height:1.45; min-height:1.45em; }
.kpi.accent { border-top:1px solid #58728F !important; }
.section-title { display:flex; align-items:center; gap:8px; color:#F3F7FC !important; font-size:1rem; line-height:1.4; font-weight:750; }
.section-title .help-dot { flex:0 0 17px; }
.section-sub { margin-top:5px; color:#A9BBD0 !important; font-size:.84rem; line-height:1.45; }
@media(max-width:900px) {
  .kpi { min-height:126px !important; padding:15px !important; }
  .kpi-value { font-size:1.6rem !important; }
}
@media(max-width:700px) {
  [data-testid="stHorizontalBlock"]:has(.kpi) { flex-wrap:wrap !important; }
  [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="column"] { flex:1 1 calc(50% - .5rem) !important; width:auto !important; }
}

/* Reliable accessible hover/focus tooltips for custom information icons. */
.help-dot,.kpi-info { position:relative; z-index:5; }
.help-dot::after,.kpi-info::after {
  content:attr(data-tooltip);
  position:absolute; left:50%; bottom:calc(100% + 10px);
  transform:translate(-50%, 4px);
  width:max-content; max-width:min(280px, 72vw);
  white-space:normal; text-align:left; line-height:1.45;
  padding:9px 11px; border-radius:8px;
  background:#0D1929; color:#F4F7FB;
  border:1px solid #526B88; box-shadow:0 8px 24px rgba(0,0,0,.38);
  font:500 12px/1.45 Inter,system-ui,sans-serif;
  opacity:0; visibility:hidden; pointer-events:none;
  transition:opacity .14s ease, transform .14s ease;
}
.help-dot:hover::after,.help-dot:focus::after,
.kpi-info:hover::after,.kpi-info:focus::after {
  opacity:1; visibility:visible; transform:translate(-50%,0);
}
.help-dot:focus,.kpi-info:focus { outline:2px solid #8FC5D8; outline-offset:3px; }

/* Consistent dashboard chart row and operational highlight cards. */
.dashboard-chart-card { height:100%; min-height:465px; }
.insight-card {
  box-sizing:border-box; height:100%; min-height:138px;
  display:flex; flex-direction:column; justify-content:flex-start;
  padding:18px 19px !important; gap:7px;
  border-radius:14px !important;
  background:linear-gradient(145deg,rgba(39,61,88,.98),rgba(29,46,69,.98)) !important;
  border:1px solid #405873 !important;
  box-shadow:0 8px 22px rgba(4,12,24,.16) !important;
}
.insight-label { line-height:1.35; min-height:2.2em; }
.insight-value { line-height:1.25; overflow-wrap:anywhere; }
.insight-detail { line-height:1.45; overflow-wrap:anywhere; }

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("genie", {})

# ---------------------------------------------------------------------------
# Live Unity Catalog data access
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def vessel_stats_frame():
    return dashboard_vessel_frame()

@st.cache_data(ttl=60, show_spinner=False)
def employee_frame():
    df = dashboard_employee_frame().copy()
    df['p'] = pd.to_numeric(df['overtime_pct'], errors='coerce').fillna(0)
    df['t'] = pd.to_numeric(df['total_shifts'], errors='coerce').fillna(0)
    df['o'] = pd.to_numeric(df['overtime_shifts'], errors='coerce').fillna(0)
    return df

def get_employee_list():
    df = dashboard_employee_frame()
    employees = []
    for r in df.to_dict('records'):
        guid = str(r.get('user_guid') or '')
        total = int(r.get('total_shifts') or 0)
        overtime = int(r.get('overtime_shifts') or 0)
        pct = round(float(r.get('overtime_pct') or 0), 1)
        name = str(r.get('employee') or guid).strip() or guid
        employees.append({'user_guid': guid, 'employee': name, 'total_shifts': total,
            'overtime_shifts': overtime, 'overtime_pct': pct,
            'first_date': r.get('first_date') or '', 'last_date': r.get('last_date') or '',
            'label': f'{name} · {guid[:8]} · {total} shifts · {pct}% overtime'})
    return sorted(employees, key=lambda employee: employee["employee"].casefold())

def get_employee_history(user_guid, before_date_str):
    return employee_history(user_guid, before_date_str)

def get_vessel_schedule_data():
    df = vessel_schedule_frame().copy()
    if df.empty: return df
    df['vessel'] = df['vessel'].fillna('Unnamed vessel').astype(str)
    df['customer_name'] = df['customer_name'].fillna('Unknown customer').astype(str)
    df['scheduled_arrival'] = df['scheduled_arrival'].fillna('').astype(str)
    df['schedule_label'] = df['vessel'] + ' · ' + df['scheduled_arrival'] + ' · ' + df['vessel_schedule_guid'].astype(str).str[:8]
    return df

def vessel_model_features(r):
    cols = ['arrival_year','arrival_month','arrival_day_of_week','cargo_tonnage','ship_id','agent_id','stevedore_id','metro_co_id','commodity_summary_id','customer_id','port_id','berth_id','pier_id','terminal_id','discharge_flag','load_flag','units']
    out = {}
    for c in cols:
        source = 'model_cargo_tonnage' if c == 'cargo_tonnage' else ('model_units' if c == 'units' else c)
        v = r.get(source)
        if c == 'terminal_id' and (v is None or pd.isna(v) or str(v).strip() == ''): v = None
        elif c in ('arrival_year','arrival_month','arrival_day_of_week'): v = int(v)
        elif c == 'cargo_tonnage': v = float(v)
        elif v is not None and not pd.isna(v): v = str(v)
        out[c] = v
    return out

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


def section_title(title, subtitle=None, tooltip=None):
    sub = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    tip = tooltip or subtitle or title
    st.markdown(
        f'<div class="section-title">{esc(title)} '
        f'<span class="help-dot" tabindex="0" role="button" aria-label="More information" '
        f'data-tooltip="{esc(tip)}">i</span></div>{sub}',
        unsafe_allow_html=True,
    )


def kpi_html(label, value, sub="", accent=False):
    cls = "kpi accent" if accent else "kpi"
    tips = {
        "Vessels tracked": "Number of distinct vessels represented in the dashboard snapshot.",
        "Late arrival rate": "Percentage of vessel schedules recorded as late across the available snapshot.",
        "Employees": "Number of employees represented in the workforce snapshot.",
        "Average overtime rate": "Average employee overtime percentage across the available employee summaries.",
    }
    tip = tips.get(label, sub or label)
    return (
        f'<div class="{cls}"><div class="kpi-label"><span class="kpi-label-text">{esc(label)}</span>'
        f'<span class="kpi-info" tabindex="0" role="button" aria-label="More information" data-tooltip="{esc(tip)}">i</span></div>'
        f'<div class="kpi-value">{esc(value)}</div>'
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
    color = "#B5121B" if positive else SKY_600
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
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#C3D0DE"),
        legend=dict(orientation="h", y=-0.2, title=None),
        hoverlabel=dict(bgcolor="#263A56", bordercolor="#526B88", font_color="#F4F7FB"),
        coloraxis_showscale=False,
    )
    # Keep charts clean: remove gridlines on both axes.
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="#526B88", tickfont=dict(color="#AFC0D2"))
    fig.update_yaxes(showgrid=False, zeroline=False, showline=True, linecolor="#526B88", tickfont=dict(color="#AFC0D2"))
    return fig


# ---------------------------------------------------------------------------
# Model Serving
# ---------------------------------------------------------------------------
def predict(endpoint, features):
    client = WorkspaceClient()
    if endpoint == VESSEL_ENDPOINT:
        columns = ['arrival_year','arrival_month','arrival_day_of_week','cargo_tonnage','ship_id','agent_id','stevedore_id','metro_co_id','commodity_summary_id','customer_id','port_id','berth_id','pier_id','terminal_id','discharge_flag','load_flag','units']
        required = [c for c in columns if c != 'terminal_id']
    elif endpoint == OVERTIME_ENDPOINT:
        columns = ['previous_overtime_days','previous_work_days','previous_overtime_rate','shift_number','work_month','work_day_of_week','work_day_of_month']
        required = columns
    else: raise ValueError(f'Unknown serving endpoint: {endpoint}')
    missing = [c for c in required if features.get(c) is None]
    if missing: raise ValueError(f'Missing required model inputs: {missing}')
    response = client.serving_endpoints.query(name=endpoint, dataframe_split=DataframeSplitInput(columns=columns, data=[[features.get(c) for c in columns]]))
    predictions = getattr(response, 'predictions', None)
    if not predictions: raise RuntimeError(f'{endpoint} returned no prediction.')
    value = predictions[0]
    if isinstance(value, dict): value = value.get('prediction')
    if value is None: raise RuntimeError(f'{endpoint} returned an empty prediction.')
    return float(value) if endpoint == OVERTIME_ENDPOINT else int(value)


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
    """Send a question to the Genie space and return its answer, SQL and result data."""
    state = genie_state(ctx)
    result = {"text": "", "sql": None, "data": None, "suggestions": []}

    try:
        if not GENIE_SPACE_ID:
            raise RuntimeError("GENIE_SPACE_ID is not configured. Add the Genie Agent resource to this Databricks App.")
        client = WorkspaceClient()
        if state["conv"] is None:
            msg = client.genie.start_conversation_and_wait(
                space_id=GENIE_SPACE_ID, content=question
            )
            state["conv"] = msg.conversation_id
        else:
            msg = client.genie.create_message_and_wait(
                space_id=GENIE_SPACE_ID,
                conversation_id=state["conv"],
                content=question,
            )

        status = getattr(msg, "status", None)
        status = getattr(status, "value", status)
        if status in ("FAILED", "CANCELLED"):
            detail = getattr(msg, "error", None) or f"Genie message status: {status}"
            raise RuntimeError(str(detail))

        for att in (getattr(msg, "attachments", None) or []):
            text_attachment = getattr(att, "text", None)
            if text_attachment and getattr(text_attachment, "content", None):
                result["text"] += text_attachment.content + "\n\n"

            query_attachment = getattr(att, "query", None)
            if query_attachment:
                if getattr(query_attachment, "description", None):
                    result["text"] += query_attachment.description + "\n\n"
                if getattr(query_attachment, "query", None):
                    result["sql"] = query_attachment.query

                attachment_id = getattr(att, "attachment_id", None) or getattr(att, "id", None)
                if attachment_id:
                    try:
                        qr = client.genie.get_message_attachment_query_result(
                            space_id=GENIE_SPACE_ID,
                            conversation_id=msg.conversation_id,
                            message_id=msg.message_id,
                            attachment_id=attachment_id,
                        )
                        statement = getattr(qr, "statement_response", None)
                        if statement and getattr(statement, "manifest", None):
                            data_array = getattr(getattr(statement, "result", None), "data_array", None)
                            if data_array:
                                result["data"] = _to_frame(statement)
                    except Exception as query_err:
                        result["text"] += (
                            "The answer was generated, but the SQL result could not be loaded. "
                            f"Details: {query_err}\n\n"
                        )

            suggested = getattr(att, "suggested_questions", None)
            if suggested is not None:
                result["suggestions"].extend(
                    list(getattr(suggested, "questions", None) or [])
                )

        if not result["text"].strip():
            msg_error = getattr(msg, "error", None)
            attachment_count = len(getattr(msg, "attachments", None) or [])
            logging.warning(
                "Genie returned no text. status=%s conversation_id=%s message_id=%s attachments=%s error=%s",
                status, getattr(msg, "conversation_id", None), getattr(msg, "message_id", None),
                attachment_count, msg_error,
            )
            result["text"] = (
                f"Genie returned no readable text answer. Status: {status or 'unknown'}. "
                f"Attachments received: {attachment_count}."
                + (f" Details: {msg_error}" if msg_error else "")
                + "\\n\\nPlease check the Databricks App Logs for the matching Genie request."
            )
        return result

    except Exception as err:
        logging.exception("Genie request failed for space_id=%s context=%s", GENIE_SPACE_ID, ctx)
        state["conv"] = None
        result["text"] = (
            "I couldn't complete the Genie request.\n\n"
            f"**Diagnostic:** {type(err).__name__}: {err}\n\n"
            f"**Genie Space ID:** {GENIE_SPACE_ID or 'NOT SET'}\n\n"
            "Verify that the Genie Agent resource is attached to this app with CAN RUN permission, "
            "the resource key is genie-space, and the app service principal can access the Genie data "
            "and its SQL warehouse. The full traceback has been written to the Databricks App Logs."
        )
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
    with st.container(border=True):
        st.markdown('<div class="genie-answer-label">Genie response</div>', unsafe_allow_html=True)
        st.markdown(message["content"])
        df = message.get("data")
        if df is not None and not df.empty:
            st.markdown('<div class="genie-answer-label">Query results</div>', unsafe_allow_html=True)
            fig = auto_chart(df)
            if fig is not None:
                t_table, t_chart = st.tabs(["Data table", "Visualization"])
                with t_table:
                    st.dataframe(df, use_container_width=True, hide_index=True)
                with t_chart:
                    st.plotly_chart(fig, use_container_width=True, key=f"chart_{key}", config={"displaylogo": False})
            else:
                st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"{len(df):,} rows returned")
        if message.get("sql"):
            with st.expander("Inspect generated SQL"):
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
        '<div class="brand">'
        '<div class="brand-app">BeetleRim Technologies<span>Logistic Analytics</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("navigation_target"):
        st.session_state["nav_page"] = st.session_state.pop("navigation_target")

    st.markdown('<div class="nav-label">Menu</div>', unsafe_allow_html=True)
    visible_pages = {name: icon for name, icon in PAGES.items() if name != "Genie Assistant"}
    if st.session_state.get("nav_page") not in visible_pages:
        st.session_state["nav_page"] = "Dashboard"
    page = st.radio(
        "Navigation",
        list(visible_pages.keys()),
        key="nav_page",
        format_func=lambda p: f"{visible_pages[p]} {p}",
        label_visibility="collapsed",
    )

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


# Floating Ask AI launcher and slide-out assistant drawer, available on every page.
st.session_state.setdefault("ask_ai_open", False)
if st.button(
    "Ask AI" if not st.session_state.ask_ai_open else "Close AI",
    key="floating_ask_ai",
    icon=":material/auto_awesome:" if not st.session_state.ask_ai_open else ":material/close:",
    type="primary",
):
    st.session_state.ask_ai_open = not st.session_state.ask_ai_open
    st.rerun()

if st.session_state.ask_ai_open:
    with st.container(key="ask_ai_drawer"):
        st.markdown(
            '<div class="ask-ai-drawer-heading"><span>Logistics AI Assistant</span>'
            '<span class="ask-ai-drawer-tag">Databricks Genie</span></div>',
            unsafe_allow_html=True,
        )
        genie_panel(
            "floating",
            [
                "Which vessels have the highest delay rate?",
                "Show monthly overtime trends",
                "How many vessel schedules are available?",
            ],
            title="Ask a question",
        )

# ---------------------------------------------------------------------------
# Shared: prediction trends
# ---------------------------------------------------------------------------
def show_trends():
    try:
        persisted = overtime_prediction_frame()
    except Exception as error:
        persisted = pd.DataFrame()
        st.warning(f"Could not load persisted overtime predictions: {error}")
    rows = []
    if not persisted.empty:
        for r in persisted.to_dict("records"):
            try:
                pred = int(float(r.get("predicted_overtime")))
            except (TypeError, ValueError):
                continue
            rows.append({
                "time": str(r.get("work_date") or ""),
                "module": "Employee Overtime",
                "prediction": pred,
                "result": str(r.get("prediction_result") or ""),
                "employee": str(r.get("employee") or r.get("user_guid") or ""),
                "shift": r.get("shift_number"),
            })
    # Vessel prediction history is session-only until a results table is configured.
    for r in st.session_state.history:
        if r.get("module") == "Vessel Delay":
            rows.append({**r, "employee": "", "shift": None})
    df = pd.DataFrame(rows)
    total = len(df)
    ot = int((df["module"] == "Employee Overtime").sum()) if total else 0
    vd = int((df["module"] == "Vessel Delay").sum()) if total else 0
    pos = int((df["prediction"] == 1).sum()) if total else 0
    kpi_row([
        ("Total predictions", total, "Persisted overtime + session vessel"),
        ("Overtime predictions", ot, "Unity Catalog results"),
        ("Vessel predictions", vd, "Current session"),
        ("Positive results", pos, "Overtime or late"),
    ])
    if not total:
        st.info("No persisted overtime predictions or vessel predictions are available yet.")
        return
    df = df.sort_values("time").reset_index(drop=True)
    df["#"] = df.groupby("module").cumcount() + 1
    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            section_title("Prediction history", "Predicted class per request")
            fig = px.line(df, x="#", y="prediction", color="module", markers=True, line_shape="hv", color_discrete_map={"Employee Overtime": GRAY_500, "Vessel Delay": SKY_600})
            fig.update_yaxes(tickvals=[0, 1], range=[-0.2, 1.2], title="Class")
            fig.update_xaxes(title="Request #")
            st.plotly_chart(style_fig(fig, 280), use_container_width=True, key="trend_line", config={"displaylogo": False})
    with right:
        with st.container(border=True):
            section_title("Outcome by model", "Count of results")
            counts = df.assign(outcome=df["prediction"].map({1: "Positive", 0: "Negative"})).groupby(["module", "outcome"]).size().reset_index(name="count")
            fig = px.bar(counts, x="module", y="count", color="outcome", barmode="group", color_discrete_map={"Positive": "#D71920", "Negative": "#D6D1DE"})
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            st.plotly_chart(style_fig(fig, 280), use_container_width=True, key="trend_bar", config={"displaylogo": False})
    with st.container(border=True):
        section_title("Recent predictions")
        st.dataframe(df.drop(columns=["#"]).iloc[::-1].rename(columns=str.title), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Dashboard":
    page_header("Dashboard", "Overview of fleet punctuality and workforce overtime.")

    vs = vessel_stats_frame()
    emp = employee_frame()
    total_sched = vs["schedules"].sum()
    modelled_sched = vs["modelled_schedules"].sum()
    late_rate = (vs["late"].sum() / modelled_sched * 100) if modelled_sched else 0

    kpi_row([
        ("Vessels tracked", f"{vs['vessel'].nunique():,}", f"{int(total_sched):,} schedules with vessel names"),
        ("Late arrival rate", f"{late_rate:.1f}%", f"{int(modelled_sched):,} modelled schedules"),
        ("Employees", f"{len(emp):,}", f"{int(emp['t'].sum()):,} shifts"),
        ("Average overtime rate", f"{emp['p'].mean():.1f}%", "Per employee"),
    ])

    # Explicit breathing room between the KPI strip and the chart row.
    st.markdown("<div class=\"dashboard-kpi-gap\"></div>", unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            section_title(
                "Highest delay rate by vessel",
                "Top 10 vessels · minimum 10 modelled schedules · compared with fleet average",
            )
            # Calculate the displayed rate from its numerator and denominator so
            # the chart cannot drift from the counts shown to the user.
            top = vs[vs["modelled_schedules"] >= 10].copy()
            if not top.empty:
                top["delay_rate"] = (
                    100.0 * top["late"] / top["modelled_schedules"].where(top["modelled_schedules"] > 0, 1)
                )
                top = (
                    top.sort_values(
                        ["delay_rate", "late", "modelled_schedules"],
                        ascending=[False, False, False],
                    )
                    .head(10)
                    .sort_values(["delay_rate", "vessel"], ascending=[True, True])
                )
                top["late_share"] = top.apply(
                    lambda row: f'{row["delay_rate"]:.1f}% · {int(row["late"]):,}/{int(row["modelled_schedules"]):,}',
                    axis=1,
                )
                fig = px.bar(
                    top,
                    x="delay_rate",
                    y="vessel",
                    orientation="h",
                    text="late_share",
                    custom_data=["late", "modelled_schedules", "schedules", "avg_delay"],
                    labels={
                        "delay_rate": "Delay rate (%)",
                        "vessel": "",
                        "avg_delay": "Average delay (days)",
                    },
                )
                fig.update_traces(
                    marker_color=SKY_600,
                    texttemplate="%{text}",
                    textposition="outside",
                    textfont_color="#DCE7F2",
                    cliponaxis=False,
                    marker_line_width=0,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Delay rate: %{x:.1f}%<br>"
                        "Late / modelled: %{customdata[0]:,.0f} / %{customdata[1]:,.0f}<br>"
                        "All named schedules: %{customdata[2]:,.0f}<br>"
                        "Average delay: %{customdata[3]:.1f} days"
                        "<extra></extra>"
                    ),
                )
                fig.update_xaxes(
                    title="Delay rate",
                    range=[0, max(10.0, min(100.0, float(top["delay_rate"].max()) * 1.18))],
                    ticksuffix="%",
                    rangemode="tozero",
                    gridcolor="rgba(150,170,195,.16)",
                )
                fig.add_vline(
                    x=late_rate,
                    line_dash="dash",
                    line_color="#F2C879",
                    line_width=2,
                    annotation_text=f"Fleet average {late_rate:.1f}%",
                    annotation_position="top",
                    annotation_font_color="#F2D9A5",
                )
                fig.update_layout(
                    height=390,
                    margin=dict(l=8, r=105, t=30, b=42),
                    yaxis_title=None,
                    showlegend=False,
                )
                if top["delay_rate"].nunique() == 1:
                    st.caption(
                        "All displayed vessels currently have the same delay rate. "
                        "The labels show each vessel's late and modelled schedule counts; "
                        "equal rates are retained rather than artificially altered."
                    )
                st.plotly_chart(
                    style_fig(fig, 390),
                    use_container_width=True,
                    key="dash_vessels",
                    config=CHART_CONFIG,
                )
            else:
                st.info("No vessels have at least 10 modelled schedules in the current data snapshot.")
    with right:
        with st.container(border=True):
            section_title(
                "Employees by overtime level",
                "Share of shifts worked as overtime · high is 33% or more",
                tooltip=(
                    "Low: below 25% of shifts. Moderate: 25% to below 33%. "
                    "High: 33% or more of shifts worked as overtime."
                ),
            )
            bands = pd.DataFrame({
                "level": ["Low (<25%)", "Moderate (25–<33%)", "High (≥33%)"],
                "employees": [
                    int((emp["p"] < OVERTIME_LOW_MAX).sum()),
                    int(((emp["p"] >= OVERTIME_LOW_MAX) & (emp["p"] < OVERTIME_HIGH_MIN)).sum()),
                    int((emp["p"] >= OVERTIME_HIGH_MIN).sum()),
                ],
            })
            fig = px.bar(bands, x="level", y="employees", text="employees", color="level",
                         color_discrete_sequence=[SKY_200, SKY_400, SKY_700])
            fig.update_traces(textposition="outside", textfont_color="#E8F1F8", cliponaxis=False, marker_line_width=0)
            fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None)
            fig.update_yaxes(range=[0, max(12, int(bands["employees"].max()) + 4)], dtick=10)
            fig.update_layout(height=390, margin=dict(l=8, r=18, t=28, b=52))
            st.plotly_chart(style_fig(fig, 390), use_container_width=True, key="dash_emp", config=CHART_CONFIG)

    # Operational highlights with context, using the same verified dashboard frames.
    st.markdown('<div class="overview-section"></div>', unsafe_allow_html=True)
    section_title(
        "Operational highlights",
        "Key exceptions and data coverage from the current vessel and workforce snapshot",
        tooltip="These summaries are calculated from the same live dashboard data used by the charts above.",
    )
    highlight_cols = st.columns(3)
    # Use the same minimum sample threshold as the ranked vessel chart.
    MIN_VESSEL_SAMPLE = 10
    eligible_vessels = vs[vs["modelled_schedules"] >= MIN_VESSEL_SAMPLE] if not vs.empty else vs
    top_vessel = (
        eligible_vessels.sort_values(["delay_rate", "late", "modelled_schedules"], ascending=[False, False, False]).iloc[0]
        if not eligible_vessels.empty else None
    )
    high_overtime_count = int((emp["p"] >= OVERTIME_HIGH_MIN).sum()) if not emp.empty else 0
    employee_count = int(len(emp))
    coverage_pct = (100.0 * modelled_sched / total_sched) if total_sched else 0.0
    highlights = [
        (
            "Vessel with highest delay",
            str(top_vessel["vessel"]) if top_vessel is not None else "No vessel data",
            (
                f'{float(top_vessel["delay_rate"]):.1f}% delay · '
                f'{int(top_vessel["late"]):,} of {int(top_vessel["modelled_schedules"]):,} modelled schedules '
                f'(minimum {MIN_VESSEL_SAMPLE})'
            ) if top_vessel is not None else f"No vessels meet the {MIN_VESSEL_SAMPLE}-schedule ranking threshold",
        ),
        (
            "Employees with ≥33% overtime",
            f"{high_overtime_count:,} of {employee_count:,}",
            f"Employees with overtime on at least 33% of their shifts",
        ),
        (
            "Schedules not yet modelled",
            f"{max(0, int(total_sched - modelled_sched)):,}",
            f"{int(modelled_sched):,} of {int(total_sched):,} named schedules modelled · {coverage_pct:.1f}% coverage",
        ),
    ]
    for col, (label, value, detail) in zip(highlight_cols, highlights):
        with col:
            st.markdown(
                f'<div class="insight-card"><div class="insight-label">{esc(label)}</div>'
                f'<div class="insight-value">{esc(value)}</div><div class="insight-detail">{esc(detail)}</div></div>',
                unsafe_allow_html=True,
            )

    high_overtime_employees = emp[emp["p"] >= OVERTIME_HIGH_MIN].copy()
    high_overtime_employees = high_overtime_employees.sort_values(
        ["p", "o", "t"], ascending=[False, False, False]
    )
    with st.expander(f"View high-overtime employees ({len(high_overtime_employees)})"):
        if high_overtime_employees.empty:
            st.info("No employees currently meet the high-overtime threshold.")
        else:
            employee_display = high_overtime_employees[
                ["employee", "user_guid", "t", "o", "p", "first_date", "last_date"]
            ].rename(columns={
                "employee": "Employee",
                "user_guid": "Employee ID",
                "t": "Shifts",
                "o": "Overtime shifts",
                "p": "Overtime %",
                "first_date": "First shift",
                "last_date": "Last shift",
            })
            employee_display["Overtime %"] = employee_display["Overtime %"].map(lambda value: f"{value:.1f}%")
            employee_display["Active period"] = (
                employee_display.pop("First shift").astype(str)
                + " to "
                + employee_display.pop("Last shift").astype(str)
            )
            st.dataframe(employee_display, hide_index=True, use_container_width=True)

elif page == "Employee Overtime":
    page_header("Employee Overtime", "Review employee history and predict overtime for a selected date and shift.")

    employees = get_employee_list()
    employee_by_guid = {employee["user_guid"]: employee for employee in employees}
    employee_ids = list(employee_by_guid.keys())

    selected_guid = st.selectbox(
        "Employee",
        employee_ids,
        index=None,
        placeholder="Search and select an employee",
        format_func=lambda guid: employee_by_guid[guid]["employee"],
        key="overtime_employee_select",
    )

    if selected_guid:
        emp = employee_by_guid[selected_guid]
        section_title(
            "Employee details",
            "Historical shift activity for the selected employee.",
        )
        kpi_row([
            ("Employee", emp["employee"], f"Employee ID: {emp['user_guid']}"),
            ("Total shifts", f"{emp['total_shifts']:,}", f"{emp['first_date']} to {emp['last_date']}"),
            ("Overtime shifts", f"{emp['overtime_shifts']:,}", "Historical overtime shifts"),
            ("Historical overtime rate", f"{emp['overtime_pct']:.1f}%", "Overtime shifts / total shifts"),
        ])

        with st.container(border=True):
            section_title("Prediction inputs", "Choose the date and shift to evaluate.")
            c1, c2 = st.columns(2)
            pred_date = c1.date_input("Required overtime date", value=date.today(), key="overtime_prediction_date")
            shift = c2.number_input(
                "Shift number",
                min_value=1,
                max_value=48,
                value=1,
                step=1,
                help="Select the shift to evaluate.",
                key="overtime_prediction_shift",
            )

            history = get_employee_history(emp["user_guid"], str(pred_date))
            if history:
                history_cols = st.columns(3)
                history_cols[0].markdown(
                    kpi_html("Previous work days", f"{history['work_days']:,}"),
                    unsafe_allow_html=True,
                )
                history_cols[1].markdown(
                    kpi_html("Previous overtime days", f"{history['overtime_days']:,}"),
                    unsafe_allow_html=True,
                )
                history_cols[2].markdown(
                    kpi_html("Previous overtime rate", f"{history['overtime_rate']:.1%}"),
                    unsafe_allow_html=True,
                )
                run_prediction = st.button(
                    "Run overtime prediction",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="run_employee_overtime_prediction",
                )
            else:
                run_prediction = False
                st.info(
                    "This employee has no recorded work history before the selected date. "
                    "Choose a later date to generate a prediction."
                )

        if history and run_prediction:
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
                    raw_result = predict(OVERTIME_ENDPOINT, features)
                    if raw_result not in (0, 1, 0.0, 1.0):
                        raise ValueError(
                            f"The overtime endpoint returned {raw_result!r}; "
                            "the current UI expects a binary class (0 or 1). "
                            "A probability chart requires the endpoint's probability output."
                        )
                    prediction_class = int(raw_result)
                    overtime_pct = 100.0 if prediction_class == 1 else 0.0
                    no_overtime_pct = 100.0 - overtime_pct
                    description = (
                        "The model predicts that this employee will work overtime."
                        if prediction_class == 1
                        else "The model predicts that this employee will not work overtime."
                    )
                    save_result(
                        "Employee Overtime",
                        prediction_class,
                        f"{emp['employee']} ({emp['user_guid'][:8]}): {description}",
                    )

                    st.markdown("---")
                    section_title(
                        "Prediction result",
                        f"{emp['employee']} · {pred_date:%d %b %Y} · Shift {int(shift)}",
                    )
                    result_cols = st.columns([1, 1.2])
                    with result_cols[0]:
                        result_panel(
                            f"{emp['employee']} ({emp['user_guid'][:8]})",
                            prediction_class,
                            description,
                            (
                                f"Based on {history['work_days']:,} previous work days, "
                                f"including {history['overtime_days']:,} overtime days. "
                                f"Historical overtime rate: {history['overtime_rate']:.1%}."
                            ),
                            positive=(prediction_class == 1),
                        )
                    with result_cols[1]:
                        prediction_chart = pd.DataFrame({
                            "Outcome": ["Overtime", "No overtime"],
                            "Share": [overtime_pct, no_overtime_pct],
                        })
                        fig = px.pie(
                            prediction_chart,
                            names="Outcome",
                            values="Share",
                            hole=0.58,
                            color="Outcome",
                            color_discrete_map={
                                "Overtime": "#D95B62",
                                "No overtime": SKY_600,
                            },
                        )
                        fig.update_traces(
                            texttemplate="%{label}<br>%{value:.0f}%",
                            textposition="outside",
                            hovertemplate="%{label}: %{value:.0f}%<extra></extra>",
                            marker=dict(line=dict(color="#17243A", width=2)),
                        )
                        fig.update_layout(
                            height=330,
                            showlegend=False,
                            annotations=[{
                                "text": "Predicted<br>class",
                                "x": 0.5,
                                "y": 0.5,
                                "showarrow": False,
                                "font": {"size": 15, "color": "#F4F7FB"},
                            }],
                        )
                        st.plotly_chart(
                            style_fig(fig, 330),
                            use_container_width=True,
                            key="employee_overtime_prediction_pie",
                            config=CHART_CONFIG,
                        )
                    st.caption(
                        "The pie chart shows the predicted class as a 100% / 0% outcome split. "
                        "It is not a model confidence score. A true probability split can only "
                        "be shown if the serving endpoint returns class probabilities."
                    )
                except Exception as error:
                    st.error("Prediction failed. See details below.")
                    st.exception(error)
    else:
        st.info("Select an employee by name to view their details and run an overtime prediction.")

elif page == "Vessel Delay":
    page_header("Vessel Delay", "Predict whether a scheduled vessel will arrive later than planned.")
    try:
        vessel_df = get_vessel_schedule_data()
        fleet = vessel_stats_frame()
    except Exception as error:
        st.error("Unable to load vessel data from Unity Catalog.")
        st.exception(error)
        vessel_df, fleet = pd.DataFrame(), pd.DataFrame()

    if vessel_df.empty:
        st.info("No vessel schedules with matching model feature records were found in Unity Catalog.")
    else:
        selected = st.selectbox("Vessel schedule", vessel_df["schedule_label"].tolist(), index=None, placeholder="Search by vessel, customer or arrival date")
        if selected:
            rec = vessel_df.loc[vessel_df["schedule_label"] == selected].iloc[0].to_dict()
            vessel_name = str(rec.get("vessel") or "Unnamed vessel")
            # Match normalized vessel names because fleet aggregates collapse
            # case and repeated whitespace into one canonical vessel.
            vessel_key = " ".join(vessel_name.casefold().split())
            hist = (
                fleet[fleet["vessel"].astype(str).map(lambda value: " ".join(value.casefold().split())) == vessel_key]
                if not fleet.empty else pd.DataFrame()
            )
            if hist.empty:
                total_sch, late_count, delay_rate, avg_delay = 0, 0, 0.0, 0.0
            else:
                h = hist.iloc[0]
                total_sch, late_count = int(h["schedules"]), int(h["late"])
                delay_rate, avg_delay = float(h["delay_rate"]), float(h["avg_delay"])
            cargo = float(rec.get("cargo_tonnage") or 0)
            units = rec.get("units") or ""
            kpi_row([("Vessel", vessel_name), ("Customer", rec.get("customer_name") or "Unknown"), ("Scheduled arrival", rec.get("scheduled_arrival") or "Not available"), ("Cargo", f"{cargo:,.0f} {units}")])
            with st.container(border=True):
                section_title("Historical performance", f"Recorded schedules for {vessel_name}")
                left, right = st.columns([3, 2])
                with left:
                    k1, k2, k3 = st.columns(3)
                    k1.markdown(kpi_html("Schedules", total_sch), unsafe_allow_html=True)
                    k2.markdown(kpi_html("Late arrivals", late_count), unsafe_allow_html=True)
                    k3.markdown(kpi_html("Avg delay", f"{avg_delay:.1f} days"), unsafe_allow_html=True)
                with right:
                    rate_bar("Historical delay rate", delay_rate)
                    fleet_rate = fleet["late"].sum() / fleet["modelled_schedules"].sum() * 100 if not fleet.empty and fleet["modelled_schedules"].sum() else 0
                    rate_bar("Fleet average", fleet_rate)
                run = st.button("Run prediction", type="primary", icon=":material/play_arrow:")
            if run:
                with st.spinner("Requesting live model prediction..."):
                    try:
                        features = vessel_model_features(rec)
                        result = predict(VESSEL_ENDPOINT, features)
                        description = "Predicted late arrival." if result == 1 else "Predicted on-time arrival."
                        save_result("Vessel Delay", result, f"{vessel_name}: {description}")
                        arrival = rec.get("scheduled_arrival") or "date unavailable"
                        result_panel(f"{vessel_name}, scheduled {arrival}", result, description, "Prediction generated from the selected schedule model features. Historical metrics are shown separately.", positive=(result == 1))
                    except Exception as error:
                        st.error("Prediction failed. See details below.")
                        st.exception(error)
        else:
            with st.container(border=True):
                section_title("Fleet delay overview", "Live vessel schedule aggregates from Unity Catalog.")
                fig = px.scatter(fleet, x="schedules", y="delay_rate", size=fleet["avg_delay"].clip(lower=0) + 1, hover_name="vessel", size_max=26, hover_data={"schedules": True, "late": True, "avg_delay": ":.1f", "delay_rate": ":.1f"}, labels={"schedules": "Schedules", "delay_rate": "Delay rate (%)", "late": "Late", "avg_delay": "Avg delay (days)"})
                fig.update_traces(marker=dict(color=SKY_600, opacity=0.55, line=dict(width=1, color=SKY_700)))
                st.plotly_chart(style_fig(fig, 360), use_container_width=True, key="vd_scatter", config=CHART_CONFIG)

elif page == "Prediction Trends":
    page_header("Prediction Trends", "Persisted employee predictions and vessel predictions from this session.")
    show_trends()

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
