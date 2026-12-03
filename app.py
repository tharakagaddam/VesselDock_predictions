
from datetime import datetime, date
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import DataframeSplitInput
import time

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

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp {
        background: #f4f7fb;
        color: #172b4d;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e1e7f0;
    }

    [data-testid="stSidebar"] * {
        color: #203454;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    h1, h2, h3 {
        color: #16345c !important;
    }

    p, label, .stCaption {
        color: #1e293b;
    }

    .hero {
        background: linear-gradient(120deg, #123b70, #176b87);
        color: white;
        padding: 28px 32px;
        border-radius: 18px;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: white !important;
        margin-bottom: 8px;
    }

    .hero p {
        color: #e4efff;
        margin-bottom: 0;
    }

    .info-card {
        background: #ffffff;
        border: 1px solid #e1e8f2;
        border-radius: 16px;
        padding: 22px;
        min-height: 150px;
        box-shadow: 0 3px 12px rgba(26, 52, 87, 0.05);
    }

    .info-card h3 {
        margin-top: 0;
        font-size: 1.15rem;
    }

    .result-card {
        background: #ffffff;
        border: 1px solid #dce5f0;
        border-left: 6px solid #16836b;
        border-radius: 14px;
        padding: 22px;
        margin-top: 20px;
        box-shadow: 0 4px 14px rgba(26, 52, 87, 0.06);
    }

    .result-card h3 {
        margin: 0 0 8px 0;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: #1769aa;
        color: white;
        border: 0;
        border-radius: 9px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #125487;
        color: white;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e1e8f2;
        padding: 12px 10px;
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stMetricLabel"] {
        color: #334155;
        font-size: 0.82rem !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    [data-testid="stMetricValue"] {
        color: #16345c;
        font-size: 1.1rem !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    hr {
        border-color: #e1e7f0;
    }

    /* Readable text in chat, forms, and cards */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: #111827 !important;
    }

    [data-testid="stSelectbox"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stTextInput"] label {
        color: #1e293b !important;
        font-weight: 500;
    }

    [data-testid="stSelectbox"] > div > div {
        background-color: #ffffff !important;
        border: 1px solid #c5d8ec !important;
    }

    [data-testid="stNumberInput"] input {
        background-color: #ffffff !important;
    }

    .info-card p, .result-card p {
        color: #1e293b;
    }

    .suggestion-chip {
        background: #eef4fb;
        color: #1a3a5c !important;
        border: 1px solid #c5d8ec;
        border-radius: 10px;
        padding: 12px 18px;
        cursor: pointer;
        font-size: 0.92rem;
        transition: background 0.15s;
        width: 100%;
        text-align: left;
    }

    .suggestion-chip:hover {
        background: #dce8f6;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Session history ----------
if "history" not in st.session_state:
    st.session_state.history = []
if "genie_messages" not in st.session_state:
    st.session_state.genie_messages = []
if "genie_conversation_id" not in st.session_state:
    st.session_state.genie_conversation_id = None
if "genie_pending" not in st.session_state:
    st.session_state.genie_pending = None


# ---------- Vessel data (loaded from bundled JSON) ----------
_DATA_DIR = Path(__file__).parent
with open(_DATA_DIR / "vessel_data.json") as _f:
    _vdata = json.load(_f)
VESSEL_RECORDS = _vdata["records"]
VESSEL_STATS = _vdata["stats"]
VESSEL_LOOKUP = {r["l"]: r for r in VESSEL_RECORDS}

_UNUSED_VESSEL_OPTIONS = {
    "arrival_year": ["2021", "2022", "2023", "2024", "2025", "2026"],
    "cargo_tonnage": sorted([
        "0.0","1.0","2.0","3.0","4.0","5.0","6.0","7.0","8.0","9.0","10.0",
        "15.0","20.0","25.0","30.0","35.0","40.0","45.0","50.0","60.0","70.0",
        "80.0","90.0","100.0","150.0","200.0","250.0","300.0","400.0","500.0",
        "750.0","1000.0","1500.0","2000.0","3000.0","5000.0","7500.0","10000.0",
        "15000.0","20000.0","25000.0","30000.0","40000.0","50000.0","75000.0","100000.0",
    ], key=lambda x: float(x)),
    "ship_id": ["0","4","10","12","13","14","16","17","19","21","22","26","27","31","34","36","37"],
    "agent_id": ["0","2","3","4","5","7","8","9","10","11","12","13","14","15","17","18","19","100"],
    "stevedore_id": ["2"],
    "metro_co_id": ["1","17","19","20","23","27","30","51"],
    "commodity_summary_id": ["0","100","200","300","430","500","600","760","770"],
    "customer_id": [
        "(blank)","0","3","5","28","51","100","105","108","120","160","280",
        "410","438","481","510","515","521","536","550","655","820","950","975","983",
        "1032","1043","1045","1053","1065","1078","1130","1163","1200","1210","1215",
        "1222","1225","1230","1250","1280","1283","1300","1305","1315","1330","1340",
        "1375","1400","1414","1451","1464","1502","1505","1515","1864","1915","1938",
        "1950","1987","2000","2110","2111","2133","2190","2195","2310","2328","2335",
        "2336","2375","2405","2410","2420","2445","2530","2540","2615","2640","2645",
        "2650","2658","2661","2664","2700","2715","2730","2784","2945","2950","2966",
        "2970","2974","2980","2992","3010","3030","3045","3077","3643","3650","3655",
        "3719","3720","3725","3815","3818","3825","3835","3855","4340","4510","4512",
        "4521","4547","4570","4585","4610","4631","4640","4650","4685","4701","4705",
        "4725","4753","4770","4889","5300","5325","5335","5340","5346","5362","5392",
        "5395","5470","5475","5485","5550","5569","5575","5590","5625","5650","5660",
        "5685","5688","5700","5775","5850","5950","5985","6005","6010","6014","6025",
        "6037","6038","6040","6060","6075","6099","6118","6133","6200","6230","6555",
        "6603","7015","7018","7025","7055","7060","7062","7065","7096","7100","7115",
        "7133","7134","7150","7200","7375","7505","7570","7610","7620","7720","7728",
        "7890","7900","7950","8025","8050","8055","8073","8300","8320","8525","8800",
        "9110","9557",
    ],
    "port_id": ["(blank)"],
    "berth_id": ["(blank)"],
    "pier_id": ["(blank)"],
    "terminal_id": ["0.0","1.0","2.0","19.0","21.0","50.0","100.0"],
    "units": ["MTS"],
}

def _unused_get_vessel_dropdown_options():
    if not WAREHOUSE_ID:
        raise RuntimeError("DATABRICKS_WAREHOUSE_ID is not configured.")

    client = WorkspaceClient()

    sql = """
    SELECT 'arrival_year' AS field, CAST(arrival_year AS STRING) AS raw_value FROM sampletest.logistics.vessel_delay_model_data GROUP BY arrival_year
    UNION ALL SELECT 'cargo_tonnage', CAST(cargo_tonnage AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY cargo_tonnage
    UNION ALL SELECT 'ship_id', CAST(ship_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY ship_id
    UNION ALL SELECT 'agent_id', CAST(agent_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY agent_id
    UNION ALL SELECT 'stevedore_id', CAST(stevedore_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY stevedore_id
    UNION ALL SELECT 'metro_co_id', CAST(metro_co_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY metro_co_id
    UNION ALL SELECT 'commodity_summary_id', CAST(commodity_summary_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY commodity_summary_id
    UNION ALL SELECT 'customer_id', CAST(customer_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY customer_id
    UNION ALL SELECT 'port_id', CAST(port_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY port_id
    UNION ALL SELECT 'berth_id', CAST(berth_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY berth_id
    UNION ALL SELECT 'pier_id', CAST(pier_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY pier_id
    UNION ALL SELECT 'terminal_id', CAST(terminal_id AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY terminal_id
    UNION ALL SELECT 'units', CAST(units AS STRING) FROM sampletest.logistics.vessel_delay_model_data GROUP BY units
    ORDER BY field, raw_value
    """

    # Submit the query; wait up to 50 s for the first response.
    response = client.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=WAREHOUSE_ID,
        wait_timeout="50s",
        row_limit=5000,
    )

    # If the warehouse was cold the statement may still be PENDING/RUNNING.
    # Poll every 5 s for up to another 2 minutes.
    if response.status and response.status.state.value in ("PENDING", "RUNNING"):
        stmt_id = response.statement_id
        for _ in range(24):
            time.sleep(5)
            response = client.statement_execution.get_statement(stmt_id)
            if response.status.state.value not in ("PENDING", "RUNNING"):
                break

    if response.status and response.status.state.value == "FAILED":
        msg = response.status.error.message if response.status.error else "unknown error"
        raise RuntimeError(f"Query failed: {msg}")

    if not response.result or not response.result.data_array:
        raise RuntimeError(
            "No data returned from the warehouse. "
            "The warehouse may still be starting — please refresh the page in a minute."
        )

    rows = response.result.data_array
    raw = {}
    for field, raw_value in rows:
        if raw_value is None:
            continue
        cleaned = str(raw_value).strip()
        if not cleaned:
            cleaned = "(blank)"
        raw.setdefault(field, set()).add(cleaned)

    if not raw:
        raise RuntimeError("Query returned rows but no usable values.")

    return {k: sorted(v) for k, v in raw.items()}


# ---------- Employee overtime data (loaded from bundled JSON) ----------
with open(_DATA_DIR / "employee_data.json") as _ef:
    _edata = json.load(_ef)
_EMP_SUMMARIES = _edata["employees"]
_EMP_RECORDS = _edata["records"]
# Build a lookup: user_guid -> list of work records
_EMP_RECORD_MAP = {}
for _rec in _EMP_RECORDS:
    _EMP_RECORD_MAP.setdefault(_rec["g"], []).append(_rec)


def get_employee_list():
    """Return a list of employee dicts with summary stats from bundled data."""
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
    """Compute rolling history features for a specific employee before the given date."""
    recs = _EMP_RECORD_MAP.get(user_guid, [])
    filtered = [r for r in recs if r["d"] < before_date_str]
    if not filtered:
        return None
    work_dates = set(r["d"] for r in filtered)
    work_days = len(work_dates)
    overtime_days = sum(1 for r in filtered if r["ol"] == 1)
    total_ot_records = sum(r["or"] for r in filtered)
    total_records = sum(r["ar"] for r in filtered)
    if work_days == 0:
        return None
    return {
        "work_days": work_days,
        "overtime_days": overtime_days,
        "overtime_rate": round(overtime_days / work_days, 4),
        "total_ot_records": total_ot_records,
        "total_records": total_records,
    }


def ask_genie(question):
    """Send a question to the Genie space and return text, SQL, and data."""
    client = WorkspaceClient()
    result = {"text": "", "sql": None, "data": None}

    msg = None
    try:
        if st.session_state.genie_conversation_id is None:
            msg = client.genie.start_conversation_and_wait(
                space_id=GENIE_SPACE_ID,
                content=question,
            )
            st.session_state.genie_conversation_id = msg.conversation_id
        else:
            msg = client.genie.create_message_and_wait(
                space_id=GENIE_SPACE_ID,
                conversation_id=st.session_state.genie_conversation_id,
                content=question,
            )
    except Exception as api_err:
        # _and_wait raises when the message status is FAILED.
        # Reset conversation so the next question starts fresh.
        st.session_state.genie_conversation_id = None
        result["text"] = (
            f"Genie could not process this question.\n\n"
            f"**Error:** {api_err}\n\n"
            "**Likely cause:** The app's service principal (`app-58a7d0 logistic`) "
            "needs **SELECT** permission on the tables used by the Genie space.\n\n"
            "Ask your workspace admin to run:\n\n"
            "```\n"
            "GRANT USE CATALOG ON CATALOG sampletest TO `fcafd716-62e8-46c2-a228-a828d9042b0e`;\n"
            "GRANT USE SCHEMA ON SCHEMA sampletest.logistics TO `fcafd716-62e8-46c2-a228-a828d9042b0e`;\n"
            "GRANT SELECT ON SCHEMA sampletest.logistics TO `fcafd716-62e8-46c2-a228-a828d9042b0e`;\n"
            "```"
        )
        return result

    # Extract response content from attachments
    if msg and msg.attachments:
        for att in msg.attachments:
            if att.text and att.text.content:
                result["text"] += att.text.content + "\n"
            if att.query:
                if att.query.description:
                    result["text"] += att.query.description + "\n"
                if att.query.query:
                    result["sql"] = att.query.query
                # Retry fetching query results (query may still be executing)
                max_retries = 6
                for attempt in range(max_retries):
                    try:
                        qr = client.genie.get_message_query_result_by_attachment(
                            space_id=GENIE_SPACE_ID,
                            conversation_id=msg.conversation_id,
                            message_id=msg.message_id,
                            attachment_id=att.attachment_id,
                        )
                        if (
                            qr.statement_response
                            and qr.statement_response.result
                            and qr.statement_response.result.data_array
                        ):
                            columns = [
                                c.name
                                for c in qr.statement_response.manifest.schema.columns
                            ]
                            result["data"] = pd.DataFrame(
                                qr.statement_response.result.data_array,
                                columns=columns,
                            )
                            break
                        if attempt < max_retries - 1:
                            time.sleep(3)
                    except Exception:
                        if attempt < max_retries - 1:
                            time.sleep(3)

    if not result["text"].strip():
        if msg and msg.error:
            result["text"] = f"Sorry, I couldn't process that question: {msg.error}"
        else:
            result["text"] = "Here are the results:"

    return result


def predict(endpoint, features):
    client = WorkspaceClient()

    columns = list(features.keys())
    row = [features[column] for column in columns]

    response = client.serving_endpoints.query(
        name=endpoint,
        dataframe_split=DataframeSplitInput(
            columns=columns,
            data=[row],
        ),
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

def show_result(title, prediction, description, explanation):
    st.markdown(
        f"""
        <div class="result-card">
            <h3>✅ {title}</h3>
            <p><strong>Predicted class:</strong> {prediction}</p>
            <p><strong>Model result:</strong> {description}</p>
            <p>{explanation}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def show_trends():
    st.subheader("Prediction Trends")
    st.caption(
        "Results reflect predictions submitted during this app session. "
        "They are class predictions, not probabilities."
    )

    if not st.session_state.history:
        st.info(
            "No predictions have been submitted in this session yet. "
            "Open either prediction page to get started."
        )
        return

    df = pd.DataFrame(st.session_state.history)

    total = len(df)
    overtime_count = int((df["module"] == "Employee Overtime").sum())
    vessel_count = int((df["module"] == "Vessel Delay").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total predictions", total)
    c2.metric("Overtime predictions", overtime_count)
    c3.metric("Vessel predictions", vessel_count)

    st.markdown("### Prediction class history")

    left, right = st.columns(2)

    for col, module in [
        (left, "Employee Overtime"),
        (right, "Vessel Delay"),
    ]:
        with col:
            st.markdown(f"**{module}**")
            subset = df[df["module"] == module].copy()

            if subset.empty:
                st.info("No predictions submitted yet.")
            else:
                subset["Prediction #"] = range(1, len(subset) + 1)
                st.line_chart(
                    subset.set_index("Prediction #")[["prediction"]],
                    y_label="Predicted class (0 or 1)",
                )

    st.markdown("### Recent predictions")
    st.dataframe(
        df.iloc[::-1],
        use_container_width=True,
        hide_index=True,
    )

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🚢 Logistic Analytics")
    st.caption("Operations intelligence")
    st.divider()

    if st.session_state.get("navigation_target"):
        st.session_state["nav_page"] = st.session_state.pop("navigation_target")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Employee Overtime",
            "Vessel Delay",
            "Prediction Trends",
            "Genie Assistant",
        ],
        key="nav_page",
    )

    st.divider()
    st.caption("Machine learning predictions & data assistant")

# ---------- Dashboard ----------
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>Logistic Analytics</h1>
        <p>Monitor workforce overtime and predict vessel arrival delay risk.</p>
    </div>
    """, unsafe_allow_html=True)

    history = pd.DataFrame(st.session_state.history)

    total = len(history)
    overtime_total = (
        int((history["module"] == "Employee Overtime").sum())
        if not history.empty else 0
    )
    vessel_total = (
        int((history["module"] == "Vessel Delay").sum())
        if not history.empty else 0
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Predictions submitted", total)
    m2.metric("Overtime predictions", overtime_total)
    m3.metric("Vessel predictions", vessel_total)

    st.markdown("### Prediction tools")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>👥 Employee Overtime</h3>
            <p>Use worker history and shift information to predict an overtime class.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Overtime Prediction", use_container_width=True):
            st.session_state["navigation_target"] = "Employee Overtime"
            st.rerun()

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>🚢 Vessel Delay</h3>
            <p>Estimate whether a vessel is likely to arrive late by calendar day.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Vessel Prediction", use_container_width=True):
            st.session_state["navigation_target"] = "Vessel Delay"
            st.rerun()

    # Show the most recent result directly on the dashboard.
    if not history.empty:
        st.markdown("### Latest prediction")
        latest = history.iloc[-1]
        st.info(
            f"**{latest['module']}** — {latest['result']} "
            f"(Class {latest['prediction']})"
        )

    st.markdown("### Recent activity")
    show_trends()

# ---------- Employee overtime ----------
elif page == "Employee Overtime":
    st.markdown("""
    <div class="hero">
        <h1>👥 Employee Overtime Prediction</h1>
        <p>Select an employee and work date to predict overtime based on their actual history.</p>
    </div>
    """, unsafe_allow_html=True)

    # Load employee list from real data
    try:
        employees = get_employee_list()
    except Exception as _emp_err:
        st.error(f"Could not load employee list: {_emp_err}")
        employees = []

    if not employees:
        st.warning("No employee data available. Check the warehouse connection.")
    else:
        emp_labels = [e["label"] for e in employees]
        emp_map = {e["label"]: e for e in employees}

        selected_label = st.selectbox(
            "Select Employee",
            emp_labels,
            index=None,
            placeholder="Search by employee ID...",
        )

        if selected_label:
            emp = emp_map[selected_label]

            # ---- Employee profile card ----
            st.markdown("### Employee Profile")
            p1, p2 = st.columns(2)
            p1.metric("Employee ID", emp["user_guid"])
            p2.metric("Total Shifts", emp["total_shifts"])
            p3, p4 = st.columns(2)
            p3.metric("Overtime Shifts", emp["overtime_shifts"])
            p4.metric("OT Rate", f"{emp['overtime_pct']}%")

            st.caption(
                f"Data from {emp['first_date']} to {emp['last_date']}"
            )
            st.divider()

            # ---- Prediction parameters ----
            st.markdown("### Prediction Parameters")
            c1, c2 = st.columns(2)

            with c1:
                pred_date = st.date_input(
                    "Work Date",
                    value=date.today(),
                    help="Select the date to predict overtime for",
                )

            with c2:
                shift = st.number_input(
                    "Shift Number",
                    min_value=1,
                    max_value=48,
                    value=1,
                    help="Shift number for the work day (data range: 1-48)",
                )

            # ---- Weekend detection ----
            is_weekend = pred_date.weekday() >= 5
            day_of_week = pred_date.weekday()

            if is_weekend:
                st.warning(
                    "**Weekend Shift Detected** — Weekend shifts historically have "
                    "~50% overtime rate compared to ~15% on weekdays."
                )

            # ---- Compute features from employee's actual history ----
            history = None
            with st.spinner("Loading employee history..."):
                try:
                    history = get_employee_history(
                        emp["user_guid"], str(pred_date)
                    )
                except Exception as _hist_err:
                    st.error(f"Failed to load employee history: {_hist_err}")

            if history:
                st.markdown("### Auto-Computed Features (from real data)")
                f1, f2, f3 = st.columns(3)
                f1.metric("Previous Work Days", history["work_days"])
                f2.metric("Previous Overtime Days", history["overtime_days"])
                f3.metric(
                    "Previous OT Rate",
                    f"{history['overtime_rate']:.1%}",
                )

                # ---- Business rule alerts ----
                if history["overtime_rate"] > 0.5:
                    st.error(
                        "**High Overtime Employee** — This employee has "
                        f"historically worked overtime on {history['overtime_rate']:.0%} "
                        "of their shifts."
                    )
                elif history["overtime_rate"] > 0.25:
                    st.warning(
                        "**Moderate Overtime Employee** — This employee has a "
                        f"{history['overtime_rate']:.0%} historical overtime rate."
                    )

                st.divider()

                if st.button(
                    "Predict Overtime",
                    use_container_width=True,
                    type="primary",
                ):
                    features = {
                        "previous_overtime_days": history["overtime_days"],
                        "previous_work_days": history["work_days"],
                        "previous_overtime_rate": history["overtime_rate"],
                        "shift_number": int(shift),
                        "work_month": pred_date.month,
                        "work_day_of_week": day_of_week,
                        "work_day_of_month": pred_date.day,
                    }

                    with st.spinner("Requesting prediction from the model..."):
                        try:
                            result = predict(OVERTIME_ENDPOINT, features)

                            if result == 1:
                                description = "This employee is likely to work overtime."
                                overtime_pct, no_overtime_pct = 100, 0
                            else:
                                description = "This employee is not expected to work overtime."
                                overtime_pct, no_overtime_pct = 0, 100

                            save_result(
                                "Employee Overtime",
                                result,
                                f"{emp['user_guid'][:8]}: {description}",
                            )

                            show_result(
                                f"Overtime prediction for {emp['user_guid'][:8]}...",
                                result,
                                description,
                                f"Based on {history['work_days']} previous work days, "
                                f"{history['overtime_days']} overtime days "
                                f"({history['overtime_rate']:.1%} rate).",
                            )

                            # ---- Business rules summary ----
                            st.markdown("### Business Rules Analysis")
                            rules = []
                            if is_weekend:
                                rules.append(
                                    "Weekend shift: historically ~50% overtime probability"
                                )
                            else:
                                rules.append(
                                    "Weekday shift: historically ~15% overtime probability"
                                )

                            if history["overtime_rate"] > 0.5:
                                rules.append(
                                    f"High-OT employee: {history['overtime_rate']:.0%} historical rate"
                                )
                            elif history["overtime_rate"] > 0.25:
                                rules.append(
                                    f"Moderate-OT employee: {history['overtime_rate']:.0%} historical rate"
                                )
                            else:
                                rules.append(
                                    f"Low-OT employee: {history['overtime_rate']:.0%} historical rate"
                                )

                            if shift >= 8:
                                rules.append(
                                    f"Shift {shift}: higher shifts (8+) show 27-100% overtime rates"
                                )

                            for rule in rules:
                                st.markdown(f"- {rule}")

                            # ---- Pie chart ----
                            st.markdown("### Prediction Breakdown")
                            fig, ax = plt.subplots(figsize=(2.5, 2.5))
                            sizes = [max(overtime_pct, 0.5), max(no_overtime_pct, 0.5)]
                            labels = ["Overtime", "No Overtime"]
                            colors = ["#e74c3c", "#27ae60"]

                            wedges, texts, autotexts = ax.pie(
                                sizes,
                                labels=labels,
                                colors=colors,
                                autopct=lambda p: f"{int(round(p))}%",
                                startangle=90,
                                explode=(0.03, 0.03),
                                wedgeprops=dict(
                                    width=0.4, edgecolor="white", linewidth=1.5
                                ),
                                textprops={"fontsize": 9, "color": "#1e293b"},
                            )
                            for t in autotexts:
                                t.set_fontweight("bold")
                                t.set_fontsize(10)

                            center_label = (
                                "Overtime\nLikely"
                                if result == 1
                                else "No\nOvertime"
                            )
                            ax.text(
                                0,
                                0,
                                center_label,
                                ha="center",
                                va="center",
                                fontsize=11,
                                fontweight="bold",
                                color="#16345c",
                            )
                            fig.patch.set_alpha(0)
                            ax.set_aspect("equal")
                            col_l, col_c, col_r = st.columns([1, 2, 1])
                            with col_c:
                                st.pyplot(fig)
                            plt.close(fig)

                        except Exception as error:
                            st.error("Overtime prediction failed.")
                            st.exception(error)
            elif history is None:
                st.info(
                    "No historical data found for this employee before the selected date. "
                    "Try selecting a later date."
                )
        else:
            st.info(
                "Select an employee above to view their profile and predict overtime."
            )

# ---------- Vessel delay ----------
elif page == "Vessel Delay":
    st.markdown("""
    <div class="hero">
        <h1>🚢 Vessel Delay Prediction</h1>
        <p>Select a vessel to view its details and predict delay risk.</p>
    </div>
    """, unsafe_allow_html=True)

    vessel_labels = [r["l"] for r in VESSEL_RECORDS]

    selected = st.selectbox(
        "Select a vessel schedule",
        vessel_labels,
        index=None,
        placeholder="Search by vessel name, customer, or date...",
    )

    if selected:
        rec = VESSEL_LOOKUP[selected]
        stats = VESSEL_STATS.get(rec["n"], [0, 0, 0, 0])
        total_sch, late_count, delay_rate, avg_delay = stats[0], stats[1], stats[2], stats[3]

        st.markdown("### Vessel Details")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vessel", rec["n"])
        c2.metric("Customer", rec["c"])
        c3.metric("Arrival Date", rec["d"])
        c4.metric("Cargo Tonnage", f"{rec['t']:,.0f} MT")

        st.markdown("### Historical Performance")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total Schedules", total_sch)
        h2.metric("Late Arrivals", late_count)
        h3.metric("Historical Delay Rate", f"{delay_rate}%")
        h4.metric("Avg Delay Days", f"{avg_delay:.1f}")

        st.divider()

        if st.button("Predict Delay Risk", use_container_width=True, type="primary"):
            with st.spinner("Analyzing delay risk..."):
                try:
                    result = predict(VESSEL_ENDPOINT, rec["f"])

                    if result == 1:
                        risk_pct = max(delay_rate, 75.0)
                        description = "High delay risk - vessel predicted to arrive late"
                        risk_label = "HIGH RISK"
                        risk_color = "#e74c3c"
                        safe_color = "#f0f0f0"
                    else:
                        risk_pct = min(delay_rate, 15.0) if delay_rate > 0 else 5.0
                        description = "Low delay risk - no calendar-day delay predicted"
                        risk_label = "LOW RISK"
                        risk_color = "#27ae60"
                        safe_color = "#f0f0f0"

                    save_result("Vessel Delay", result, f"{rec['n']}: {description}")

                    show_result(
                        f"Delay prediction for {rec['n']}",
                        result,
                        description,
                        f"Historical delay rate: {delay_rate}% across {total_sch} schedules.",
                    )

                    st.markdown("### Delay Risk")
                    fig, ax = plt.subplots(figsize=(4, 4))
                    sizes = [max(risk_pct, 1), max(100 - risk_pct, 1)]
                    colors = [risk_color, safe_color]
                    wedges, _, autotexts = ax.pie(
                        sizes, colors=colors,
                        autopct=lambda p: f"{int(round(p))}%",
                        startangle=90,
                        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
                        textprops={"fontsize": 12, "color": "#1e293b"},
                    )
                    for t in autotexts:
                        t.set_fontweight("bold")
                    ax.text(0, 0, risk_label, ha="center", va="center",
                            fontsize=16, fontweight="bold", color=risk_color)
                    fig.patch.set_alpha(0)
                    ax.set_aspect("equal")
                    st.pyplot(fig)
                    plt.close(fig)

                except Exception as error:
                    st.error("Vessel prediction failed.")
                    st.exception(error)
    else:
        st.info("Select a vessel schedule above to view details and predict delay risk.")

    _unused_vessel_form = """
    ### (Legacy form - replaced by vessel selector above)
    with st.form("vessel_form"):
        st.markdown("### Arrival details")
        c1, c2, c3 = st.columns(3)

        with c1:
            year = st.selectbox("Arrival year", opts.get("arrival_year", []), index=_vi("arrival_year", vt.get("arrival_year")), placeholder="Select year")
            month = st.selectbox("Arrival month", list(range(1, 13)), index=vt.get("arrival_month"), placeholder="Select month")

        with c2:
            weekday = st.selectbox("Day of week (0=Mon, 6=Sun)", list(range(7)), index=vt.get("weekday"), placeholder="Select day")
            tonnage = st.selectbox("Cargo tonnage", opts.get("cargo_tonnage", []), index=_vi("cargo_tonnage", vt.get("cargo_tonnage")), placeholder="Select tonnage")

        with c3:
            st.info("All fields use dropdowns loaded from the training data.")

        st.markdown("### Vessel and business identifiers")
        c1, c2, c3 = st.columns(3)

        with c1:
            ship = st.selectbox("Ship ID", opts.get("ship_id", []), index=_vi("ship_id", vt.get("ship_id")), placeholder="Select ship")
            agent = st.selectbox("Agent ID", opts.get("agent_id", []), index=_vi("agent_id", vt.get("agent_id")), placeholder="Select agent")
            stevedore = st.selectbox("Stevedore ID", opts.get("stevedore_id", []), index=_vi("stevedore_id", vt.get("stevedore_id")), placeholder="Select stevedore")
            metro = st.selectbox("Metro company ID", opts.get("metro_co_id", []), index=_vi("metro_co_id", vt.get("metro_co_id")), placeholder="Select company")
            commodity = st.selectbox("Commodity summary ID", opts.get("commodity_summary_id", []), index=_vi("commodity_summary_id", vt.get("commodity_summary_id")), placeholder="Select commodity")

        with c2:
            customer = st.selectbox("Customer ID", opts.get("customer_id", []), index=_vi("customer_id", vt.get("customer_id")), placeholder="Select customer")
            port = st.selectbox("Port ID", opts.get("port_id", []), index=_vi("port_id", vt.get("port_id")), placeholder="Select port")
            berth = st.selectbox("Berth ID", opts.get("berth_id", []), index=_vi("berth_id", vt.get("berth_id")), placeholder="Select berth")
            pier = st.selectbox("Pier ID", opts.get("pier_id", []), index=_vi("pier_id", vt.get("pier_id")), placeholder="Select pier")
            terminal = st.selectbox("Terminal ID", opts.get("terminal_id", []), index=_vi("terminal_id", vt.get("terminal_id")), placeholder="Select terminal")

        with c3:
            discharge = st.selectbox("Discharge flag", ["Yes", "No"], index=vt.get("discharge"), placeholder="Select option")
            load = st.selectbox("Load flag", ["Yes", "No"], index=vt.get("load"), placeholder="Select option")
            units = st.selectbox("Units", opts.get("units", []), index=_vi("units", vt.get("units")), placeholder="Select units")

        submitted = st.form_submit_button(
            "Predict Vessel Delay",
            use_container_width=True,
        )

    if submitted:
        values = [
            year, month, weekday, tonnage,
            ship, agent, stevedore, metro, commodity, customer,
            port, berth, pier, terminal, discharge, load, units,
        ]

        if any(value is None for value in values):
            st.error("Please complete all fields.")
        else:
            blank = lambda v: "" if v == "(blank)" else v
            features = {
                "arrival_year": int(year),
                "arrival_month": int(month),
                "arrival_day_of_week": int(weekday),
                "cargo_tonnage": float(tonnage),
                "ship_id": blank(ship),
                "agent_id": blank(agent),
                "stevedore_id": blank(stevedore),
                "metro_co_id": blank(metro),
                "commodity_summary_id": blank(commodity),
                "customer_id": blank(customer),
                "port_id": blank(port),
                "berth_id": blank(berth),
                "pier_id": blank(pier),
                "terminal_id": blank(terminal),
                "discharge_flag": discharge,
                "load_flag": load,
                "units": blank(units),
            }

            with st.spinner("Requesting prediction from the model..."):
                try:
                    result = predict(VESSEL_ENDPOINT, features)

                    if result not in (0, 1):
                        description = f"Returned class {result}"
                    elif result == 1:
                        description = "Vessel predicted to arrive late"
                    else:
                        description = "No calendar-day delay predicted"

                    save_result("Vessel Delay", result, description)

                    show_result(
                        "Vessel prediction complete",
                        result,
                        description,
                        "This model predicts calendar-day lateness, "
                        "not the number of hours delayed. This is a "
                        "model prediction, not a guarantee.",
                    )

                except Exception as error:
                    st.error("Vessel prediction failed.")
                    st.exception(error)
    """

# ---------- Trends ----------
elif page == "Prediction Trends":
    st.markdown("""
    <div class="hero">
        <h1>📈 Prediction Trends</h1>
        <p>Review predictions submitted during the current app session.</p>
    </div>
    """, unsafe_allow_html=True)

    show_trends()

# ---------- Genie Assistant ----------
elif page == "Genie Assistant":
    st.markdown("""
    <div class="hero">
        <h1>🤖 Genie Assistant</h1>
        <p>Ask natural-language questions about your logistics data.</p>
    </div>
    """, unsafe_allow_html=True)

    SUGGESTED_QUESTIONS = [
        "Which vessels arrived late this year?",
        "Show top 10 customers by cargo tonnage",
        "How many overtime shifts happened each month?",
        "Which carriers have the best on-time rate?",
        "Show vessel count by terminal",
        "Average cargo tonnage by arrival month",
    ]

    if st.session_state.genie_messages:
        if st.button("New conversation", use_container_width=True):
            st.session_state.genie_messages = []
            st.session_state.genie_conversation_id = None
            st.session_state.genie_pending = None
            st.rerun()

    for message in st.session_state.genie_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(message["sql"], language="sql")
            if message.get("data") is not None:
                st.dataframe(message["data"], use_container_width=True)

    if not st.session_state.genie_messages and st.session_state.genie_pending is None:
        st.markdown("#### 💡 Try one of these questions")
        col1, col2 = st.columns(2)
        for idx, question in enumerate(SUGGESTED_QUESTIONS):
            with col1 if idx % 2 == 0 else col2:
                if st.button(question, key=f"suggest_{idx}", use_container_width=True):
                    st.session_state.genie_pending = question
                    st.rerun()

    prompt = None
    if st.session_state.genie_pending:
        prompt = st.session_state.genie_pending
        st.session_state.genie_pending = None

    chat_input = st.chat_input("Ask about your logistics data...")
    if chat_input:
        prompt = chat_input

    if prompt:
        st.session_state.genie_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask_genie(prompt)
                    response_text = result["text"].strip() or "Here are the results:"
                    st.markdown(response_text)
                    if result["sql"]:
                        with st.expander("Generated SQL"):
                            st.code(result["sql"], language="sql")
                    if result["data"] is not None:
                        st.dataframe(result["data"], use_container_width=True)

                    st.session_state.genie_messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "sql": result.get("sql"),
                        "data": result.get("data"),
                    })
                except Exception as e:
                    error_msg = f"Failed to get a response: {e}"
                    st.error(error_msg)
                    st.session_state.genie_messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })
