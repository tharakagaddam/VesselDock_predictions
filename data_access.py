"""Live Unity Catalog access for the Logistic Analytics Streamlit app.

All analytics are computed in Databricks SQL; only aggregated or selected rows
are transferred to the app. Uses the Databricks App service-principal identity.
"""
import os
import time

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient

CATALOG = "logistics_app"
SCHEMA = "logistics"
DB = f"{CATALOG}.{SCHEMA}"
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID")


def _client():
    if not WAREHOUSE_ID:
        raise RuntimeError(
            "DATABRICKS_WAREHOUSE_ID is not configured. Attach a SQL Warehouse "
            "to this Databricks App using the resource key 'sql-warehouse'."
        )
    return WorkspaceClient()


def _statement_frame(sql: str) -> pd.DataFrame:
    """Execute SQL and return a pandas DataFrame, waiting for completion."""
    client = _client()
    response = client.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        statement=sql,
        wait_timeout="50s",
    )
    statement_id = response.statement_id
    state = getattr(getattr(response, "status", None), "state", None)
    state = getattr(state, "value", state)
    deadline = time.monotonic() + 90
    while state in ("PENDING", "RUNNING") and time.monotonic() < deadline:
        time.sleep(1)
        response = client.statement_execution.get_statement(statement_id)
        state = getattr(getattr(response, "status", None), "state", None)
        state = getattr(state, "value", state)
    if state != "SUCCEEDED":
        status = getattr(response, "status", None)
        error = getattr(status, "error", None)
        message = getattr(error, "message", None) or str(status)
        raise RuntimeError(f"Databricks SQL statement {state}: {message}")

    manifest = getattr(response, "manifest", None)
    schema = getattr(manifest, "schema", None)
    columns = [c.name for c in (getattr(schema, "columns", None) or [])]
    result = getattr(response, "result", None)
    rows = getattr(result, "data_array", None) or []
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=60, show_spinner=False)
def dashboard_vessel_frame() -> pd.DataFrame:
    # Deduplicate model features to one outcome per schedule, then group
    # vessel names case-insensitively with normalized internal whitespace.
    # ship_id is intentionally not used because it is sparsely populated.
    sql = f"""
    WITH model_by_schedule AS (
      SELECT vessel_schedule_guid,
             MAX(late_label) AS late_label,
             MAX(delay_days) AS delay_days
      FROM {DB}.vessel_delay_model_data
      GROUP BY vessel_schedule_guid
    ),
    schedule_base AS (
      SELECT
        s.vessel_schedule_guid,
        TRIM(s.name) AS vessel_name,
        LOWER(REGEXP_REPLACE(TRIM(s.name), '[[:space:]]+', ' ')) AS vessel_key,
        m.late_label,
        m.delay_days
      FROM {DB}.tbl_vessel_schedule s
      LEFT JOIN model_by_schedule m
        ON s.vessel_schedule_guid = m.vessel_schedule_guid
      WHERE COALESCE(s.delete_flag, 0) = 0
        AND s.name IS NOT NULL
        AND TRIM(s.name) <> ''
    ),
    name_variants AS (
      SELECT
        vessel_key,
        vessel_name,
        COUNT(DISTINCT vessel_schedule_guid) AS name_schedule_count,
        ROW_NUMBER() OVER (
          PARTITION BY vessel_key
          ORDER BY COUNT(DISTINCT vessel_schedule_guid) DESC,
                   LOWER(vessel_name), vessel_name
        ) AS name_rank
      FROM schedule_base
      GROUP BY vessel_key, vessel_name
    ),
    vessel_totals AS (
      SELECT
        vessel_key,
        COUNT(DISTINCT vessel_schedule_guid) AS schedules,
        COUNT(DISTINCT CASE WHEN late_label IS NOT NULL
                            THEN vessel_schedule_guid END) AS modelled_schedules,
        COUNT(DISTINCT CASE WHEN late_label = 1
                            THEN vessel_schedule_guid END) AS late,
        AVG(CASE WHEN late_label = 1
                 THEN CAST(delay_days AS DOUBLE) END) AS avg_delay
      FROM schedule_base
      GROUP BY vessel_key
    )
    SELECT
      names.vessel_name AS vessel,
      totals.schedules,
      totals.modelled_schedules,
      totals.late,
      CASE WHEN totals.modelled_schedules > 0
           THEN 100.0 * totals.late / totals.modelled_schedules
           ELSE 0 END AS delay_rate,
      totals.avg_delay
    FROM vessel_totals totals
    INNER JOIN name_variants names
      ON totals.vessel_key = names.vessel_key
     AND names.name_rank = 1
    """
    df = _statement_frame(sql)
    for col in ("schedules", "modelled_schedules", "late", "delay_rate", "avg_delay"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df

@st.cache_data(ttl=60, show_spinner=False)
def dashboard_employee_frame() -> pd.DataFrame:
    # Build overtime metrics from shift facts, then enrich with the employee
    # master for readable names. Keep the fact-table population authoritative.
    sql = f"""
    WITH employee_overtime AS (
      SELECT
        user_guid,
        COUNT(*) AS total_shifts,
        SUM(CASE WHEN overtime_label = 1 THEN 1 ELSE 0 END) AS overtime_shifts,
        CASE WHEN COUNT(*) > 0
             THEN 100.0 * SUM(CASE WHEN overtime_label = 1 THEN 1 ELSE 0 END) / COUNT(*)
             ELSE 0 END AS overtime_pct,
        CAST(MIN(work_date) AS STRING) AS first_date,
        CAST(MAX(work_date) AS STRING) AS last_date
      FROM {DB}.overtime_worker_shift
      WHERE user_guid IS NOT NULL
        AND TRIM(user_guid) <> ''
      GROUP BY user_guid
    ),
    employee_names AS (
      SELECT
        user_guid,
        MAX(NULLIF(TRIM(CONCAT(first_name, ' ', last_name)), '')) AS employee
      FROM {DB}.tbl_user_info
      WHERE user_guid IS NOT NULL
      GROUP BY user_guid
    )
    SELECT
      o.user_guid,
      COALESCE(n.employee, o.user_guid) AS employee,
      o.total_shifts,
      o.overtime_shifts,
      o.overtime_pct,
      o.first_date,
      o.last_date
    FROM employee_overtime o
    LEFT JOIN employee_names n
      ON o.user_guid = n.user_guid
    """
    df = _statement_frame(sql)
    for col in ("total_shifts", "overtime_shifts", "overtime_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


@st.cache_data(ttl=60, show_spinner=False)
def employee_history(user_guid: str, before_date: str):
    # A day is counted once even if an employee has multiple shifts that day.
    safe_guid = user_guid.replace("'", "''")
    sql = f"""
    SELECT
      COUNT(DISTINCT work_date) AS work_days,
      COUNT(DISTINCT CASE WHEN overtime_label = 1 THEN work_date END) AS overtime_days
    FROM {DB}.overtime_worker_shift
    WHERE user_guid = '{safe_guid}'
      AND work_date < DATE '{before_date}'
    """
    df = _statement_frame(sql)
    if df.empty:
        return None
    work_days = int(df.iloc[0]["work_days"] or 0)
    overtime_days = int(df.iloc[0]["overtime_days"] or 0)
    if not work_days:
        return None
    return {
        "work_days": work_days,
        "overtime_days": overtime_days,
        "overtime_rate": round(overtime_days / work_days, 4),
    }


@st.cache_data(ttl=60, show_spinner=False)
def vessel_schedule_frame() -> pd.DataFrame:
    # Keep one model feature row per schedule. Feature columns are returned
    # separately from the schedule's identifying and target columns.
    sql = f"""
    WITH model_rows AS (
      SELECT *,
             ROW_NUMBER() OVER (
               PARTITION BY vessel_schedule_guid
               ORDER BY arrival_year DESC, arrival_month DESC, arrival_day_of_week DESC
             ) AS rn
      FROM {DB}.vessel_delay_model_data
    )
    SELECT
      s.vessel_schedule_guid,
      s.name AS vessel,
      s.customer_name,
      CAST(s.arrival_date AS STRING) AS scheduled_arrival,
      s.cargo_tonnage,
      s.units,
      s.ship_id,
      m.arrival_year, m.arrival_month, m.arrival_day_of_week,
      m.agent_id, m.stevedore_id, m.metro_co_id, m.commodity_summary_id,
      m.customer_id, m.port_id, m.berth_id, m.pier_id, m.terminal_id,
      m.discharge_flag, m.load_flag, m.cargo_tonnage AS model_cargo_tonnage,
      m.units AS model_units,
      m.late_label, m.delay_days
    FROM {DB}.tbl_vessel_schedule s
    INNER JOIN model_rows m
      ON s.vessel_schedule_guid = m.vessel_schedule_guid AND m.rn = 1
    WHERE COALESCE(s.delete_flag, 0) = 0
    ORDER BY s.arrival_date DESC
    """
    return _statement_frame(sql)


@st.cache_data(ttl=60, show_spinner=False)
def overtime_prediction_frame() -> pd.DataFrame:
    sql = f"""
    SELECT
      r.user_guid,
      COALESCE(NULLIF(TRIM(CONCAT(u.first_name, ' ', u.last_name)), ''), r.user_guid) AS employee,
      CAST(r.work_date AS STRING) AS work_date,
      r.shift_number,
      r.overtime_label AS actual_overtime,
      r.predicted_overtime,
      r.prediction_result
    FROM {DB}.overtime_prediction_results r
    LEFT JOIN {DB}.tbl_user_info u ON r.user_guid = u.user_guid
    ORDER BY r.work_date DESC, r.shift_number
    """
    return _statement_frame(sql)
