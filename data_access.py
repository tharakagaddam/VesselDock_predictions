"""Live Unity Catalog access for the Logistic Analytics Streamlit app.

All analytics are computed in Databricks SQL; only aggregated or selected rows
are transferred to the app. Uses the Databricks App service-principal identity.
"""
import os
import time

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient

CATALOG = "logistic_app"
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
        on_wait_timeout="CONTINUE",
        format="JSON_ARRAY",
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
    # Collapse the model dataset to one record per schedule before joining so
    # repeated feature rows cannot inflate schedule counts.
    sql = f"""
    WITH model_by_schedule AS (
      SELECT vessel_schedule_guid,
             MAX(late_label) AS late_label,
             MAX(delay_days) AS delay_days
      FROM {DB}.vessel_delay_model_data
      GROUP BY vessel_schedule_guid
    )
    SELECT
      COALESCE(NULLIF(TRIM(s.name), ''), CONCAT('Vessel ', CAST(s.ship_id AS STRING))) AS vessel,
      COUNT(DISTINCT s.vessel_schedule_guid) AS schedules,
      COUNT(DISTINCT CASE WHEN m.late_label IS NOT NULL
                          THEN s.vessel_schedule_guid END) AS modelled_schedules,
      COUNT(DISTINCT CASE WHEN m.late_label = 1
                          THEN s.vessel_schedule_guid END) AS late,
      CASE WHEN COUNT(DISTINCT CASE WHEN m.late_label IS NOT NULL
                                    THEN s.vessel_schedule_guid END) > 0
           THEN 100.0 * COUNT(DISTINCT CASE WHEN m.late_label = 1
                                            THEN s.vessel_schedule_guid END)
                / COUNT(DISTINCT CASE WHEN m.late_label IS NOT NULL
                                      THEN s.vessel_schedule_guid END)
           ELSE 0 END AS delay_rate,
      AVG(CASE WHEN m.late_label = 1 THEN CAST(m.delay_days AS DOUBLE) END) AS avg_delay
    FROM {DB}.tbl_vessel_schedule s
    LEFT JOIN model_by_schedule m
      ON s.vessel_schedule_guid = m.vessel_schedule_guid
    WHERE COALESCE(s.delete_flag, 0) = 0
    GROUP BY COALESCE(NULLIF(TRIM(s.name), ''), CONCAT('Vessel ', CAST(s.ship_id AS STRING)))
    """
    df = _statement_frame(sql)
    for col in ("schedules", "modelled_schedules", "late", "delay_rate", "avg_delay"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


@st.cache_data(ttl=60, show_spinner=False)
def dashboard_employee_frame() -> pd.DataFrame:
    sql = f"""
    WITH employee_shift AS (
      SELECT user_guid,
             COUNT(*) AS total_shifts,
             SUM(CASE WHEN overtime_label = 1 THEN 1 ELSE 0 END) AS overtime_shifts,
             MIN(work_date) AS first_date,
             MAX(work_date) AS last_date
      FROM {DB}.overtime_worker_shift
      GROUP BY user_guid
    )
    SELECT
      e.user_guid,
      COALESCE(NULLIF(TRIM(CONCAT(e.first_name, ' ', e.last_name)), ''), e.user_guid) AS employee,
      COALESCE(e.is_activate, 0) AS is_active,
      x.total_shifts,
      x.overtime_shifts,
      CASE WHEN x.total_shifts > 0
           THEN 100.0 * x.overtime_shifts / x.total_shifts ELSE 0 END AS overtime_pct,
      CAST(x.first_date AS STRING) AS first_date,
      CAST(x.last_date AS STRING) AS last_date
    FROM employee_shift x
    LEFT JOIN {DB}.tbl_user_info e ON x.user_guid = e.user_guid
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
