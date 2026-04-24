"""
SQLite data warehouse: dimensions and fact table for citizen requests.
"""
from __future__ import annotations

import os
import sqlite3
from typing import Optional

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "warehouse.db")


def get_connection(path: Optional[str] = None) -> sqlite3.Connection:
    return sqlite3.connect(path or DB_PATH)


def init_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS fact_requests;
        DROP TABLE IF EXISTS dim_department;
        DROP TABLE IF EXISTS dim_city;

        CREATE TABLE dim_department (
            department_id INTEGER PRIMARY KEY AUTOINCREMENT,
            department_name TEXT NOT NULL UNIQUE
        );

        CREATE TABLE dim_city (
            city_id INTEGER PRIMARY KEY AUTOINCREMENT,
            city_name TEXT NOT NULL UNIQUE
        );

        CREATE TABLE fact_requests (
            fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id INTEGER NOT NULL,
            department_id INTEGER NOT NULL REFERENCES dim_department(department_id),
            city_id INTEGER NOT NULL REFERENCES dim_city(city_id),
            issue_type TEXT,
            officer TEXT,
            request_date TEXT,
            assigned_date TEXT,
            resolved_date TEXT,
            resolution_time_days REAL,
            Status TEXT,
            delay_flag INTEGER
        );

        CREATE INDEX idx_fact_dept ON fact_requests(department_id);
        CREATE INDEX idx_fact_city ON fact_requests(city_id);
        CREATE INDEX idx_fact_request_date ON fact_requests(request_date);
        """
    )
    conn.commit()


def load_warehouse(processed_df: pd.DataFrame, db_path: Optional[str] = None) -> None:
    """
    Populate dims from distinct values, then load fact_requests with surrogate keys.
    """
    conn = get_connection(db_path)
    init_schema(conn)

    dept_df = (
        processed_df[["department"]]
        .drop_duplicates()
        .rename(columns={"department": "department_name"})
        .sort_values("department_name")
    )
    city_df = (
        processed_df[["city"]]
        .drop_duplicates()
        .rename(columns={"city": "city_name"})
        .sort_values("city_name")
    )

    dept_df.to_sql("dim_department", conn, if_exists="append", index=False)
    city_df.to_sql("dim_city", conn, if_exists="append", index=False)

    dept_map = pd.read_sql("SELECT department_id, department_name FROM dim_department", conn)
    city_map = pd.read_sql("SELECT city_id, city_name FROM dim_city", conn)

    f = processed_df.merge(
        dept_map, left_on="department", right_on="department_name", how="left"
    ).merge(city_map, left_on="city", right_on="city_name", how="left")

    resolved_str = f["resolved_date"].dt.strftime("%Y-%m-%d")
    resolved_str = resolved_str.where(f["resolved_date"].notna(), other=None)

    fact = pd.DataFrame(
        {
            "request_id": f["id"].astype(int),
            "department_id": f["department_id"].astype(int),
            "city_id": f["city_id"].astype(int),
            "issue_type": f["issue_type"],
            "officer": f["officer"],
            "request_date": f["request_date"].dt.strftime("%Y-%m-%d"),
            "assigned_date": f["assigned_date"].dt.strftime("%Y-%m-%d"),
            "resolved_date": resolved_str,
            "resolution_time_days": f["resolution_time"],
            "Status": f["status"],
            "delay_flag": f["delay_flag"],
        }
    )

    fact.to_sql("fact_requests", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()


def read_star_schema(db_path: Optional[str] = None) -> pd.DataFrame:
    """Denormalized query for analytics / dashboard."""
    conn = get_connection(db_path)
    q = """
        SELECT
            f.request_id AS id,
            d.department_name AS department,
            c.city_name AS city,
            f.issue_type,
            f.request_date,
            f.assigned_date,
            f.resolved_date,
            f.resolution_time_days AS resolution_time,
            f.Status AS status,
            f.delay_flag,
            f.officer
        FROM fact_requests f
        JOIN dim_department d ON f.department_id = d.department_id
        JOIN dim_city c ON f.city_id = c.city_id
    """
    df = pd.read_sql_query(q, conn)
    conn.close()
    for col in ("request_date", "assigned_date", "resolved_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df
