"""
ETL pipeline: generate synthetic e-governance data, clean, enrich with resolution metrics.
"""
from __future__ import annotations

import os
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DEPARTMENTS = [
    "Revenue",
    "Municipal Services",
    "Public Works",
    "Health & Sanitation",
    "Education",
    "Social Welfare",
    "Transport",
]

CITIES = [
    "Northgate",
    "Riverside",
    "Lakeside",
    "Hillview",
    "Central District",
    "Harbor Bay",
    "Greenfield",
]

ISSUE_TYPES = [
    "Certificate",
    "Permit",
    "Complaint",
    "Information",
    "Subsidy Application",
    "License Renewal",
]

OFFICERS = [
    "A. Kumar",
    "S. Patel",
    "R. Singh",
    "M. Das",
    "L. Iyer",
    "J. Nair",
    "V. Reddy",
]

STATUSES = ["Pending", "In Progress", "Resolved", "Closed"]


def _random_date(rng: np.random.Generator, start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=int(rng.integers(0, max(delta, 1) + 1)))


def generate_citizen_requests(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = date(2023, 1, 1)
    end = date(2025, 12, 31)
    for i in range(1, n + 1):
        dept = rng.choice(DEPARTMENTS)
        city = rng.choice(CITIES)
        issue = rng.choice(ISSUE_TYPES)
        req = _random_date(rng, start, end)
        # Heavier tail toward Resolved/Closed for realism
        status = rng.choice(STATUSES, p=[0.12, 0.18, 0.38, 0.32])
        rows.append(
            {
                "id": i,
                "department": dept,
                "city": city,
                "issue_type": issue,
                "request_date": req.isoformat(),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def generate_department_processing(requests: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    One row per request id. Dates align with request_date; some rows have missing
    resolved_date when status is still open (for realism and cleaning practice).
    """
    rng = np.random.default_rng(seed + 1)
    rows = []
    for _, r in requests.iterrows():
        rid = int(r["id"])
        req_day = date.fromisoformat(str(r["request_date"]))
        # Assigned within 0–5 days of request
        assigned = req_day + timedelta(days=int(rng.integers(0, 6)))
        status = str(r["status"])
        officer = rng.choice(OFFICERS)

        if status in ("Resolved", "Closed"):
            # Resolution 1–40 days after assigned (some long tail)
            res_days = int(rng.integers(1, 41))
            if rng.random() < 0.08:
                res_days += int(rng.integers(5, 25))  # delays
            resolved = assigned + timedelta(days=res_days)
            resolved_str = resolved.isoformat()
        elif status == "In Progress":
            # Sometimes resolved missing (still in progress)
            if rng.random() < 0.65:
                res_days = int(rng.integers(1, 21))
                resolved = assigned + timedelta(days=res_days)
                resolved_str = resolved.isoformat()
            else:
                resolved_str = np.nan
        else:  # Pending
            if rng.random() < 0.15:
                res_days = int(rng.integers(3, 15))
                resolved_str = (assigned + timedelta(days=res_days)).isoformat()
            else:
                resolved_str = np.nan

        # Inject occasional missing assigned_date for cleaning demo
        assigned_str = assigned.isoformat()
        if rng.random() < 0.02:
            assigned_str = np.nan

        rows.append(
            {
                "id": rid,
                "assigned_date": assigned_str,
                "resolved_date": resolved_str,
                "officer": officer if rng.random() > 0.03 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def ensure_raw_csvs(
    n_rows: int = 650,
    seed: int = 42,
    force: bool = False,
) -> tuple[str, str]:
    os.makedirs(DATA_DIR, exist_ok=True)
    path_req = os.path.join(DATA_DIR, "citizen_requests.csv")
    path_proc = os.path.join(DATA_DIR, "department_processing.csv")
    meta_path = os.path.join(DATA_DIR, ".batch_meta.txt")
    stale = force
    if not stale and os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                if int(fh.read().strip()) != n_rows:
                    stale = True
        except (OSError, ValueError):
            stale = True
    if stale or not os.path.isfile(path_req) or not os.path.isfile(path_proc):
        req = generate_citizen_requests(n_rows, seed=seed)
        proc = generate_department_processing(req, seed=seed)
        req.to_csv(path_req, index=False)
        proc.to_csv(path_proc, index=False)
        with open(meta_path, "w", encoding="utf-8") as fh:
            fh.write(str(n_rows))
    return path_req, path_proc


def clean_and_enrich(
    requests: pd.DataFrame,
    processing: pd.DataFrame,
    delay_threshold_days: int = 14,
) -> pd.DataFrame:
    """
    Merge, impute missing values, compute resolution_time (days) and delay_flag.
    """
    df = requests.merge(processing, on="id", how="left", suffixes=("", "_proc"))

    # Normalize dates
    for col in ("request_date", "assigned_date", "resolved_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Missing assigned_date: approximate from request_date
    mask_na_assign = df["assigned_date"].isna()
    df.loc[mask_na_assign, "assigned_date"] = df.loc[mask_na_assign, "request_date"]

    # Officer: fill unknown
    df["officer"] = df["officer"].fillna("Unassigned")

    # If resolved missing but status is terminal, coarsely impute from median delta (simple)
    term_mask = df["status"].isin(["Resolved", "Closed"]) & df["resolved_date"].isna()
    if term_mask.any():
        med = (df["resolved_date"] - df["assigned_date"]).dt.days.dropna().median()
        med = float(med) if pd.notna(med) else 7.0
        df.loc[term_mask, "resolved_date"] = df.loc[term_mask, "assigned_date"] + pd.to_timedelta(
            med, unit="D"
        )

    df["resolution_time"] = (df["resolved_date"] - df["assigned_date"]).dt.days
    # Rows still without resolution
    df.loc[df["resolved_date"].isna(), "resolution_time"] = np.nan

    # delay_flag: 1 if resolved and over threshold; 0 if resolved within threshold;
    # NaN if not resolved (ML training typically uses resolved rows only)
    df["delay_flag"] = np.where(
        df["resolution_time"].notna(),
        (df["resolution_time"] > delay_threshold_days).astype(int),
        np.nan,
    )

    return df


def run_etl(
    n_rows: int = 650,
    delay_threshold_days: int = 14,
    seed: int = 42,
    force_regenerate_raw: bool = False,
) -> pd.DataFrame:
    path_req, path_proc = ensure_raw_csvs(
        n_rows=n_rows, seed=seed, force=force_regenerate_raw
    )
    requests = pd.read_csv(path_req)
    processing = pd.read_csv(path_proc)
    return clean_and_enrich(requests, processing, delay_threshold_days=delay_threshold_days)


if __name__ == "__main__":
    out = run_etl()
    print(out.head())
    print(out["delay_flag"].value_counts(dropna=True))
