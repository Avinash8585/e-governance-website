"""
Simple classifier: predict request delay (1) vs on-time (0) from service attributes.
Trained only on rows with known outcome (resolved cases with delay_flag).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Must match ETL default so labels align with training definition
DELAY_THRESHOLD_DAYS = 14


@dataclass
class DelayModelBundle:
    pipeline: Pipeline
    feature_columns: List[str]
    categorical: List[str]
    delay_threshold_days: int


def _training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Use resolved requests with a known delay_flag."""
    m = df["delay_flag"].notna() & df["resolution_time"].notna()
    return df.loc[m].copy()


def train_delay_model(
    df: pd.DataFrame,
    delay_threshold_days: int = DELAY_THRESHOLD_DAYS,
    random_state: int = 42,
) -> DelayModelBundle:
    categorical = ["department", "city", "issue_type"]
    numeric = ["request_month"]

    tdf = _training_frame(df)
    if tdf.empty:
        raise ValueError("No rows with known delay_flag; run ETL and load warehouse first.")

    tdf["request_month"] = pd.to_datetime(tdf["request_date"]).dt.month.astype(float)

    X = tdf[categorical + numeric]
    y = tdf["delay_flag"].astype(int)

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )

    clf = LogisticRegression(
        max_iter=200,
        class_weight="balanced",
        random_state=random_state,
    )
    pipe = Pipeline([("prep", pre), ("clf", clf)])
    pipe.fit(X, y)

    return DelayModelBundle(
        pipeline=pipe,
        feature_columns=categorical + numeric,
        categorical=categorical,
        delay_threshold_days=delay_threshold_days,
    )


def predict_delay(
    bundle: DelayModelBundle,
    department: str,
    city: str,
    issue_type: str,
    request_date: Any,
) -> Dict[str, Any]:
    """Return label, probability of delay, and threshold used."""
    rd = pd.to_datetime(request_date)
    month = float(rd.month)
    X = pd.DataFrame(
        [{"department": department, "city": city, "issue_type": issue_type, "request_month": month}]
    )
    proba = bundle.pipeline.predict_proba(X)[0]
    # class order: sklearn puts classes in sorted order -> 0 then 1
    classes: np.ndarray = bundle.pipeline.named_steps["clf"].classes_
    idx_delay = int(np.where(classes == 1)[0][0])
    p_delay = float(proba[idx_delay])
    pred = int(p_delay >= 0.5)
    return {
        "predicted_delayed": bool(pred),
        "probability_delay": p_delay,
        "probability_on_time": float(1.0 - p_delay),
        "threshold_days": bundle.delay_threshold_days,
    }


def train_or_load(
    df: pd.DataFrame,
    delay_threshold_days: int = DELAY_THRESHOLD_DAYS,
) -> DelayModelBundle:
    return train_delay_model(df, delay_threshold_days=delay_threshold_days)
