"""
Streamlit dashboard: Unified Citizen Services Analytics (e-governance warehouse).
"""
from __future__ import annotations

import hashlib
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from db import load_warehouse, read_star_schema
from etl import run_etl
from model import DELAY_THRESHOLD_DAYS, predict_delay, train_or_load

# --- Page setup ---
st.set_page_config(
    page_title="Citizen Services Analytics",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-friendly palette (muted, government-style clarity)
ACCENT = "#1e3a5f"
ACCENT_LIGHT = "#3d5a80"
MUTED = "#6c757d"
CARD_BG = "#f8f9fc"

THRESHOLD = DELAY_THRESHOLD_DAYS


@st.cache_data(show_spinner=False)
def load_data(regenerate: bool, n_rows: int) -> pd.DataFrame:
    """
    Run ETL, load SQLite warehouse, return denormalized analytics frame.
    If regenerate, delete raw CSVs and DB so synthetic data is rebuilt.
    """
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "data")
    db_path = os.path.join(base, "warehouse.db")
    if regenerate:
        for p in [
            os.path.join(data_dir, "citizen_requests.csv"),
            os.path.join(data_dir, "department_processing.csv"),
            os.path.join(data_dir, ".batch_meta.txt"),
            db_path,
        ]:
            if os.path.isfile(p):
                os.remove(p)
    processed = run_etl(
        n_rows=n_rows,
        delay_threshold_days=THRESHOLD,
        force_regenerate_raw=regenerate,
    )
    load_warehouse(processed)
    return read_star_schema()


def _df_signature(df: pd.DataFrame) -> str:
    cols = ["id", "status", "delay_flag", "department", "city"]
    h = pd.util.hash_pandas_object(df[cols].sort_values("id"), index=False)
    return hashlib.sha256(h.values.tobytes()).hexdigest()


def trained_delay_model(df: pd.DataFrame):
    """Train once per dataframe signature (session-scoped)."""
    sig = _df_signature(df)
    if st.session_state.get("delay_model_sig") != sig:
        st.session_state.delay_model_sig = sig
        st.session_state.delay_model_bundle = train_or_load(df, delay_threshold_days=THRESHOLD)
    return st.session_state.delay_model_bundle


def kpi_card(label: str, value: str, help_text: str | None = None):
    with st.container():
        st.markdown(
            f"""
            <div style="
                background: {CARD_BG};
                border: 1px solid #e2e6ef;
                border-radius: 10px;
                padding: 1rem 1.25rem;
                margin-bottom: 0.5rem;
                border-left: 4px solid {ACCENT};
            ">
                <div style="color: {MUTED}; font-size: 0.85rem;">{label}</div>
                <div style="color: {ACCENT}; font-size: 1.6rem; font-weight: 600;">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if help_text:
            st.caption(help_text)


def main():
    st.markdown(f"<h1 style='color:{ACCENT}; margin-bottom:0.2rem;'>Unified Citizen Services</h1>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:{MUTED}; margin-top:0;'>Analytics over the SQLite warehouse "
        f"(delay = resolution &gt; {THRESHOLD} days)</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Data & filters")
        regenerate = st.checkbox("Regenerate sample data", value=False, help="Re-creates CSVs and rebuilds the warehouse.")
        n_rows = st.slider("Rows (raw requests)", min_value=500, max_value=800, value=650, step=10)
        if st.button("Reload data", type="primary"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    df = load_data(regenerate, n_rows)

    cities = sorted(df["city"].dropna().unique())
    depts = sorted(df["department"].dropna().unique())

    with st.sidebar:
        st.subheader("Slice")
        city_f = st.multiselect("City", cities, default=cities)
        dept_f = st.multiselect("Department", depts, default=depts)

    dff = df[df["city"].isin(city_f) & df["department"].isin(dept_f)].copy()

    total = len(dff)
    pending = int((dff["status"] == "Pending").sum())
    resolved_times = dff.loc[~dff["resolution_time"].isna(), "resolution_time"]
    avg_resolution = float(resolved_times.mean()) if len(resolved_times) else float("nan")

    row_kpi = st.columns(3)
    with row_kpi[0]:
        kpi_card("Total requests", f"{total:,}")
    with row_kpi[1]:
        kpi_card("Pending requests", f"{pending:,}", "Status is strictly ‘Pending’.")
    with row_kpi[2]:
        avg_txt = f"{avg_resolution:.1f} days" if pd.notna(avg_resolution) else "—"
        kpi_card("Avg. resolution time", avg_txt, "Among requests with a resolved date.")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Requests by department")
        if dff.empty:
            st.info("No rows for current filters.")
        else:
            dept_counts = dff.groupby("department", observed=False).size().reset_index(name="count")
            fig_bar = px.bar(
                dept_counts,
                x="department",
                y="count",
                color_discrete_sequence=[ACCENT_LIGHT],
            )
            fig_bar.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                xaxis_title="",
                yaxis_title="Count",
                margin=dict(t=40, b=80),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.subheader("Status distribution")
        if dff.empty:
            st.info("No rows for current filters.")
        else:
            status_counts = dff["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]
            fig_pie = px.pie(
                status_counts,
                names="status",
                values="count",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_pie.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(t=30, b=30))
            st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Requests over time")
    if dff.empty:
        st.info("No rows for current filters.")
    else:
        ts = dff.dropna(subset=["request_date"]).copy()
        ts["request_month"] = ts["request_date"].dt.to_period("M").dt.to_timestamp()
        line_df = ts.groupby("request_month", as_index=False).size()
        line_df.rename(columns={"size": "requests"}, inplace=True)
        fig_line = px.line(line_df, x="request_month", y="requests", markers=True)
        fig_line.update_traces(line_color=ACCENT, marker=dict(color=ACCENT_LIGHT))
        fig_line.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis_title="Month",
            yaxis_title="Requests",
            hovermode="x unified",
        )
        st.plotly_chart(fig_line, use_container_width=True)

    st.divider()
    st.subheader("Delay risk (logistic regression)")
    st.caption(
        "Trained on resolved requests with known labels. Inputs below score the chance "
        f"resolution would exceed **{THRESHOLD} days**."
    )

    bundle = trained_delay_model(df)

    mc1, mc2, mc3, mc4 = st.columns([1.2, 1.2, 1.2, 1])
    with mc1:
        pred_dept = st.selectbox("Department", depts, index=0)
    with mc2:
        pred_city = st.selectbox("City", cities, index=0)
    with mc3:
        pred_issue = st.selectbox("Issue type", sorted(df["issue_type"].unique()), index=0)
    with mc4:
        pred_date = st.date_input("Request date", value=pd.Timestamp.today().date())

    result = predict_delay(bundle, pred_dept, pred_city, pred_issue, pred_date)
    risk_pct = result["probability_delay"] * 100
    verdict = "Likely delayed" if result["predicted_delayed"] else "Likely on time"

    st.markdown(
        f"""
        <div style="
            background: {CARD_BG};
            border: 1px solid #e2e6ef;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-top: 0.5rem;
        ">
            <div style="color: {MUTED}; font-size: 0.9rem;">Prediction</div>
            <div style="color: {ACCENT}; font-size: 1.35rem; font-weight: 600;">{verdict}</div>
            <div style="color: {MUTED}; margin-top: 0.35rem;">
                Estimated chance of delay (&gt; {result['threshold_days']} days): <b>{risk_pct:.1f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
