"""
Streamlit app for analyzing account ownership changes before vs. after optimization.

Run:
    streamlit run account_ownership_streamlit_app.py

The app expects a CSV with these columns:
    Account Id
    Division
    District
    Account Owner_before_optimization
    Account_Owner_after_optimization

Optional but supported:
    Territory Info Name

Design notes:
- Analyses are done at unique Account Id level.
- If duplicate Account Id rows exist, the app keeps the first row for calculations and shows duplicates in a separate tab for review.
- Results are displayed on screen; no CSV files are written automatically.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import streamlit as st


ACCOUNT_ID_COL = "Account Id"
DIVISION_COL = "Division"
DISTRICT_COL = "District"
TERRITORY_COL = "Territory Info Name"
OWNER_BEFORE_COL = "Account Owner_before_optimization"
OWNER_AFTER_COL = "Account_Owner_after_optimization"

REQUIRED_COLUMNS = [
    ACCOUNT_ID_COL,
    DIVISION_COL,
    DISTRICT_COL,
    OWNER_BEFORE_COL,
    OWNER_AFTER_COL,
]

TEXT_COLUMNS = [
    ACCOUNT_ID_COL,
    DIVISION_COL,
    DISTRICT_COL,
    TERRITORY_COL,
    OWNER_BEFORE_COL,
    OWNER_AFTER_COL,
]


# -----------------------------
# Display helpers
# -----------------------------

def show_dataframe(df: pd.DataFrame, *, height: int = 420) -> None:
    """Display a dataframe using current Streamlit width API when available."""
    try:
        st.dataframe(df, width="stretch", height=height)
    except TypeError:
        st.dataframe(df, use_container_width=True, height=height)


def pct_format_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy where percentage columns are rendered as human-readable strings."""
    display_df = df.copy()
    for col in display_df.columns:
        if col.startswith("%"):
            display_df[col] = pd.to_numeric(display_df[col], errors="coerce").map(
                lambda x: "" if pd.isna(x) else f"{x * 100:.2f}%"
            )
    return display_df


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------
# Loading and validation helpers
# -----------------------------

def normalize_text_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Trim spaces and convert missing values to blank strings for selected text columns."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    """Raise a helpful error if required input columns are missing."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + "\n\nAvailable columns: "
            + ", ".join(df.columns)
        )


@st.cache_data(show_spinner=False)
def load_input_csv(uploaded_file) -> pd.DataFrame:
    """Load and lightly clean the input CSV."""
    df = pd.read_csv(uploaded_file)
    validate_required_columns(df)

    df = normalize_text_columns(df, TEXT_COLUMNS)

    # Remove rows without Account Id, since Account Id is the unique account key.
    df = df[df[ACCOUNT_ID_COL] != ""].copy()
    return df


def prepare_account_level_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return one row per unique Account Id, plus duplicate rows for review.

    The business definition says Account Id uniquely identifies an account. Therefore, the
    analysis should not count duplicate Account Id rows multiple times. If duplicates are present,
    they are shown in a review table in the app.
    """
    duplicate_rows = df[df.duplicated(ACCOUNT_ID_COL, keep=False)].copy()
    account_df = df.drop_duplicates(subset=[ACCOUNT_ID_COL], keep="first").copy()
    return account_df, duplicate_rows


# -----------------------------
# Analysis functions
# -----------------------------

def get_rep_home_lookup(account_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a best-effort lookup of rep -> division/district.

    A rep may appear in multiple districts in real data. This chooses the most frequent
    division/district combination for display purposes.
    """
    before = account_df[[OWNER_BEFORE_COL, DIVISION_COL, DISTRICT_COL]].rename(
        columns={OWNER_BEFORE_COL: "Account Owner"}
    )
    after = account_df[[OWNER_AFTER_COL, DIVISION_COL, DISTRICT_COL]].rename(
        columns={OWNER_AFTER_COL: "Account Owner"}
    )
    lookup_source = pd.concat([before, after], ignore_index=True)
    lookup_source = lookup_source[lookup_source["Account Owner"] != ""]

    if lookup_source.empty:
        return pd.DataFrame(columns=["Account Owner", DIVISION_COL, DISTRICT_COL])

    ranked = (
        lookup_source.groupby(["Account Owner", DIVISION_COL, DISTRICT_COL], dropna=False)
        .size()
        .reset_index(name="Rows")
        .sort_values(["Account Owner", "Rows"], ascending=[True, False])
    )

    return ranked.drop_duplicates("Account Owner")[["Account Owner", DIVISION_COL, DISTRICT_COL]]


def analyze_rep_account_churn(account_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze account ownership churn for each sales rep.

    Definitions:
    - Previous Count: unique accounts owned before optimization.
    - New Count: unique accounts owned after optimization.
    - Retained Count: accounts owned by the same rep before and after optimization.
    - Accounts Lost: accounts previously owned by the rep but no longer owned by that rep.
    - Accounts Gained: accounts newly owned by the rep after optimization.
    - Total Churn: Accounts Lost + Accounts Gained.
    """
    before_sets = (
        account_df[account_df[OWNER_BEFORE_COL] != ""]
        .groupby(OWNER_BEFORE_COL)[ACCOUNT_ID_COL]
        .apply(lambda s: set(s.dropna().astype(str)))
        .to_dict()
    )
    after_sets = (
        account_df[account_df[OWNER_AFTER_COL] != ""]
        .groupby(OWNER_AFTER_COL)[ACCOUNT_ID_COL]
        .apply(lambda s: set(s.dropna().astype(str)))
        .to_dict()
    )

    all_reps = sorted(set(before_sets) | set(after_sets))
    rows = []

    for rep in all_reps:
        before_accounts = before_sets.get(rep, set())
        after_accounts = after_sets.get(rep, set())
        retained = before_accounts & after_accounts
        lost = before_accounts - after_accounts
        gained = after_accounts - before_accounts

        previous_count = len(before_accounts)
        new_count = len(after_accounts)
        retained_count = len(retained)
        lost_count = len(lost)
        gained_count = len(gained)

        rows.append(
            {
                "Account Owner": rep,
                "Previous Count": previous_count,
                "New Count": new_count,
                "Net Count Change": new_count - previous_count,
                "% Net Count Change": (new_count - previous_count) / previous_count if previous_count else None,
                "Retained Count": retained_count,
                "Accounts Lost": lost_count,
                "Accounts Gained": gained_count,
                "Total Churn": lost_count + gained_count,
                "% Retained From Previous": retained_count / previous_count if previous_count else None,
                "% Lost From Previous": lost_count / previous_count if previous_count else None,
                "% New Accounts Gained": gained_count / new_count if new_count else None,
            }
        )

    result = pd.DataFrame(rows)
    lookup = get_rep_home_lookup(account_df)
    result = result.merge(lookup, on="Account Owner", how="left")

    cols = ["Account Owner", DIVISION_COL, DISTRICT_COL] + [
        c for c in result.columns if c not in {"Account Owner", DIVISION_COL, DISTRICT_COL}
    ]
    result = result[cols]

    return result.sort_values([DIVISION_COL, DISTRICT_COL, "Account Owner"], na_position="last")


def analyze_district_owner_changes(account_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze ownership changes individually within each district.

    For each district, this answers:
    "Within this district, how many accounts have a different owner after optimization?"
    """
    work = account_df.copy()
    work["Owner Changed"] = work[OWNER_BEFORE_COL] != work[OWNER_AFTER_COL]

    grouped = work.groupby([DIVISION_COL, DISTRICT_COL], dropna=False)

    result = grouped.agg(
        **{
            "Total Accounts": (ACCOUNT_ID_COL, "nunique"),
            "Changed Owner Accounts": ("Owner Changed", "sum"),
            "Unchanged Owner Accounts": ("Owner Changed", lambda s: int((~s).sum())),
            "Before Owner Count": (OWNER_BEFORE_COL, lambda s: s[s != ""].nunique()),
            "After Owner Count": (OWNER_AFTER_COL, lambda s: s[s != ""].nunique()),
        }
    ).reset_index()

    result["% Accounts Changed Owner"] = result["Changed Owner Accounts"] / result["Total Accounts"]
    result["% Accounts Unchanged Owner"] = result["Unchanged Owner Accounts"] / result["Total Accounts"]
    result["Owner Count Change"] = result["After Owner Count"] - result["Before Owner Count"]
    result["% Owner Count Change"] = result["Owner Count Change"] / result["Before Owner Count"].replace({0: pd.NA})

    return result.sort_values([DIVISION_COL, DISTRICT_COL])


def analyze_district_owner_pair_changes(account_df: pd.DataFrame) -> pd.DataFrame:
    """Supporting detail: movement from before-owner to after-owner within each district."""
    work = account_df.copy()
    work["Owner Changed"] = work[OWNER_BEFORE_COL] != work[OWNER_AFTER_COL]

    result = (
        work.groupby(
            [DIVISION_COL, DISTRICT_COL, OWNER_BEFORE_COL, OWNER_AFTER_COL, "Owner Changed"],
            dropna=False,
        )[ACCOUNT_ID_COL]
        .nunique()
        .reset_index(name="Account Count")
        .rename(
            columns={
                OWNER_BEFORE_COL: "Before Owner",
                OWNER_AFTER_COL: "After Owner",
            }
        )
        .sort_values(
            [DIVISION_COL, DISTRICT_COL, "Owner Changed", "Account Count"],
            ascending=[True, True, False, False],
        )
    )

    return result


def analyze_national_owner_changes(account_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze ownership change for the whole dataset."""
    work = account_df.copy()
    work["Owner Changed"] = work[OWNER_BEFORE_COL] != work[OWNER_AFTER_COL]

    total_accounts = work[ACCOUNT_ID_COL].nunique()
    changed_accounts = int(work["Owner Changed"].sum())
    unchanged_accounts = int((~work["Owner Changed"]).sum())
    before_owner_count = work.loc[work[OWNER_BEFORE_COL] != "", OWNER_BEFORE_COL].nunique()
    after_owner_count = work.loc[work[OWNER_AFTER_COL] != "", OWNER_AFTER_COL].nunique()

    return pd.DataFrame(
        [
            {
                "Level": "National",
                "Total Accounts": total_accounts,
                "Changed Owner Accounts": changed_accounts,
                "Unchanged Owner Accounts": unchanged_accounts,
                "% Accounts Changed Owner": changed_accounts / total_accounts if total_accounts else None,
                "% Accounts Unchanged Owner": unchanged_accounts / total_accounts if total_accounts else None,
                "Before Owner Count": before_owner_count,
                "After Owner Count": after_owner_count,
                "Owner Count Change": after_owner_count - before_owner_count,
                "% Owner Count Change": (after_owner_count - before_owner_count) / before_owner_count if before_owner_count else None,
            }
        ]
    )


@st.cache_data(show_spinner=False)
def run_all_analyses(df: pd.DataFrame):
    account_df, duplicate_rows = prepare_account_level_data(df)
    rep_summary = analyze_rep_account_churn(account_df)
    district_summary = analyze_district_owner_changes(account_df)
    district_pair_detail = analyze_district_owner_pair_changes(account_df)
    national_summary = analyze_national_owner_changes(account_df)
    return account_df, duplicate_rows, rep_summary, district_summary, district_pair_detail, national_summary


# -----------------------------
# Chart functions
# -----------------------------

def create_bar_chart(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    *,
    percent_axis: bool = False,
    top_n: int | None = None,
    sort_desc: bool = True,
):
    """Create a vertical bar chart with category on X axis and selected metric on Y axis."""
    chart_df = df[[category_col, value_col]].copy()
    chart_df = chart_df.dropna(subset=[category_col, value_col])
    chart_df[category_col] = chart_df[category_col].astype(str)
    chart_df[value_col] = pd.to_numeric(chart_df[value_col], errors="coerce")
    chart_df = chart_df.dropna(subset=[value_col])

    if chart_df.empty:
        return None

    chart_df = chart_df.sort_values(value_col, ascending=not sort_desc)
    if top_n is not None and top_n > 0:
        chart_df = chart_df.head(top_n)

    width = min(max(10, len(chart_df) * 0.45), 30)
    height = 7

    fig, ax = plt.subplots(figsize=(width, height))
    ax.bar(chart_df[category_col], chart_df[value_col])
    ax.set_title(title)
    ax.set_xlabel(category_col)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=75)

    if percent_axis:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))

    fig.tight_layout()
    return fig


def create_owner_charts(rep_summary: pd.DataFrame, top_n: int):
    absolute_fig = create_bar_chart(
        rep_summary,
        category_col="Account Owner",
        value_col="Accounts Lost",
        title="Owner-Level Absolute Ownership Change: Accounts Lost",
        ylabel="Accounts Lost",
        percent_axis=False,
        top_n=top_n,
    )
    percent_fig = create_bar_chart(
        rep_summary,
        category_col="Account Owner",
        value_col="% Lost From Previous",
        title="Owner-Level % Ownership Change: % Lost From Previous",
        ylabel="% Lost From Previous",
        percent_axis=True,
        top_n=top_n,
    )
    return absolute_fig, percent_fig


def create_district_charts(district_summary: pd.DataFrame, top_n: int):
    district_chart_df = district_summary.copy()
    district_chart_df["District Label"] = (
        district_chart_df[DIVISION_COL].astype(str) + " / " + district_chart_df[DISTRICT_COL].astype(str)
    )

    absolute_fig = create_bar_chart(
        district_chart_df,
        category_col="District Label",
        value_col="Changed Owner Accounts",
        title="District-Level Absolute Ownership Change",
        ylabel="Changed Owner Accounts",
        percent_axis=False,
        top_n=top_n,
    )
    percent_fig = create_bar_chart(
        district_chart_df,
        category_col="District Label",
        value_col="% Accounts Changed Owner",
        title="District-Level % Ownership Change",
        ylabel="% Accounts Changed Owner",
        percent_axis=True,
        top_n=top_n,
    )
    return absolute_fig, percent_fig


def create_national_charts(national_summary: pd.DataFrame):
    absolute_fig = create_bar_chart(
        national_summary,
        category_col="Level",
        value_col="Changed Owner Accounts",
        title="National Absolute Ownership Change",
        ylabel="Changed Owner Accounts",
        percent_axis=False,
        top_n=None,
    )
    percent_fig = create_bar_chart(
        national_summary,
        category_col="Level",
        value_col="% Accounts Changed Owner",
        title="National % Ownership Change",
        ylabel="% Accounts Changed Owner",
        percent_axis=True,
        top_n=None,
    )
    return absolute_fig, percent_fig


def show_two_charts(fig1, fig2, title1: str, title2: str) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(title1)
        if fig1 is None:
            st.info("No data available for this chart.")
        else:
            st.pyplot(fig1)
    with col2:
        st.subheader(title2)
        if fig2 is None:
            st.info("No data available for this chart.")
        else:
            st.pyplot(fig2)


# -----------------------------
# Streamlit app
# -----------------------------

def main() -> None:
    st.set_page_config(page_title="Account Ownership Change Analysis", layout="wide")

    st.title("Account Ownership Change Analysis")
    st.caption("Analyze before-vs-after account ownership changes at owner, district, and national levels.")

    with st.sidebar:
        st.header("Input")
        uploaded_file = st.file_uploader("Upload GA output CSV", type=["csv"])
        st.divider()
        st.header("Chart Settings")
        chart_top_n = st.slider("Top N records to show in owner/district charts", min_value=5, max_value=200, value=100, step=5)
        st.caption("National charts always show one record.")

    if uploaded_file is None:
        st.info("Upload a CSV file to start the analysis.")
        st.code(
            "Required columns:\n"
            "Account Id\n"
            "Division\n"
            "District\n"
            "Account Owner_before_optimization\n"
            "Account_Owner_after_optimization",
            language="text",
        )
        return

    try:
        df = load_input_csv(uploaded_file)
    except Exception as exc:
        st.error(str(exc))
        return

    account_df, duplicate_rows, rep_summary, district_summary, district_pair_detail, national_summary = run_all_analyses(df)

    st.subheader("Dataset Overview")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Input Rows", f"{len(df):,}")
    metric_cols[1].metric("Unique Accounts Used", f"{len(account_df):,}")
    metric_cols[2].metric("Duplicate Account Rows", f"{len(duplicate_rows):,}")
    metric_cols[3].metric("Before Owners", f"{int(national_summary.loc[0, 'Before Owner Count']):,}")
    metric_cols[4].metric("After Owners", f"{int(national_summary.loc[0, 'After Owner Count']):,}")

    if not duplicate_rows.empty:
        st.warning(
            "Duplicate Account Id rows were found. The analysis uses the first row per Account Id. "
            "Review the duplicates tab to confirm this is acceptable."
        )

    tabs = st.tabs([
        "National",
        "Owner Level",
        "District Level",
        "Owner Movement Detail",
        "Duplicates Review",
        "Raw Unique Accounts",
    ])

    with tabs[0]:
        st.header("National Summary")
        show_dataframe(pct_format_df(national_summary), height=120)
        st.download_button(
            "Download national summary CSV",
            data=csv_bytes(national_summary),
            file_name="national_owner_change_summary.csv",
            mime="text/csv",
        )
        fig_abs, fig_pct = create_national_charts(national_summary)
        show_two_charts(fig_abs, fig_pct, "Absolute Change", "% Change")

    with tabs[1]:
        st.header("Owner-Level Summary")
        st.caption(
            "Owner-level change is based on accounts lost from each owner's previous account set. "
            "This matches the earlier Jack Lampert style analysis."
        )
        show_dataframe(pct_format_df(rep_summary), height=520)
        st.download_button(
            "Download owner-level summary CSV",
            data=csv_bytes(rep_summary),
            file_name="rep_account_change_summary.csv",
            mime="text/csv",
        )
        fig_abs, fig_pct = create_owner_charts(rep_summary, chart_top_n)
        show_two_charts(fig_abs, fig_pct, "Absolute Change", "% Change")

    with tabs[2]:
        st.header("District-Level Summary")
        st.caption(
            "District-level change is calculated inside each district: before owner != after owner."
        )
        show_dataframe(pct_format_df(district_summary), height=520)
        st.download_button(
            "Download district-level summary CSV",
            data=csv_bytes(district_summary),
            file_name="district_owner_change_summary.csv",
            mime="text/csv",
        )
        fig_abs, fig_pct = create_district_charts(district_summary, chart_top_n)
        show_two_charts(fig_abs, fig_pct, "Absolute Change", "% Change")

    with tabs[3]:
        st.header("District Owner-to-Owner Movement Detail")
        st.caption("This shows how many accounts moved from each before-owner to each after-owner within each district.")
        show_dataframe(district_pair_detail, height=560)
        st.download_button(
            "Download owner movement detail CSV",
            data=csv_bytes(district_pair_detail),
            file_name="district_owner_pair_change_detail.csv",
            mime="text/csv",
        )

    with tabs[4]:
        st.header("Duplicate Account Id Rows")
        if duplicate_rows.empty:
            st.success("No duplicate Account Id rows found.")
        else:
            show_dataframe(duplicate_rows, height=560)
            st.download_button(
                "Download duplicate rows CSV",
                data=csv_bytes(duplicate_rows),
                file_name="duplicate_account_rows_review.csv",
                mime="text/csv",
            )

    with tabs[5]:
        st.header("Raw Unique Account-Level Data Used for Analysis")
        show_dataframe(account_df, height=560)
        st.download_button(
            "Download unique account-level data CSV",
            data=csv_bytes(account_df),
            file_name="unique_account_level_data_used.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
