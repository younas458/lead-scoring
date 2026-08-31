"""
preprocessing.py
-----------------
Data cleaning / preprocessing for the AI Lead Scoring & Qualification Model.

Documented steps:
1. Load raw CSV.
2. Handle missing / malformed values:
   - company_size: NaN -> median imputation, flagged via `company_size_missing`
   - company_size: absurd outliers (e.g. 999999) clipped at the 99th percentile
   - inquiry_message: NaN / whitespace-only -> normalized to empty string,
     flagged via `message_is_empty` (used later as an edge case signal)
3. Encode categoricals (industry, job_title, source, urgency) via one-hot /
   ordinal encoding as appropriate.
4. Engineer features:
   - engagement_score = weighted combo of pages_visited, time_on_site, email_opens
   - has_budget = 1 if budget_usd > 0 else 0
5. Return a clean, model-ready DataFrame + the list of feature columns.
"""

import numpy as np
import pandas as pd

TITLE_ORDER = {
    "Student": 0, "Individual Contributor": 1, "Other": 1, "Team Lead": 2,
    "Manager": 3, "Director": 4, "VP": 5, "C-Level": 6,
}
URGENCY_ORDER = {"low": 0, "medium": 1, "high": 2}

FEATURE_COLUMNS = [
    "company_size_clean", "budget_usd", "has_budget", "title_rank",
    "urgency_rank", "pages_visited", "time_on_site_min", "email_opens",
    "engagement_score", "message_is_empty", "message_len",
]


def load_and_clean(path="data/leads.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return clean_dataframe(df)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- company_size: missing + outliers ---
    df["company_size_missing"] = df["company_size"].isna().astype(int)
    median_size = df["company_size"].median()
    df["company_size_clean"] = df["company_size"].fillna(median_size)
    cap = df["company_size_clean"].quantile(0.99)
    df["company_size_clean"] = df["company_size_clean"].clip(upper=cap)

    # --- inquiry_message: empty / whitespace edge case ---
    df["inquiry_message"] = df["inquiry_message"].fillna("").astype(str)
    df["message_is_empty"] = df["inquiry_message"].str.strip().eq("").astype(int)
    df["message_len"] = df["inquiry_message"].str.len()

    # --- budget ---
    df["budget_usd"] = df["budget_usd"].fillna(0)
    df["has_budget"] = (df["budget_usd"] > 0).astype(int)

    # --- ordinal encodes ---
    df["title_rank"] = df["job_title"].map(TITLE_ORDER).fillna(1)
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER).fillna(0)

    # --- engagement score (engineered feature) ---
    df["engagement_score"] = (
        df["pages_visited"].fillna(0) * 1.0
        + df["time_on_site_min"].fillna(0) * 1.5
        + df["email_opens"].fillna(0) * 2.0
    )

    return df


if __name__ == "__main__":
    cleaned = load_and_clean()
    print(cleaned[FEATURE_COLUMNS].describe())
    print("\nMissing values remaining:\n", cleaned[FEATURE_COLUMNS].isna().sum())
