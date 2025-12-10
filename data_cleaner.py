# data_cleaner.py
import pandas as pd
import numpy as np
from typing import Tuple

NUMERIC_FILL_STRATEGIES = ["mean", "median", "mode", "zero"]

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("\n", " ")
        .str.lower()
        .str.replace(" ", "_")
    )
    return df

def basic_clean(df: pd.DataFrame, numeric_fill: str = "mean") -> pd.DataFrame:
    df = clean_column_names(df)
    df = df.drop_duplicates()

    for col in df.columns:
        if df[col].dtype == object:
            coerced = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce")
            if coerced.notna().sum() >= max(3, len(df) * 0.4):
                df[col] = coerced

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if numeric_fill == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif numeric_fill == "median":
            df[col] = df[col].fillna(df[col].median())
        elif numeric_fill == "mode":
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])
        elif numeric_fill == "zero":
            df[col] = df[col].fillna(0)

    non_numeric = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric:
        if df[col].isna().any():
            mode = df[col].mode()
            df[col] = df[col].fillna(mode[0] if not mode.empty else "")

    return df

def summarize_missing(df: pd.DataFrame) -> pd.DataFrame:
    s = df.isna().sum()
    pct = (s / len(df) * 100).round(2)
    return pd.DataFrame({"missing_count": s, "missing_percent": pct})
