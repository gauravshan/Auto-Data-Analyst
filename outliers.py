# outliers.py
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def zscore_outliers(df: pd.DataFrame, cols=None, z_thresh=3.0):
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    outlier_idx = set()
    for c in cols:
        col = df[c]
        if col.std() == 0 or col.dropna().empty:
            continue
        z = (col - col.mean()) / col.std()
        outlier_idx.update(z[abs(z) > z_thresh].index.tolist())
    return sorted(outlier_idx)

def isolation_forest_outliers(df: pd.DataFrame, cols=None, random_state=42):
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not cols:
        return []
    X = df[cols].fillna(0)
    clf = IsolationForest(random_state=random_state, contamination=0.01)
    preds = clf.fit_predict(X)
    return list(df.index[preds == -1])
