# insight_generator.py
import pandas as pd
import numpy as np
from scipy import stats

def basic_stats(df: pd.DataFrame) -> list:
    out = []
    out.append(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    numeric = df.select_dtypes(include=[np.number]).columns
    cat = df.select_dtypes(exclude=[np.number]).columns

    for c in numeric:
        ser = df[c].dropna()
        if ser.empty:
            continue
        out.append(f"{c}: mean={ser.mean():.3f}, median={ser.median():.3f}, std={ser.std():.3f}")
        try:
            sk = float(stats.skew(ser))
            if abs(sk) > 1:
                out.append(f"  -> {c} is highly skewed (skew={sk:.2f})")
        except:
            pass

    for c in cat:
        top = df[c].value_counts().nlargest(3)
        if not top.empty:
            out.append(f"{c}: top values: {', '.join([f'{i} ({v})' for i, v in top.items()])}")
    return out

def find_high_correlations(df: pd.DataFrame, threshold=0.7):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2: return []
    corr = num.corr().abs()
    pairs=[]
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            a,b=corr.index[i],corr.columns[j]
            v=corr.iloc[i,j]
            if v>=threshold:
                pairs.append((a,b,v))
    pairs=sorted(pairs,key=lambda x:-x[2])
    return [f"{a} & {b}: corr={v:.2f}" for a,b,v in pairs]
