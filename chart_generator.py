# chart_generator.py
import matplotlib.pyplot as plt
import pandas as pd
import io
import plotly.express as px

def save_matplotlib_fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return buf

def bar_chart_matplotlib(df: pd.DataFrame, col: str, top_n: int = 20):
    fig, ax = plt.subplots(figsize=(8, 4))
    vc = df[col].value_counts().nlargest(top_n)
    vc.plot(kind="bar", ax=ax)
    ax.set_title(f"Distribution of {col}")
    ax.set_ylabel("count")
    return fig

def histogram(df: pd.DataFrame, col: str, bins: int = 30):
    fig, ax = plt.subplots(figsize=(8, 4))
    df[col].dropna().plot(kind="hist", bins=bins, ax=ax)
    ax.set_title(f"Histogram of {col}")
    return fig

def scatter_plot_plotly(df: pd.DataFrame, x: str, y: str):
    fig = px.scatter(df, x=x, y=y, title=f"{y} vs {x}")
    return fig

def heatmap_corr_plotly(df: pd.DataFrame):
    num = df.select_dtypes(include=["number"])
    if num.shape[1] < 2:
        return None
    corr = num.corr()
    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Matrix")
    return fig
