# app.py
import streamlit as st
import pandas as pd
from data_cleaner import basic_clean, summarize_missing
from chart_generator import bar_chart_matplotlib, histogram, scatter_plot_plotly, heatmap_corr_plotly
from insight_generator import basic_stats, find_high_correlations
from outliers import zscore_outliers, isolation_forest_outliers
import matplotlib.pyplot as plt

st.set_page_config(page_title="AutoDataAnalyst", layout="wide")
st.title("AutoDataAnalyst — Data Analyst MVP")

uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

if uploaded is None:
    st.info("Upload a file to start")
    st.stop()

df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)

st.sidebar.header("Cleaning options")
numeric_fill = st.sidebar.selectbox("Numeric fill", ["mean","median","mode","zero"])

if st.sidebar.button("Run clean"):
    df = basic_clean(df, numeric_fill)
    st.sidebar.success("Cleaned")

with st.expander("Preview"):
    st.dataframe(df.head())

with st.expander("Missing"):
    st.table(summarize_missing(df))

st.header("Charts")
col = st.selectbox("Column", df.columns)
if st.button("Distribution"):
    fig = histogram(df, col) if pd.api.types.is_numeric_dtype(df[col]) else bar_chart_matplotlib(df, col)
    st.pyplot(fig)

numcols = df.select_dtypes(include=["number"]).columns
if len(numcols)>=2:
    x = st.selectbox("X", numcols)
    y = st.selectbox("Y", numcols)
    if st.button("Scatter"):
        st.plotly_chart(scatter_plot_plotly(df, x, y))

if st.button("Correlation"):
    fig = heatmap_corr_plotly(df)
    if fig: st.plotly_chart(fig)

st.header("Insights")
if st.button("Generate insights"):
    for i in basic_stats(df): st.write("-",i)
    for c in find_high_correlations(df): st.write("-",c)

if st.button("Download cleaned CSV"):
    st.download_button("Download", df.to_csv(index=False), file_name="cleaned.csv")
