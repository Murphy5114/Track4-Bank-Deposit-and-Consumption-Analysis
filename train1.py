import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import seaborn as sns
import plotly.express as px
import math

# Page settings
st.set_page_config(page_title="Deposit-Consumption Analysis (China Only)", layout="wide")
st.title("Bank Deposit vs Household Consumption Analysis (China Only)")
st.markdown("Data source: World Bank (pre-downloaded)")

# --- Sidebar settings ---
st.sidebar.header("Settings")

country_code = "CN"
country_name = "China"

# Year selectors
start_year = st.sidebar.slider("Select Start Year", 2000, 2025, 2015)
end_year = st.sidebar.slider("Select End Year", start_year, 2025, 2025)

# Show correlation test option
show_corr = st.sidebar.checkbox("Show correlation test", True)

# Indicators dictionary
indicators_all = {
    "Gross Domestic Savings (% of GDP)": "Gross Domestic Savings (% of GDP)",
    "Household Consumption per Capita (constant 2015 US$)": "Household Consumption per Capita (constant 2015 US$)",
    "Inflation, consumer prices (annual %)": "Inflation, consumer prices (annual %)",
    "GDP (current US$)": "GDP (current US$)",
    "Population, total": "Population, total",
    "Exports of goods and services (% of GDP)": "Exports of goods and services (% of GDP)"
}

# Multi-select indicators
selected_indicators = st.sidebar.multiselect(
    "Select indicators",
    options=list(indicators_all.keys()),
    default=list(indicators_all.keys())[:2]
)

# --- Load local CSV data ---
@st.cache_data(show_spinner=False)
def load_local_data():
    return pd.read_csv("china_economic_data.csv")

df = load_local_data()

# Filter by year and indicators
filtered = df[(df.year >= start_year) & (df.year <= end_year)].sort_values("year")
filtered = filtered[["year"] + selected_indicators]

st.subheader("Filtered Data Preview")
st.dataframe(filtered, width='stretch')

# --- Matplotlib multi-indicator trend plot ---
st.subheader("Trend Plot (Matplotlib)")

fig, ax = plt.subplots(figsize=(12, 5))

palette = sns.color_palette("tab10", n_colors=len(selected_indicators))
linestyles = ['-', '--', ':', '-.']

for j, col in enumerate(selected_indicators):
    if not filtered[col].isnull().all():
        ax.plot(
            filtered.year,
            filtered[col],
            label=f"{country_name} - {col}",
            color=palette[j % len(palette)],
            linestyle=linestyles[j % len(linestyles)],
            marker="o"
        )

ax.set_xlabel("Year")
ax.set_ylabel("Value")
ax.legend()
ax.grid(True)
st.pyplot(fig)

# --- Plotly multi-indicator trend comparison with subplots ---
st.subheader("Multi-Indicator Trend Comparison (Plotly)")

num_indicators = len(selected_indicators)
cols_per_row = 2 if num_indicators > 1 else 1
num_rows = math.ceil(num_indicators / cols_per_row)

for r in range(num_rows):
    row_cols = st.columns(cols_per_row)
    for c in range(cols_per_row):
        idx = r * cols_per_row + c
        if idx < num_indicators:
            name = selected_indicators[idx]
            fig = px.line(
                filtered,
                x='year',
                y=name,
                title=name,
                markers=True,
                labels={"year": "Year", name: "Value"}
            )
            fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=300)
            row_cols[c].plotly_chart(fig, width='stretch')

if num_indicators > 1:
    st.subheader("Correlation Heatmap")

    corr_data = filtered[selected_indicators].corr()

    fig_heatmap = px.imshow(
        corr_data,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdBu_r',
        origin='lower',
        title="Correlation Matrix of Selected Indicators"
    )
    st.plotly_chart(fig_heatmap, width='stretch')

# Correlation analysis (only valid when exactly 2 indicators selected)
if show_corr:
    if len(selected_indicators) == 2:
        st.subheader("Correlation Result")
        cols_desc = selected_indicators
        df_corr = filtered.dropna(subset=cols_desc)
        x = df_corr[cols_desc[0]]
        y = df_corr[cols_desc[1]]

        if len(x) < 2 or len(y) < 2:
            st.warning("Not enough data points for correlation test.")
        else:
            corr, p = pearsonr(x, y)
            col1, col2 = st.columns(2)
            col1.metric("Pearson r", f"{corr:.3f}")
            col2.metric("P-value", f"{p:.3e}")
            if p < 0.05:
                st.success("Significant at 5% level")
            else:
                st.info("Not significant")
    else:
        st.info("Correlation test requires exactly 2 indicators.")