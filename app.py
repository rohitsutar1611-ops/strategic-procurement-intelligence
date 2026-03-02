import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ✅ MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Strategic Procurement Intelligence",
    layout="wide"
)

# ✅ Dark Executive Theme (AFTER set_page_config)
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: white;
    }
    .stMetric {
        background-color: #1E222A;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("realistic_kraljic_dataset.csv")
model = joblib.load("model.pkl")

# Feature Engineering
df["Total_Spend"] = df["Cost_per_Unit"] * df["Order_Volume_Units"]

df["Risk_Index"] = (
    df["Supply_Risk_Score"] * 0.6 +
    df["Environmental_Impact"] * 0.2 +
    np.where(df["Single_Source_Risk"] == "Yes", 5, 1) * 0.2
)

# -----------------------------
# Sidebar Filters
# -----------------------------
st.sidebar.header("Filter Portfolio")

region_filter = st.sidebar.multiselect(
    "Select Region",
    options=df["Supplier_Region"].unique(),
    default=df["Supplier_Region"].unique()
)

category_filter = st.sidebar.multiselect(
    "Select Category",
    options=df["Kraljic_Category"].unique(),
    default=df["Kraljic_Category"].unique()
)

df_filtered = df[
    (df["Supplier_Region"].isin(region_filter)) &
    (df["Kraljic_Category"].isin(category_filter))
]

# -----------------------------
# Executive Header
# -----------------------------
st.title("Strategic Procurement Intelligence Dashboard")
st.markdown("Executive Risk & Spend Decision Support System")

# -----------------------------
# KPI Section
# -----------------------------
total_spend = df_filtered["Total_Spend"].sum()
avg_lead = df_filtered["Lead_Time_Days"].mean()
high_risk = df_filtered[df_filtered["Risk_Index"] > df_filtered["Risk_Index"].quantile(0.75)].shape[0]
single_source_pct = (df_filtered["Single_Source_Risk"] == "Yes").mean() * 100
strategic_pct = (df_filtered["Kraljic_Category"] == "Strategic").mean() * 100

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Spend", f"{total_spend:,.0f}")
col2.metric("Avg Lead Time", f"{avg_lead:.1f} Days")
col3.metric("High Risk Products", high_risk)
col4.metric("Single Source %", f"{single_source_pct:.1f}%")
col5.metric("Strategic %", f"{strategic_pct:.1f}%")

st.markdown("---")

# -----------------------------
# Critical Exposure Radar
# -----------------------------
st.markdown("## Critical Exposure Radar")

top5 = df_filtered.sort_values("Total_Spend", ascending=False).head(5)

if len(df_filtered) > 0:
    top5_spend_pct = (top5["Total_Spend"].sum() / df_filtered["Total_Spend"].sum()) * 100
else:
    top5_spend_pct = 0

st.dataframe(top5[["Product_Name", "Supplier_Region", "Total_Spend", "Risk_Index"]])

if top5_spend_pct > 40:
    st.error(f"⚠ High Spend Concentration: Top 5 contribute {top5_spend_pct:.1f}% of total spend")
elif top5_spend_pct > 25:
    st.warning(f"Moderate Spend Concentration: {top5_spend_pct:.1f}%")
else:
    st.success(f"Balanced Portfolio: {top5_spend_pct:.1f}% concentration")

# -----------------------------
# Spend Distribution Donut
# -----------------------------
st.markdown("## Spend Distribution by Category")

category_spend = df_filtered.groupby("Kraljic_Category")["Total_Spend"].sum().reset_index()

fig_donut = px.pie(
    category_spend,
    names="Kraljic_Category",
    values="Total_Spend",
    hole=0.5
)

st.plotly_chart(fig_donut, use_container_width=True)

# -----------------------------
# Kraljic Matrix
# -----------------------------
st.subheader("Kraljic Matrix (Risk Zones)")

fig = px.scatter(
    df_filtered,
    x="Supply_Risk_Score",
    y="Profit_Impact_Score",
    color="Kraljic_Category",
    size="Total_Spend",
    hover_data=["Product_Name"],
)

fig.add_vline(x=3, line_dash="dash")
fig.add_hline(y=3, line_dash="dash")

fig.add_shape(type="rect", x0=3, y0=3, x1=5.5, y1=5.5,
              fillcolor="red", opacity=0.1, layer="below", line_width=0)

fig.add_shape(type="rect", x0=0.5, y0=3, x1=3, y1=5.5,
              fillcolor="orange", opacity=0.1, layer="below", line_width=0)

fig.add_shape(type="rect", x0=3, y0=0.5, x1=5.5, y1=3,
              fillcolor="yellow", opacity=0.1, layer="below", line_width=0)

fig.add_shape(type="rect", x0=0.5, y0=0.5, x1=3, y1=3,
              fillcolor="green", opacity=0.1, layer="below", line_width=0)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Region Intelligence
# -----------------------------
st.subheader("Region Risk Intelligence")

region_analysis = df_filtered.groupby("Supplier_Region").agg({
    "Total_Spend": "sum",
    "Risk_Index": "mean"
}).reset_index()

fig2 = px.bar(
    region_analysis,
    x="Supplier_Region",
    y="Total_Spend",
    color="Risk_Index",
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# Executive Insight
# -----------------------------
st.markdown("---")
st.markdown("## Executive Insight Summary")

if strategic_pct > 30:
    insight = "Strategic exposure is significantly high. Executive monitoring required."
elif single_source_pct > 40:
    insight = "High single-source dependency detected. Diversification recommended."
else:
    insight = "Portfolio risk appears balanced with moderate exposure."

st.write(insight)

# -----------------------------
# ML Prediction Engine
# -----------------------------
st.subheader("Predict Procurement Category")

lead_time = st.number_input("Lead Time (Days)", 1, 200, 30)
volume = st.number_input("Order Volume", 1, 5000, 100)
cost = st.number_input("Cost per Unit", 1.0, 5000.0, 100.0)
supply_risk = st.slider("Supply Risk Score", 1, 5, 3)
profit_impact = st.slider("Profit Impact Score", 1, 5, 3)
env_impact = st.slider("Environmental Impact", 1, 5, 3)
single_source = st.selectbox("Single Source?", ["Yes", "No"])

single_source_encoded = 1 if single_source == "Yes" else 0

input_data = np.array([[lead_time, volume, cost,
                        supply_risk, profit_impact,
                        env_impact, single_source_encoded]])

if st.button("Predict Category"):

    prediction = model.predict(input_data)[0]

    category_map = {
        0: "Bottleneck",
        1: "Leverage",
        2: "Non-Critical",
        3: "Strategic"
    }

    predicted_category = category_map[prediction]

    st.success(f"Predicted Category: {predicted_category}")