import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd

st.set_page_config(layout="wide")

# -----------------------------
# DARK ACADEMIC BACKGROUND
# -----------------------------

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #0b0f1a;
}
h1, h2, h3, p, label {
    color: white;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.metric-box {
    font-size: 22px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.title("Aura-Twin Bias Audit — Population-Level Analysis")

# -----------------------------
# MOCK DATA (Replace later with real dataset)
# -----------------------------

np.random.seed(42)
n = 500

traditional = np.random.normal(0.45, 0.15, n)
aura = traditional + np.random.normal(0.08, 0.05, n)

traditional = np.clip(traditional, 0, 1)
aura = np.clip(aura, 0, 1)

sex = np.random.choice(["Male", "Female"], n)
hormone = np.random.choice(["Pre", "Transition", "Post"], n)

df = pd.DataFrame({
    "Traditional": traditional,
    "Aura": aura,
    "Sex": sex,
    "Hormone": hormone
})

df["Gap"] = df["Aura"] - df["Traditional"]

# -----------------------------
# OVERLAY HISTOGRAM
# -----------------------------

bins = np.linspace(0, 1, 11)

fig = go.Figure()

fig.add_trace(go.Histogram(
    x=df["Traditional"],
    xbins=dict(start=0, end=1, size=0.1),
    name="Traditional",
    marker_color="grey",
    opacity=0.6
))

fig.add_trace(go.Histogram(
    x=df["Aura"],
    xbins=dict(start=0, end=1, size=0.1),
    name="Aura-Twin",
    marker_color="#8b5cf6",
    opacity=0.6
))

fig.update_layout(
    barmode="overlay",
    template="plotly_dark",
    height=400,
    xaxis_title="Risk Score",
    yaxis_title="Count",
)

st.plotly_chart(fig, use_container_width=True, key="main_histogram")

# -----------------------------
# BIN SELECTION
# -----------------------------

selected_bin = st.selectbox(
    "Inspect Risk Bin",
    [f"{round(bins[i],1)} - {round(bins[i+1],1)}" for i in range(len(bins)-1)]
)

low, high = map(float, selected_bin.split(" - "))

bin_df = df[(df["Aura"] >= low) & (df["Aura"] < high)]

st.markdown("---")

# -----------------------------
# DRILL-DOWN PANEL
# -----------------------------

st.subheader(f"Detailed Analysis for Risk Bin {selected_bin}")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Mean Traditional Risk**")
    st.write(round(bin_df["Traditional"].mean(), 3))

with col2:
    st.markdown("**Mean Aura Risk**")
    st.write(round(bin_df["Aura"].mean(), 3))

with col3:
    st.markdown("**Mean Risk Gap**")
    st.write(round(bin_df["Gap"].mean(), 3))

# -----------------------------
# GAP BY SEX
# -----------------------------

st.markdown("### Gap by Sex")

sex_gap = bin_df.groupby("Sex")["Gap"].mean().reset_index()

fig2 = go.Figure()

fig2.add_trace(go.Bar(
    x=sex_gap["Sex"],
    y=sex_gap["Gap"],
    marker_color="#8b5cf6"
))

fig2.update_layout(
    template="plotly_dark",
    height=300,
    yaxis_title="Mean Risk Gap"
)

st.plotly_chart(fig2, use_container_width=True, key="sex_gap_chart")

# -----------------------------
# GAP BY HORMONAL STAGE
# -----------------------------

st.markdown("### Gap by Hormonal Stage")

hormone_gap = bin_df.groupby("Hormone")["Gap"].mean().reset_index()

fig3 = go.Figure()

fig3.add_trace(go.Bar(
    x=hormone_gap["Hormone"],
    y=hormone_gap["Gap"],
    marker_color="#8b5cf6"
))

fig3.update_layout(
    template="plotly_dark",
    height=300,
    yaxis_title="Mean Risk Gap"
)

st.plotly_chart(fig3, use_container_width=True, key="hormone_gap_chart")

# -----------------------------
# RESCUE METRIC
# -----------------------------

threshold = 0.6

rescued = df[
    (df["Traditional"] < threshold) &
    (df["Aura"] >= threshold)
]

st.markdown("### Clinical Impact")

st.markdown(f"""
<div class="metric-box">
Rescued Diagnoses (Below Threshold → Above Threshold): {len(rescued)}
</div>
""", unsafe_allow_html=True)