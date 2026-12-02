
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "src" / "random_forest_model.pkl"
DATA_PATH = ROOT / "data" / "raw" / "train.csv"

st.set_page_config(
    page_title="Supply Chain | Analytics",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. THEME CONFIGURATION
# ==========================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

with st.sidebar:
    st.markdown("## 📦 SUPPLY CHAIN")
    st.caption("DEMAND INTELLIGENCE PLATFORM")
    st.divider()

    dark_mode = st.toggle(
        "🌙 Dark Mode",
        key="dark_mode"
    )

if dark_mode:
    BG = "#0B1120"
    SIDEBAR = "#111B2E"
    CARD = "#141F33"
    TEXT = "#F1F5F9"
    MUTED = "#94A3B8"
    BORDER = "#26354D"
    ACCENT = "#2DD4BF"
    SECONDARY = "#38BDF8"
    GRID = "#26354D"
    PLOT_BG = "#141F33"
    SUCCESS = "#34D399"
else:
    BG = "#F3F6FB"
    SIDEBAR = "#FFFFFF"
    CARD = "#FFFFFF"
    TEXT = "#172033"
    MUTED = "#64748B"
    BORDER = "#E2E8F0"
    ACCENT = "#0D9488"
    SECONDARY = "#0284C7"
    GRID = "#E2E8F0"
    PLOT_BG = "#FFFFFF"
    SUCCESS = "#059669"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

.block-container {{
    padding: 2rem 3rem 3rem 3rem;
    max-width: 1600px;
}}

[data-testid="stSidebar"] {{
    background-color: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

h1, h2, h3, h4 {{
    color: {TEXT} !important;
    font-weight: 700 !important;
}}

p, label {{
    color: {TEXT};
}}

[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 22px 22px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.06);
}}

[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
    font-size: 14px;
}}

[data-testid="stMetricValue"] {{
    color: {ACCENT} !important;
    font-weight: 750;
}}

[data-baseweb="select"] > div {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

[data-testid="stSelectbox"] label {{
    font-weight: 600;
}}

.stButton button {{
    border-radius: 10px;
    border: 1px solid {ACCENT};
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
    border-radius: 16px;
    border-color: {BORDER};
}}

hr {{
    border-color: {BORDER};
}}

.header-box {{
    background: linear-gradient(
        115deg,
        {CARD},
        {SIDEBAR}
    );
    border: 1px solid {BORDER};
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 25px;
}}

.header-title {{
    font-size: 30px;
    font-weight: 800;
    color: {TEXT};
    margin-bottom: 8px;
}}

.header-subtitle {{
    font-size: 14px;
    color: {MUTED};
}}

.status-pill {{
    display: inline-block;
    background: {ACCENT}20;
    color: {ACCENT};
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    margin-top: 12px;
}}

.section-label {{
    color: {ACCENT};
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 5px;
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ==========================================
# 5. DATA PREPROCESSING
# ==========================================

@st.cache_data
def prepare_data():

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        by=["store", "item", "date"]
    ).reset_index(drop=True)

    # Date features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.day_of_week

    # Lag features
    for lag in [1, 7, 14, 28]:

        df[f"lag_{lag}"] = df.groupby(
            ["store", "item"]
        )["sales"].shift(lag)

    # Rolling averages
    for window in [7, 14, 30]:

        df[f"rolling_mean_{window}"] = df.groupby(
            ["store", "item"]
        )["sales"].transform(
            lambda x: x.shift(1).rolling(window).mean()
        )

    features = [
        "store",
        "item",
        "year",
        "month",
        "day",
        "day_of_week",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_30"
    ]

    df = df.dropna(
        subset=features + ["sales"]
    ).copy()

    valid_df = df[
        df["date"] >= "2017-10-01"
    ].copy()

    return df, valid_df, features


# ==========================================
# 6. LOAD DATA AND GENERATE PREDICTIONS
# ==========================================

try:

    model = load_model()

    df, valid_df, features = prepare_data()

    valid_df["predicted_sales"] = model.predict(
        valid_df[features]
    )

except Exception as e:

    st.error(f"Unable to load dashboard data: {e}")
    st.stop()


# ==========================================
# 7. DASHBOARD HEADER
# ==========================================

st.markdown(f"""
<div class="header-box">

    <div class="section-label">
        BUSINESS INTELLIGENCE • MACHINE LEARNING
    </div>

    <div class="header-title">
        📦 Supply Chain Demand Forecasting
    </div>

    <div class="header-subtitle">
        Intelligent sales analytics and demand prediction
        for smarter inventory decisions.
    </div>

    <div class="status-pill">
        ● RANDOM FOREST MODEL ACTIVE
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 8. SIDEBAR FILTERS
# ==========================================

with st.sidebar:

    st.markdown("### 🎛️ Dashboard Filters")

    st.caption("Customize your analytics view.")

    store = st.selectbox(
        "Select Store",
        sorted(df["store"].unique())
    )

    item = st.selectbox(
        "Select Product",
        sorted(df["item"].unique())
    )

    st.divider()

    st.markdown("### 📊 Project Information")

    st.caption("Dataset: Store Item Demand Forecasting")

    st.caption("Model: Random Forest Regressor")

    st.caption("Validation: Oct – Dec 2017")

    st.caption("Framework: Streamlit + Scikit-learn")


# ==========================================
# 9. FILTER SELECTED DATA
# ==========================================

selected_data = df[
    (df["store"] == store) &
    (df["item"] == item)
].sort_values("date").copy()

results = valid_df[
    (valid_df["store"] == store) &
    (valid_df["item"] == item)
].sort_values("date").copy()


# ==========================================
# 10. KPI METRICS
# ==========================================

st.markdown(
    '<div class="section-label">PERFORMANCE OVERVIEW</div>',
    unsafe_allow_html=True
)

st.subheader(f"Store {store}  /  Product {item}")

total_sales = selected_data["sales"].sum()

average_sales = selected_data["sales"].mean()

if not results.empty:

    validation_mae = mean_absolute_error(
        results["sales"],
        results["predicted_sales"]
    )

    accuracy_value = (
        1 - validation_mae /
        results["sales"].mean()
    ) * 100

else:

    validation_mae = 0
    accuracy_value = 0


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Historical Sales",
    f"{total_sales:,.0f}",
    help="Total units sold across the available history."
)

col2.metric(
    "Average Daily Demand",
    f"{average_sales:.2f}",
    help="Average daily units sold."
)

col3.metric(
    "Validation MAE",
    f"{validation_mae:.2f}" if not results.empty else "N/A",
    help="Mean Absolute Error on the selected product's validation period."
)

col4.metric(
    "Validation Period",
    "Q4 2017",
    help="October to December 2017."
)


# ==========================================
# 11. CHART THEME
# ==========================================

def style_chart(fig, height=400):

    fig.update_layout(
        height=height,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(
            color=TEXT,
            family="Arial",
            size=12
        ),
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=BORDER
        ),
        yaxis=dict(
            gridcolor=GRID,
            zerolinecolor=GRID
        )
    )

    return fig


# ==========================================
# 12. HISTORICAL SALES CHART
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-label">SALES ANALYTICS</div>',
    unsafe_allow_html=True
)

st.subheader("Historical Demand Trends")

history = selected_data.copy()

history["rolling_30"] = (
    history["sales"].rolling(30).mean()
)

fig_history = go.Figure()

fig_history.add_trace(
    go.Scatter(
        x=history["date"],
        y=history["sales"],
        name="Daily Sales",
        mode="lines",
        line=dict(
            color=SECONDARY,
            width=1.5
        ),
        opacity=0.75
    )
)

fig_history.add_trace(
    go.Scatter(
        x=history["date"],
        y=history["rolling_30"],
        name="30-Day Moving Average",
        mode="lines",
        line=dict(
            color=ACCENT,
            width=3
        )
    )
)

fig_history.update_layout(
    title="Daily Sales vs 30-Day Moving Average",
    xaxis_title="Date",
    yaxis_title="Units Sold"
)

fig_history = style_chart(fig_history, 430)

st.plotly_chart(
    fig_history,
    use_container_width=True
)


# ==========================================
# 13. ACTUAL VS PREDICTED CHART
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-label">MODEL PERFORMANCE</div>',
    unsafe_allow_html=True
)

st.subheader("Actual vs Predicted Sales")

st.caption(
    "Random Forest predictions on the October–December 2017 "
    "validation period."
)

if not results.empty:

    fig_comparison = go.Figure()

    fig_comparison.add_trace(
        go.Scatter(
            x=results["date"],
            y=results["sales"],
            name="Actual Sales",
            mode="lines",
            line=dict(
                color=ACCENT,
                width=2.5
            )
        )
    )

    fig_comparison.add_trace(
        go.Scatter(
            x=results["date"],
            y=results["predicted_sales"],
            name="Predicted Sales",
            mode="lines",
            line=dict(
                color=SECONDARY,
                width=2.5,
                dash="dot"
            )
        )
    )

    fig_comparison.update_layout(
        title="Forecast Model Performance",
        xaxis_title="Date",
        yaxis_title="Sales Units"
    )

    fig_comparison = style_chart(
        fig_comparison,
        430
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

else:

    st.info("No validation records available for this selection.")


# ==========================================
# 14. SALES SUMMARY
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-label">DEMAND INSIGHTS</div>',
    unsafe_allow_html=True
)

st.subheader("Sales Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:

    st.markdown("**Top Sales Days**")

    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_sales = (
        selected_data.groupby("day_of_week")["sales"]
        .mean()
        .reindex(range(7), fill_value=0)
    )

    weekday_fig = go.Figure(
        go.Bar(
            x=weekday_names,
            y=weekday_sales.values,
            marker_color=ACCENT,
            name="Average Sales"
        )
    )

    weekday_fig.update_layout(
        title="Average Sales by Weekday",
        xaxis_title="Day",
        yaxis_title="Average Units Sold",
        showlegend=False
    )

    weekday_fig = style_chart(
        weekday_fig,
        350
    )

    st.plotly_chart(
        weekday_fig,
        use_container_width=True
    )


with summary_col2:

    st.markdown("**Monthly Sales**")

    monthly_sales = (
        selected_data.groupby("month")["sales"]
        .mean()
        .reindex(range(1, 13), fill_value=0)
    )

    month_names = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    monthly_fig = go.Figure(
        go.Bar(
            x=month_names,
            y=monthly_sales.values,
            marker_color=SECONDARY,
            name="Average Sales"
        )
    )

    monthly_fig.update_layout(
        title="Average Sales by Month",
        xaxis_title="Month",
        yaxis_title="Average Units Sold",
        showlegend=False
    )

    monthly_fig = style_chart(
        monthly_fig,
        350
    )

    st.plotly_chart(
        monthly_fig,
        use_container_width=True
    )


# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    f"""
    <div style="
        text-align:center;
        color:{MUTED};
        padding:20px;
        font-size:13px;
    ">
        Supply Chain Demand Forecasting System
        <br>
        Built with Python • Streamlit • Scikit-learn • Plotly
        <br>
        Machine Learning Analytics Dashboard
    </div>
    """,
    unsafe_allow_html=True
)
