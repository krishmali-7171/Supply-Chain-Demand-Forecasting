import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "src" / "random_forest_model_compressed.pkl"
DATA_PATH = ROOT / "data" / "raw" / "train.csv"

st.set_page_config(
    page_title="Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# 2. THEME
# ==========================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

with st.sidebar:
    st.markdown("### Demand Forecasting")
    st.caption("Supply chain analytics")
    st.toggle("Dark mode", key="dark_mode")

if st.session_state.dark_mode:
    BG, SIDEBAR, CARD = "#0F1115", "#14171D", "#1A1E26"
    TEXT, MUTED = "#E8EAED", "#9AA0A6"
    ACCENT, NEUTRAL, GRID = "#6C9CFF", "#8C94A3", "#262B35"
else:
    BG, SIDEBAR, CARD = "#F4F5F7", "#FFFFFF", "#FFFFFF"
    TEXT, MUTED = "#1F2328", "#6B7280"
    ACCENT, NEUTRAL, GRID = "#2F5BEA", "#8A919E", "#ECEEF2"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, .stApp, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}

.stApp {{ background: {BG}; color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding: 2rem 3rem 3rem 3rem; max-width: 1500px; }}

[data-testid="stSidebar"] {{ background: {SIDEBAR}; }}
[data-testid="stSidebar"] * {{ color: {TEXT}; }}

h1, h2, h3, h4 {{ color: {TEXT} !important; font-weight: 600 !important; }}
p, label, span {{ color: {TEXT}; }}

/* Header */
.page-title {{ font-size: 26px; font-weight: 600; color: {TEXT}; margin: 0; }}
.page-sub {{ font-size: 14px; color: {MUTED}; margin: 4px 0 24px 0; }}

/* KPI boxes */
.kpi {{ background: {CARD}; border-radius: 8px; padding: 18px 20px; }}
.kpi-label {{ font-size: 13px; color: {MUTED}; margin-bottom: 8px; }}
.kpi-value {{ font-size: 28px; font-weight: 600; color: {TEXT}; line-height: 1.15; }}
.kpi-note {{ font-size: 12px; color: {MUTED}; margin-top: 6px; }}

/* Section headings */
.section {{ font-size: 17px; font-weight: 600; color: {TEXT}; margin: 26px 0 4px 0; }}
.section-sub {{ font-size: 13px; color: {MUTED}; margin-bottom: 12px; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; margin-top: 28px; }}
.stTabs [data-baseweb="tab"] {{
    height: 38px; padding: 0 16px; border-radius: 6px; font-weight: 500; color: {MUTED};
}}
.stTabs [aria-selected="true"] {{ background: {CARD}; color: {TEXT} !important; }}
.stTabs [aria-selected="true"] p {{ color: {TEXT} !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Charts */
[data-testid="stPlotlyChart"] {{ background: {CARD}; border-radius: 8px; padding: 8px; }}

/* Inputs and buttons */
[data-baseweb="select"] > div, [data-baseweb="input"] {{ background: {CARD}; border: none; border-radius: 6px; }}
.stDownloadButton button {{
    border-radius: 6px; border: none; background: {ACCENT}; color: #FFFFFF; font-weight: 500;
}}
.stDownloadButton button:hover {{ background: {ACCENT}; opacity: .9; color: #FFFFFF; }}
.stDownloadButton button p {{ color: #FFFFFF; }}

[data-testid="stDataFrame"] {{ border-radius: 8px; overflow: hidden; }}
hr {{ display: none; }}
.footer {{ color: {MUTED}; font-size: 12px; margin-top: 40px; }}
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
    df = df.sort_values(by=["store", "item", "date"]).reset_index(drop=True)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.day_of_week

    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = df.groupby(["store", "item"])["sales"].shift(lag)

    for window in [7, 14, 30]:
        df[f"rolling_mean_{window}"] = df.groupby(["store", "item"])["sales"].transform(
            lambda x: x.shift(1).rolling(window).mean()
        )

    features = [
        "store", "item", "year", "month", "day", "day_of_week",
        "lag_1", "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
    ]

    df = df.dropna(subset=features + ["sales"]).copy()
    valid_df = df[df["date"] >= "2017-10-01"].copy()
    return df, valid_df, features


# ==========================================
# 6. LOAD DATA AND PREDICTIONS
# ==========================================

try:
    model = load_model()
    df, valid_df, features = prepare_data()
    valid_df["predicted_sales"] = model.predict(valid_df[features])
except Exception as e:
    st.error(f"Unable to load dashboard data: {e}")
    st.stop()


# ==========================================
# 7. SIDEBAR FILTERS (INCLUDING CALENDARS)
# ==========================================

def to_range(value, lo, hi):
    """Turn a date_input result into (start, end) timestamps, even if only one date is picked."""
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return pd.Timestamp(value[0]), pd.Timestamp(value[1])
        if len(value) == 1:
            return pd.Timestamp(value[0]), pd.Timestamp(value[0])
    return pd.Timestamp(lo), pd.Timestamp(hi)


hist_min, hist_max = df["date"].min().date(), df["date"].max().date()
val_min, val_max = valid_df["date"].min().date(), valid_df["date"].max().date()

with st.sidebar:
    st.markdown("&nbsp;")
    st.markdown("**Filters**")
    store = st.selectbox("Store", sorted(df["store"].unique()))
    item = st.selectbox("Product", sorted(df["item"].unique()))

    st.markdown("&nbsp;")
    st.markdown("**Calendar**")
    hist_pick = st.date_input(
        "History dates", value=(hist_min, hist_max),
        min_value=hist_min, max_value=hist_max,
        help="Applies to total sales, average demand, demand history and seasonality.",
    )
    fc_pick = st.date_input(
        "Forecast dates", value=(val_min, val_max),
        min_value=val_min, max_value=val_max,
        help="Applies to the forecast accuracy figures and the forecast section.",
    )

    st.markdown("&nbsp;")
    st.markdown("**About**")
    st.caption("Dataset: Store Item Demand Forecasting")
    st.caption("Model: Random Forest Regressor")
    st.caption("Validation period: Oct – Dec 2017")

h_start, h_end = to_range(hist_pick, hist_min, hist_max)
f_start, f_end = to_range(fc_pick, val_min, val_max)


# ==========================================
# 8. FILTER SELECTED DATA
# ==========================================

full_data = df[(df["store"] == store) & (df["item"] == item)].sort_values("date").copy()
selected_data = full_data[(full_data["date"] >= h_start) & (full_data["date"] <= h_end)].copy()

results = valid_df[(valid_df["store"] == store) & (valid_df["item"] == item)].sort_values("date")
results = results[(results["date"] >= f_start) & (results["date"] <= f_end)].copy()


# ==========================================
# 9. HEADER
# ==========================================

st.markdown(f"""
<div class="page-title">Supply Chain Demand Forecasting</div>
<div class="page-sub">Store {store} &nbsp;·&nbsp; Product {item} &nbsp;·&nbsp;
{h_start:%d %b %Y} – {h_end:%d %b %Y}</div>
""", unsafe_allow_html=True)


# ==========================================
# 10. KPI BOXES
# ==========================================

total_sales = selected_data["sales"].sum()
average_sales = selected_data["sales"].mean() if not selected_data.empty else 0

if not results.empty:
    validation_mae = mean_absolute_error(results["sales"], results["predicted_sales"])
    accuracy = max(0.0, (1 - validation_mae / results["sales"].mean()) * 100)
    bias = (results["predicted_sales"].sum() / results["sales"].sum() - 1) * 100
    mae_txt, acc_txt, bias_txt = f"{validation_mae:.2f}", f"{accuracy:.1f}%", f"{bias:+.1f}%"
    bias_note = "Forecast runs high" if bias > 0 else "Forecast runs low"
else:
    mae_txt = acc_txt = bias_txt = "N/A"
    bias_note = "No validation data"


def kpi(label, value, note):
    return f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>"""


c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(kpi("Total sales", f"{total_sales:,.0f}", "Units, selected dates"), unsafe_allow_html=True)
c2.markdown(kpi("Avg daily demand", f"{average_sales:.1f}", "Units per day"), unsafe_allow_html=True)
c3.markdown(kpi("Validation MAE", mae_txt, "Units per day"), unsafe_allow_html=True)
c4.markdown(kpi("Forecast accuracy", acc_txt, "1 − MAE ÷ mean sales"), unsafe_allow_html=True)
c5.markdown(kpi("Forecast bias", bias_txt, bias_note), unsafe_allow_html=True)


# ==========================================
# 11. CHART HELPERS
# ==========================================

def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family="IBM Plex Sans, Arial", size=12),
        margin=dict(l=16, r=16, t=30, b=16),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zeroline=False),
    )
    return fig


def section(title, sub):
    st.markdown(f'<div class="section">{title}</div><div class="section-sub">{sub}</div>', unsafe_allow_html=True)


WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ==========================================
# 12. SECTIONS
# ==========================================

tab_fc, tab_hist, tab_season, tab_bench = st.tabs(
    ["Forecast", "Demand history", "Seasonality", "Store benchmark"]
)


# ---------- Forecast ----------
with tab_fc:
    section("Actual vs predicted sales", "Random Forest predictions for the selected forecast dates.")

    if results.empty:
        st.info("No validation records for this store, product and date range.")
    else:
        # Spread between individual trees, shown as a light band
        band = None
        try:
            tree_preds = np.stack([t.predict(results[features].values) for t in model.estimators_])
            band = tree_preds.std(axis=0)
        except Exception:
            pass

        fig = go.Figure()
        if band is not None:
            fig.add_trace(go.Scatter(x=results["date"], y=results["predicted_sales"] + band,
                                     mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=results["date"], y=(results["predicted_sales"] - band).clip(lower=0),
                                     mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=f"{ACCENT}26", name="Model spread (±1 SD)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=results["date"], y=results["sales"], name="Actual",
                                 mode="lines", line=dict(color=NEUTRAL, width=2)))
        fig.add_trace(go.Scatter(x=results["date"], y=results["predicted_sales"], name="Predicted",
                                 mode="lines", line=dict(color=ACCENT, width=2.5)))
        fig.update_layout(yaxis_title="Units sold")
        st.plotly_chart(style_chart(fig, 400), use_container_width=True)

        section("Daily forecast error", "Predicted minus actual. Bars above zero are over-forecasts.")
        err = results["predicted_sales"] - results["sales"]
        efig = go.Figure(go.Bar(x=results["date"], y=err,
                                marker_color=[ACCENT if v > 0 else NEUTRAL for v in err]))
        efig.update_layout(showlegend=False, yaxis_title="Units")
        st.plotly_chart(style_chart(efig, 280), use_container_width=True)

        section("Forecast results", "One row per day.")
        table = pd.DataFrame({
            "Date": results["date"].dt.date,
            "Actual": results["sales"],
            "Predicted": results["predicted_sales"].round(1),
        })
        table["Error"] = (table["Predicted"] - table["Actual"]).round(1)
        table["Error %"] = ((table["Error"] / table["Actual"].replace(0, pd.NA)) * 100).astype(float).round(1)

        st.dataframe(
            table, use_container_width=True, hide_index=True, height=320,
            column_config={
                "Actual": st.column_config.NumberColumn(format="%d"),
                "Predicted": st.column_config.NumberColumn(format="%.1f"),
                "Error": st.column_config.NumberColumn(format="%+.1f"),
                "Error %": st.column_config.NumberColumn(format="%+.1f%%"),
            },
        )
        st.download_button(
            "Download CSV", table.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_store{store}_item{item}.csv", mime="text/csv",
        )


# ---------- Demand history ----------
with tab_hist:
    section("Historical demand", "Daily sales and 30-day moving average for the selected dates.")

    if selected_data.empty:
        st.info("No sales records in the selected date range.")
    else:
        history = selected_data.copy()
        history["rolling_30"] = history["sales"].rolling(30).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history["date"], y=history["sales"], name="Daily sales",
                                 mode="lines", line=dict(color=NEUTRAL, width=1), opacity=0.6))
        fig.add_trace(go.Scatter(x=history["date"], y=history["rolling_30"], name="30-day average",
                                 mode="lines", line=dict(color=ACCENT, width=2.5)))
        fig.update_layout(yaxis_title="Units sold")
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06, bgcolor=BG))
        st.plotly_chart(style_chart(fig, 440), use_container_width=True)

        h1, h2 = st.columns([1, 1])
        yearly = selected_data.groupby("year")["sales"].agg(["sum", "mean"]).reset_index()
        yearly.columns = ["Year", "Total sales", "Avg daily"]
        yearly["Avg daily"] = yearly["Avg daily"].round(1)
        yearly["Change vs prior year"] = (yearly["Total sales"].pct_change() * 100).round(1)

        with h1:
            section("Sales by year", "Totals within the selected dates.")
            yfig = go.Figure(go.Bar(x=yearly["Year"].astype(str), y=yearly["Total sales"], marker_color=ACCENT))
            yfig.update_layout(showlegend=False, yaxis_title="Units sold", hovermode="closest")
            st.plotly_chart(style_chart(yfig, 300), use_container_width=True)
        with h2:
            section("Yearly summary", "Partial years reflect your date selection.")
            st.dataframe(
                yearly, use_container_width=True, hide_index=True,
                column_config={
                    "Year": st.column_config.NumberColumn(format="%d"),
                    "Total sales": st.column_config.NumberColumn(format="%d"),
                    "Change vs prior year": st.column_config.NumberColumn(format="%+.1f%%"),
                },
            )


# ---------- Seasonality ----------
with tab_season:
    section("Weekday and month pattern", "Average daily sales for the selected dates.")

    if selected_data.empty:
        st.info("No sales records in the selected date range.")
    else:
        heat = (selected_data.pivot_table(index="day_of_week", columns="month", values="sales", aggfunc="mean")
                .reindex(index=range(7), columns=range(1, 13)))
        hfig = go.Figure(go.Heatmap(
            z=heat.values, x=MONTHS, y=[d[:3] for d in WEEKDAYS],
            colorscale=[[0, GRID], [1, ACCENT]],
            hovertemplate="%{y}, %{x}<br>Avg sales: %{z:.1f}<extra></extra>",
            colorbar=dict(title="Units", outlinewidth=0),
        ))
        hfig.update_yaxes(autorange="reversed")
        hfig.update_layout(hovermode="closest")
        st.plotly_chart(style_chart(hfig, 340), use_container_width=True)

        wk = selected_data.groupby("day_of_week")["sales"].mean().reindex(range(7), fill_value=0)
        mo = selected_data.groupby("month")["sales"].mean().reindex(range(1, 13), fill_value=0)

        s1, s2 = st.columns(2)
        with s1:
            section("Sales by weekday", f"Busiest day: {WEEKDAYS[int(wk.idxmax())]}.")
            wfig = go.Figure(go.Bar(x=[d[:3] for d in WEEKDAYS], y=wk.values,
                                    marker_color=[ACCENT if i == wk.idxmax() else NEUTRAL for i in range(7)]))
            wfig.update_layout(showlegend=False, yaxis_title="Avg units", hovermode="closest")
            st.plotly_chart(style_chart(wfig, 300), use_container_width=True)
            st.dataframe(pd.DataFrame({"Weekday": WEEKDAYS, "Avg sales": wk.values.round(1)}),
                         use_container_width=True, hide_index=True)
        with s2:
            section("Sales by month", f"Busiest month: {MONTHS[int(mo.idxmax()) - 1]}.")
            mfig = go.Figure(go.Bar(x=MONTHS, y=mo.values,
                                    marker_color=[ACCENT if i + 1 == mo.idxmax() else NEUTRAL for i in range(12)]))
            mfig.update_layout(showlegend=False, yaxis_title="Avg units", hovermode="closest")
            st.plotly_chart(style_chart(mfig, 300), use_container_width=True)
            st.dataframe(pd.DataFrame({"Month": MONTHS, "Avg sales": mo.values.round(1)}),
                         use_container_width=True, hide_index=True)


# ---------- Store benchmark ----------
with tab_bench:
    in_range = df[(df["item"] == item) & (df["date"] >= h_start) & (df["date"] <= h_end)]
    section("Store benchmark", f"Total units sold for Product {item} across all stores, selected dates.")

    if in_range.empty:
        st.info("No sales records in the selected date range.")
    else:
        rank = in_range.groupby("store")["sales"].agg(["sum", "mean"]).sort_values("sum", ascending=False).reset_index()
        rank.columns = ["Store", "Total sales", "Avg daily"]
        rank.insert(0, "Rank", range(1, len(rank) + 1))
        rank["Avg daily"] = rank["Avg daily"].round(1)
        rank["Share of total"] = (rank["Total sales"] / rank["Total sales"].sum() * 100).round(1)
        chain_avg = rank["Total sales"].mean()
        rank["Vs. store average"] = ((rank["Total sales"] / chain_avg - 1) * 100).round(1)

        my_rank = int(rank.loc[rank["Store"] == store, "Rank"].iloc[0])
        st.caption(f"Store {store} ranks #{my_rank} of {len(rank)} for this product.")

        bfig = go.Figure(go.Bar(
            x=rank["Store"].astype(str), y=rank["Total sales"],
            marker_color=[ACCENT if s == store else NEUTRAL for s in rank["Store"]],
        ))
        bfig.add_hline(y=chain_avg, line_dash="dot", line_color=MUTED,
                       annotation_text="Store average", annotation_font_color=MUTED)
        bfig.update_layout(showlegend=False, xaxis_title="Store", yaxis_title="Units sold", hovermode="closest")
        st.plotly_chart(style_chart(bfig, 340), use_container_width=True)

        section("Store ranking", "All stores, highest to lowest.")
        st.dataframe(
            rank, use_container_width=True, hide_index=True,
            column_config={
                "Total sales": st.column_config.NumberColumn(format="%d"),
                "Share of total": st.column_config.NumberColumn(format="%.1f%%"),
                "Vs. store average": st.column_config.NumberColumn(format="%+.1f%%"),
            },
        )


# ==========================================
# 13. FOOTER
# ==========================================


st.markdown('<div class="footer">Built with Python, Streamlit, Scikit-learn and Plotly.</div>', unsafe_allow_html=True)