# app.py — Irmo Fire Station Demand Prediction (glass UI + KPIs + rounded heatmaps)
import io, math, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import PoissonRegressor, TweedieRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    GradientBoostingRegressor,
)

warnings.filterwarnings("ignore", category=UserWarning)


# App Settings

LOCAL_TZ = "America/New_York"
MERGE_TOL = "30min"
DOW_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
PRIMARY = "#ff7a1a"  # fire orange

# Paths to default datasets (Code/app.py -> ../Data/incidents.csv, ../Data/weather.csv)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
DEFAULT_INC_PATH = DATA_DIR / "incidents.csv"
DEFAULT_WX_PATH = DATA_DIR / "weather.csv"

st.set_page_config(
    page_title="Irmo Fire Station Demand Prediction", layout="wide"
)

# Ambient Skin (cloudy gradient + glass cards + neon tabs)

def inject_skin(enable_motion: bool = True, embers: int = 2):
    """Light-dark UI with clear sidebar widgets + visible header card."""
    st.markdown(
        f"""
<style>
:root {{
  --pri:{PRIMARY};
  --bg:#0f1422;
  --bg-2:#141b2b;
  --glass:rgba(255,255,255,0.07);
  --glass-border:rgba(255,255,255,0.14);
  --text:#e9eef7;
}}

/* ===== Page background ===== */
html, body, [data-testid="stAppViewContainer"] > .main {{
  background:
    radial-gradient(1200px 700px at 10% -10%, rgba(255,140,80,.08), transparent 60%),
    radial-gradient(900px 600px at 92% 110%, rgba(255,140,80,.06), transparent 60%),
    linear-gradient(180deg, var(--bg) 0%, #0b1020 100%);
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; }}

/* soft clouds */
.bg-clouds {{
  position: fixed; inset: -10% -10% -10% -10%; z-index: -2; pointer-events:none;
  background:
    radial-gradient(60% 80% at 20% 10%, rgba(255,255,255,.05), rgba(255,255,255,0) 60%),
    radial-gradient(50% 70% at 80% 20%, rgba(255,255,255,.04), rgba(255,255,255,0) 60%),
    radial-gradient(70% 60% at 40% 80%, rgba(255,255,255,.035), rgba(255,255,255,0) 60%);
  filter: blur(30px) saturate(120%);
  animation: clouds-pan 50s linear infinite;
  animation-play-state: {"running" if enable_motion else "paused"};
}}
@keyframes clouds-pan {{
  0%{{transform:translateX(0) translateY(0) scale(1)}}
  50%{{transform:translateX(-4%) translateY(2%) scale(1.02)}}
  100%{{transform:translateX(0) translateY(0) scale(1)}}
}}
.bg-noise::after {{
  content:""; position: fixed; inset:0; z-index:-3; pointer-events:none;
  background-image:url("data:image/svg+xml;utf8,\
  <svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>\
  <filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='2' stitchTiles='stitch'/></filter>\
  <rect width='100%' height='100%' filter='url(%23n)' opacity='0.02'/></svg>");
  mix-blend-mode: overlay;
}}

/* ===== Glass cards ===== */
.glass {{
  background: var(--glass);
  border: 1px solid var(--glass-border);
  border-radius: 22px;
  box-shadow: 0 18px 48px rgba(0,0,0,.28), 0 2px 8px rgba(0,0,0,.22) inset;
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  padding: 18px 22px; margin: 18px auto; max-width: 1120px;
}}
.glass.header {{ margin-top: 24px !important; }}

/* Smaller section titles */
.glass h3 {{
  font-size: 1.05rem;
  font-weight: 700;
}}

/* ===== Sidebar ===== */
[data-testid="stSidebar"] > div:first-child {{
  background: linear-gradient(180deg, var(--bg-2), #0f1626);
  backdrop-filter: blur(10px);
  border-right: 1px solid rgba(255,255,255,.08);
}}

[data-testid="stSidebar"] .stFileUploader, 
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] .stTextInput > div > div,
[data-testid="stSidebar"] .stNumberInput > div > div,
[data-testid="stSidebar"] .stMultiSelect > div > div {{
  background: rgba(255,255,255,.06) !important;
  border: 1px solid rgba(255,255,255,.16) !important;
  border-radius: 14px !important;
}}
[data-testid="stSidebar"] label, 
[data-testid="stSidebar"] .stMarkdown p {{ color: var(--text) !important; }}

[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within,
[data-testid="stSidebar"] .stTextInput > div > div:focus-within,
[data-testid="stSidebar"] .stNumberInput > div > div:focus-within {{
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--pri) 60%, transparent) !important;
  border-color: var(--pri) !important;
}}

/* ===== Orange accents ===== */
.stMultiSelect [data-baseweb="tag"] {{
  background: var(--pri) !important; border-color: var(--pri) !important; color: #0b1020 !important;
}}
div[role="checkbox"][aria-checked="true"] {{
  background-color: var(--pri) !important; border-color: var(--pri) !important;
}}
.stButton button {{
  background: var(--pri) !important; color: #0b1020 !important;
  border: 1px solid color-mix(in srgb, var(--pri) 70%, white 10%) !important;
  border-radius: 12px !important;
}}
.stSlider [role="slider"] {{ background: var(--pri) !important; }}
.stSlider > div > div > div > div {{ background: color-mix(in srgb, var(--pri) 55%, #ffffff 10%) !important; }}

/* ===== Tabs ===== */
.stTabs [role="tablist"] {{ border-bottom: 1px solid rgba(255,255,255,.12); margin-bottom:.6rem; }}
.stTabs [role="tab"] {{ padding-bottom: 10px !important; gap:.5rem; }}
.stTabs [role="tab"][aria-selected="true"] {{
  box-shadow: inset 0 -3px 0 0 var(--pri);
  color: var(--pri) !important;
}}

/* ===== Heatmaps ===== */
figure, .stImage img {{ border-radius: 16px; }}
canvas {{ border-radius: 16px; }}
.stDataFrame [data-baseweb="table"]{{ border-radius:14px; overflow:hidden; }}

#MainMenu, footer {{visibility: hidden;}}
</style>

<div class="bg-clouds"></div>
<div class="bg-noise"></div>
""",
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str):
    st.markdown(
        """
    <div class="glass header">
    <div style="display:flex;align-items:center;gap:10px;">
        <span style="font-size:28px">🔥</span>
        <h1 style="margin:0;font-weight:800;font-size:28px">Irmo Fire Station Demand Prediction</h1>
    </div>
    <div style="opacity:.85;margin-top:6px;font-size:0.95rem;">
        Hourly seasonality • Weather impacts • Scenario forecasts
    </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def glass_open(title: str | None = None, right_text: str | None = None):
    st.markdown(
        f"""
        <div class="glass">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
            <h3 style="margin:0;">{title or ''}</h3>
            <span style="opacity:.75;font-size:0.85rem;">{right_text or ''}</span>
          </div>
        """,
        unsafe_allow_html=True,
    )


def glass_close():
    st.markdown("</div>", unsafe_allow_html=True)


# Helper: show default dataset as a file box (to mimic uploaded look) 
def show_default_filebox(filename, size_kb):
    st.sidebar.markdown(
        f"""
        <div style="
            margin-top:8px;
            padding:12px 14px;
            background:rgba(255,255,255,0.06);
            border:1px solid rgba(255,255,255,0.15);
            border-radius:12px;
            display:flex;
            align-items:center;
            gap:12px;
        ">
            <div style="font-size:22px;">📄</div>
            <div style="flex-grow:1;">
                <div style="font-weight:600; color:#fff; font-size:14px;">{filename}</div>
                <div style="opacity:0.7; font-size:12px;">{size_kb} KB</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# Apply the skin and hero header
inject_skin()
hero(
    "Irmo Fire Station Demand Prediction",
    "Hourly seasonality • Weather impacts • Scenario forecasts",
)



# Helpers (data prep & plotting)

def ensure_dt(s):
    return pd.to_datetime(s, errors="coerce")


def to_localize_or_convert(series, tz=LOCAL_TZ):
    if series.dt.tz is None:
        return series.dt.tz_localize(tz)
    else:
        return series.dt.tz_convert(tz)


def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))


def seasonal_table(df, y_col="count"):
    tbl = (
        df.groupby(["dow", "hour"])[y_col]
        .mean()
        .rename("seasonal_avg")
        .reset_index()
    )
    fallback = df[y_col].mean()
    return tbl, fallback


def add_time_parts(df):
    df["year"] = df["timestamp_local"].dt.year
    df["month"] = df["timestamp_local"].dt.month
    df["dow"] = df["timestamp_local"].dt.dayofweek
    df["hour"] = df["timestamp_local"].dt.hour
    return df


def add_cyclical(df):
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    return df


def add_lags_rolls(df):
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    for h in [1, 2, 24]:
        df[f"count_lag_{h}h"] = df["count"].shift(h)
    df["count_roll_6h"] = df["count"].rolling(6, min_periods=1).mean()
    df["count_roll_24h"] = df["count"].rolling(24, min_periods=1).mean()
    return df


def build_feature_set_counts(df, use_weather=True):
    df = add_time_parts(df.copy())
    df = add_lags_rolls(df)
    df = add_cyclical(df)
    base = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "count_lag_1h",
        "count_lag_2h",
        "count_lag_24h",
        "count_roll_6h",
        "count_roll_24h",
    ]
    weather = ["temp", "rhum", "prcp", "wspd", "pres"] if use_weather else []
    feats = base + weather
    df = df.dropna(
        subset=["count_lag_1h", "count_lag_2h", "count_lag_24h"]
    )
    return df, feats


def bin_labels(temp_lo, temp_hi, rain_med):
    temp_labels = [
        f"Low (<{temp_lo}°C)",
        f"Med ({temp_lo}–{temp_hi}°C)",
        f"High (>{temp_hi}°C)",
    ]
    rain_labels = [
        "Low (0 mm)",
        f"Med (1–{int(rain_med)} mm)",
        f"High (>{int(rain_med)} mm)",
    ]
    return temp_labels, rain_labels


def representative_weather_for_bin(
    train_df, temp_bin_label, rain_bin_label, temp_lo, temp_hi, rain_med
):
    tbin = pd.cut(
        train_df["temp"],
        [-1e9, temp_lo, temp_hi, 1e9],
        labels=[
            f"Low (<{temp_lo}°C)",
            f"Med ({temp_lo}–{temp_hi}°C)",
            f"High (>{temp_hi}°C)",
        ],
    )
    rbin = pd.cut(
        train_df["prcp"],
        [-1e9, 0, rain_med, 1e9],
        labels=[
            "Low (0 mm)",
            f"Med (1–{int(rain_med)} mm)",
            f"High (>{int(rain_med)} mm)",
        ],
    )
    sub = train_df.assign(temp_bin=tbin, rain_bin=rbin)
    pool = sub[
        (sub["temp_bin"] == temp_bin_label)
        & (sub["rain_bin"] == rain_bin_label)
    ]
    if len(pool) < 25:
        pool = train_df
    vals = {
        "temp": float(pool["temp"].median(skipna=True)),
        "prcp": float(pool["prcp"].median(skipna=True)),
        "rhum": float(pool["rhum"].median(skipna=True)),
        "wspd": float(pool["wspd"].median(skipna=True)),
        "pres": float(pool["pres"].median(skipna=True)),
    }
    for k, v in vals.items():
        if np.isnan(v):
            if k == "temp":
                vals[k] = float(train_df["temp"].median(skipna=True))
            elif k == "prcp":
                vals[k] = 0.0
            else:
                vals[k] = float(train_df[k].median(skipna=True))
    return vals


def seed_state_from_tail_counts(df):
    tail = df.sort_values("timestamp_utc").iloc[-24:].copy()
    if tail.empty:
        return {
            "recent_counts": [0.0] * 24,
            "roll_6h": 0.0,
            "roll_24h": 0.0,
        }
    return {
        "recent_counts": tail["count"].tolist(),
        "roll_6h": float(tail["count"].tail(6).mean()),
        "roll_24h": float(tail["count"].mean()),
    }


def step_features(ts_local, state, wfix):
    dow = ts_local.dayofweek
    hour = ts_local.hour
    return {
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "count_lag_1h": state["recent_counts"][-1],
        "count_lag_2h": (
            state["recent_counts"][-2]
            if len(state["recent_counts"]) >= 2
            else state["recent_counts"][-1]
        ),
        "count_lag_24h": state["recent_counts"][0],
        "count_roll_6h": state["roll_6h"],
        "count_roll_24h": state["roll_24h"],
        "temp": wfix["temp"],
        "rhum": wfix["rhum"],
        "prcp": wfix["prcp"],
        "wspd": wfix["wspd"],
        "pres": wfix["pres"],
    }


def forecast_week_weather_scenario(
    merged_df,
    train_months,
    temp_bin_label,
    rain_bin_label,
    temp_lo,
    temp_hi,
    rain_med,
):
    df = merged_df.copy().sort_values("timestamp_utc")
    df = add_time_parts(df)
    df = add_lags_rolls(df).dropna(
        subset=["count_lag_1h", "count_lag_2h", "count_lag_24h"]
    )
    df = add_cyclical(df)

    train_df = df[
        (df["year"] == 2025) & (df["month"].isin(train_months))
    ].copy()
    FEATURES = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "count_lag_1h",
        "count_lag_2h",
        "count_lag_24h",
        "count_roll_6h",
        "count_roll_24h",
        "temp",
        "rhum",
        "prcp",
        "wspd",
        "pres",
    ]
    rf = RandomForestRegressor(
        n_estimators=700, random_state=42, n_jobs=-1
    ).fit(train_df[FEATURES], train_df["count"])

    wfix = representative_weather_for_bin(
        train_df, temp_bin_label, rain_bin_label, temp_lo, temp_hi, rain_med
    )

    last_ts_local = df["timestamp_local"].iloc[-1]
    future_times = [
        last_ts_local + pd.Timedelta(hours=h) for h in range(1, 7 * 24 + 1)
    ]
    state = seed_state_from_tail_counts(df)
    preds = []
    for ts in future_times:
        Xrow = pd.DataFrame([step_features(ts, state, wfix)])[FEATURES]
        yhat = float(rf.predict(Xrow)[0])
        yhat = max(yhat, 0.0)
        preds.append((ts, yhat))
        state["recent_counts"].append(yhat)
        if len(state["recent_counts"]) > 24:
            state["recent_counts"] = state["recent_counts"][-24:]
        state["roll_6h"] = float(np.mean(state["recent_counts"][-6:]))
        state["roll_24h"] = float(
            np.mean(state["recent_counts"][-24:])
        )

    fut = pd.DataFrame(preds, columns=["timestamp_local", "pred"])
    fut["dow"] = fut["timestamp_local"].dt.dayofweek
    fut["hour"] = fut["timestamp_local"].dt.hour
    mat = (
        fut.groupby(["dow", "hour"])["pred"]
        .mean()
        .reindex(pd.MultiIndex.from_product([range(7), range(24)]))
        .unstack(1)
        .fillna(0.0)
    )
    return mat, wfix


def pivot_dow_hour(df, value_col):
    g = (
        df.groupby(["hour", "dow"])[value_col]
        .mean()
        .reindex(pd.MultiIndex.from_product([range(24), range(7)]))
        .unstack(1)
    )
    g.columns = DOW_NAMES
    g.index.name = "Hour of Day"
    return g


def heatmap_png(
    mat_df,
    title,
    cbar_label,
    fmt=".1f",
    cmap="Blues",
    annotate=True,
    vmax=None,
):
    """Return (buf, fig) where buf is PNG bytes for rounded-corner display via st.image."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        mat_df,
        ax=ax,
        annot=annotate,
        fmt=fmt,
        cmap=cmap,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": cbar_label},
        vmax=vmax,
    )
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day")
    ax.set_title(title, pad=12, weight="bold")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    buf.seek(0)
    return buf, fig


def show_chart(buf, caption=None):
    st.image(buf, caption=caption if caption else None)


def dl_button(fig, filename, label="⬇️ Download PNG"):
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=180, bbox_inches="tight")
    st.download_button(
        label, png.getvalue(), file_name=filename, mime="image/png"
    )


# Caching for I/O and merge
@st.cache_data(show_spinner=False)
def load_csv(file):
    return pd.read_csv(file)


@st.cache_data(show_spinner=False)
def merge_incidents_weather(inc_hourly, wx_sorted, tolerance=MERGE_TOL):
    merged = pd.merge_asof(
        inc_hourly.sort_values("timestamp_utc"),
        wx_sorted[
            [
                "timestamp_utc",
                "timestamp_local",
                "temp",
                "rhum",
                "prcp",
                "wspd",
                "pres",
            ]
        ],
        on="timestamp_utc",
        direction="nearest",
        tolerance=pd.Timedelta(tolerance),
    )
    merged = merged.dropna(subset=["temp", "rhum", "prcp"]).copy()
    merged = merged.rename(
        columns={"timestamp_local": "timestamp_local_weather"}
    )
    merged["timestamp_local"] = merged["timestamp_utc"].dt.tz_convert(
        LOCAL_TZ
    )
    return add_time_parts(merged)



# Sidebar Inputs (uploads + controls)

st.sidebar.header("Upload datasets (incident + weather)")
st.sidebar.markdown(
    "Upload both the **incident** and **weather** CSV files you want to analyze."
)

#  INCIDENT CSV 
st.sidebar.subheader("Incident CSV")
inc_uploaded = st.sidebar.file_uploader(
    "Upload Incident CSV",
    type=["csv"],
    label_visibility="collapsed",
    key="inc_uploader",
)

if inc_uploaded is not None:
    effective_inc_file = inc_uploaded
else:
    if DEFAULT_INC_PATH.exists():
        size_kb = round(DEFAULT_INC_PATH.stat().st_size / 1024, 1)
        show_default_filebox(DEFAULT_INC_PATH.name, size_kb)
        effective_inc_file = DEFAULT_INC_PATH
    else:
        effective_inc_file = None

# WEATHER CSV 
st.sidebar.subheader("Weather CSV")
wx_uploaded = st.sidebar.file_uploader(
    "Upload Weather CSV",
    type=["csv"],
    label_visibility="collapsed",
    key="wx_uploader",
)

if wx_uploaded is not None:
    effective_wx_file = wx_uploaded
else:
    if DEFAULT_WX_PATH.exists():
        size_kb = round(DEFAULT_WX_PATH.stat().st_size / 1024, 1)
        show_default_filebox(DEFAULT_WX_PATH.name, size_kb)
        effective_wx_file = DEFAULT_WX_PATH
    else:
        effective_wx_file = None

# Remaining sidebar controls
ts_col_choice = st.sidebar.selectbox(
    "Incident timestamp column",
    options=[
        "ALARM DATE TIME",
        "DISPATCH CREATED DATE",
        "1ST UNIT ON SCENE",
        "timestamp_local",
        "created_at",
    ],
    index=0,
)

#  Weather bin settings explanation 
st.sidebar.markdown("---")
st.sidebar.subheader("Weather bin thresholds")
st.sidebar.markdown(
    "These settings define how we group weather into **Low / Med / High** bins.\n\n"
    "- They are used in the **Weather Impact** heatmap generation(Rain × Temp)\n"

)

rain_med = st.sidebar.number_input(
    "Rain 'Med' upper bound (mm/hr)",
    1.0,
    20.0,
    value=5.0,
    step=1.0,
    help=(
        "Rainfall intensity used to separate Med vs High rain.\n"
        "0 mm = Low, 1–this value = Med, > this value = High in all rain-related plots."
    ),
)
temp_lo = st.sidebar.number_input(
    "Temp 'Low' < (°C)",
    -20,
    30,
    value=20,
    step=1,
    help=(
        "Lower temperature threshold.\n"
        "Below this = Low temperature bin; between this and 'Temp High' = Med."
    ),
)
temp_hi = st.sidebar.number_input(
    "Temp 'High' > (°C)",
    25,
    45,
    value=30,
    step=1,
    help=(
        "Upper temperature threshold.\n"
        "Above this = High temperature bin; between 'Temp Low' and this = Med."
    ),
)

train_months = st.sidebar.multiselect(
    "Train months (2025)",
    [3, 4, 5, 6, 7],
    default=[3, 4, 5, 6, 7],
    help="Historical months used to train the demand and response-time models.",
)
test_month = st.sidebar.selectbox(
    "Test month (2025)",
    options=[8],
    index=0,
    help="Held-out month used to evaluate model performance.",
)

# Persist annotation choice
if "show_anno" not in st.session_state:
    st.session_state.show_anno = True
show_annotations = st.sidebar.checkbox(
    "Show numbers on heatmaps",
    value=st.session_state.show_anno,
    help="If checked, each heatmap cell shows the numeric value on top of the color.",
)
st.session_state.show_anno = show_annotations

# Scenario selectors
temp_labels, rain_labels = bin_labels(temp_lo, temp_hi, rain_med)
st.sidebar.markdown("---")
st.sidebar.header("Weather Scenario (Counts)")
st.sidebar.markdown(
    "These dropdowns choose a **what-if weather scenario** for next week:\n\n"
    "- Pick a **Temperature bin** and **Rain bin** (Low / Med / High).\n"
    "- The model fixes weather at a representative value for that bin combination.\n"
    "- We then forecast **expected incident counts per hour** under that scenario."
)

sel_temp = st.sidebar.selectbox(
    "Temperature bin",
    options=temp_labels,
    index=1,
)
sel_rain = st.sidebar.selectbox(
    "Rain bin",
    options=rain_labels,
    index=0,
)

clicked = st.sidebar.button("Run")


# Helper to get display name for current effective file
def effective_name(eff):
    if eff is None:
        return "Not loaded"
    if hasattr(eff, "name"):
        return eff.name
    return Path(eff).name


inc_source_label = effective_name(effective_inc_file)
wx_source_label = effective_name(effective_wx_file)


# 
# Default heatmap (demo + from incidents)
# 
def default_example_heatmap():
    """Fallback synthetic pattern if we cannot build from data."""
    hours = np.arange(24)
    dows = np.arange(7)
    H, D = np.meshgrid(hours, dows, indexing="ij")

    base = 0.4 + 0.6 * np.exp(-((H - 17) ** 2) / (2 * 4.0**2))  # evening peak
    base += 0.15 * ((dows / 6)[None, :])  # slightly higher on weekend
    grid = np.clip(base, 0, None)

    df = pd.DataFrame(grid, index=hours, columns=DOW_NAMES)
    df.index.name = "Hour of Day"
    return df


def build_naive_heatmap_from_incidents(inc_file):
    """
    Build Next-Week Forecast (Naive Seasonal) heatmap directly from the
    incident dataset (no weather needed). Returns a 24x7 DataFrame or None.
    """
    try:
        inc0 = load_csv(inc_file)
        if ts_col_choice not in inc0.columns:
            return None

        # Parse timestamps and resample to hourly counts
        inc0[ts_col_choice] = ensure_dt(inc0[ts_col_choice])
        inc0 = inc0.dropna(subset=[ts_col_choice]).copy()
        inc0["timestamp_local"] = to_localize_or_convert(
            inc0[ts_col_choice], tz=LOCAL_TZ
        )
        inc0["timestamp_utc"] = inc0["timestamp_local"].dt.tz_convert("UTC")

        inc_hourly0 = (
            inc0.set_index("timestamp_utc")
               .assign(count=1)
               .resample("H")["count"]
               .sum()
               .reset_index()
        )
        inc_hourly0["timestamp_local"] = inc_hourly0["timestamp_utc"].dt.tz_convert(LOCAL_TZ)

        df_tp = add_time_parts(inc_hourly0.copy())

        # Prefer the selected train_months in 2025; fallback to all data if empty
        mask = (df_tp["year"] == 2025) & (df_tp["month"].isin(train_months))
        if mask.any():
            df_used = df_tp[mask].copy()
        else:
            df_used = df_tp.copy()

        season_tbl, _ = seasonal_table(df_used, y_col="count")
        season_mat = (
            season_tbl.pivot(index="hour", columns="dow", values="seasonal_avg")
                      .reindex(index=range(24), columns=range(7))
        )
        season_mat.columns = DOW_NAMES
        season_mat.index.name = "Hour of Day"
        return season_mat
    except Exception:
        # If anything goes wrong, we’ll fall back to the demo heatmap
        return None



# Landing layout: heatmap LEFT, Status & Instructions RIGHT

if not clicked:
    heatmap_df = None
    if effective_inc_file is not None:
        heatmap_df = build_naive_heatmap_from_incidents(effective_inc_file)

    if heatmap_df is None:
        heatmap_df = default_example_heatmap()
        title = "Example Weekly Demand Pattern (Demo)"
        caption_text = (
            "Demo weekly pattern. Once datasets are available, "
            "click Run to see the Irmo Naive Seasonal forecast."
        )
    else:
        title = "Next-Week Forecast (Naive Seasonal): Avg Incidents"
        caption_text = (
            "Naive weekly demand pattern estimated from the current incident dataset. "
            "Use the sidebar to adjust train months and click Run for "
            "full scenario forecasts, response-time analysis, and model metrics."
        )

    buf_demo, fig_demo = heatmap_png(
        mat_df=heatmap_df,
        title=title,
        cbar_label="Avg incidents / hour",
        fmt=".2f",
        cmap="Blues",
        annotate=show_annotations,
    )

    col_left, col_right = st.columns([2.3, 1])

    with col_left:
        # Highlighted instructions box
        glass_open("Default Heatmap (Naive Seasonal)")

        st.markdown(
            """
            <div style='
                background: rgba(255,255,255,0.06);
                border: 1px solid rgba(255,255,255,0.18);
                padding: 18px 20px;
                border-radius: 16px;
                margin-bottom: 14px;
                line-height: 1.58;
                font-size: 16px;
            '>
                <b>This heatmap shows next-week forecast</b> of average hourly incidents
                based only on historical patterns.
                <br><br>
                To explore 
                <span style='color:#4da6ff; font-weight:600;'>weather-impact forecasting</span> 
                and 
                <span style='color:#ff4d4d; font-weight:600;'>response-time forecasting</span>, 
                use the 
                <span style='color:#ff7a1a; font-weight:700;'>left sidebar</span> 
                to upload datasets, adjust settings, and click 
                <span style='color:#ff7a1a; font-weight:700;'>Run</span>.
            </div>
            """,
            unsafe_allow_html=True
        )

        show_chart(buf_demo, caption=caption_text)
        dl_button(fig_demo, "default_naive_seasonal_heatmap.png")
        glass_close()



    with col_right:
        if effective_inc_file is not None and effective_wx_file is not None:
            body_md = f"""
**Status & Instructions**

- Datasets detected:  
  • Incident → `{inc_source_label}`  
  • Weather → `{wx_source_label}`  

- Review settings in the sidebar (timestamp column, train/test months, scenario).  
- Click **Run** to compute Irmo heatmaps, response-time analysis, and model metrics.

To try a different dataset later, just upload new CSV files in the sidebar.
"""
        else:
            body_md = """
**Status & Instructions**

- This app needs **both** an **incident CSV** and a **weather CSV**.  
- Place them as files and/or upload them in the sidebar.  
- Once both are available, click **Run**.

Uploaded or default datasets stay active until you replace them.
"""

        glass_open("Status & Instructions", right_text="")
        st.markdown(body_md)
        glass_close()

    st.stop()



# Main (clicked = True; require both effective files)

if effective_inc_file is None or effective_wx_file is None:
    st.error(
        "Both **incident** and **weather** datasets are required.\n\n"
        "Upload them in the sidebar and click Run ."
    )
    st.stop()

# LOAD (effective may be UploadedFile or Path – pd.read_csv handles both)
inc = load_csv(effective_inc_file)
wx = load_csv(effective_wx_file)

if ts_col_choice not in inc.columns:
    st.error(
        f"Selected timestamp column '{ts_col_choice}' not found in incidents.\n"
        f"Columns: {list(inc.columns)}"
    )
    st.stop()

# INCIDENTS → hourly counts
inc[ts_col_choice] = ensure_dt(inc[ts_col_choice])
inc = inc.dropna(subset=[ts_col_choice]).copy()
inc["timestamp_local"] = to_localize_or_convert(inc[ts_col_choice], tz=LOCAL_TZ)
inc["timestamp_utc"] = inc["timestamp_local"].dt.tz_convert("UTC")

inc_hourly = (
    inc.set_index("timestamp_utc")
    .assign(count=1)
    .resample("H")["count"]
    .sum()
    .reset_index()
)
inc_hourly["timestamp_local"] = inc_hourly["timestamp_utc"].dt.tz_convert(
    LOCAL_TZ
)

# WEATHER tz handling
cols = list(wx.columns)
has_utc = "timestamp_utc" in cols
has_loc = "timestamp_local" in cols


def _to_dt_utc(s):
    return pd.to_datetime(s, errors="coerce", utc=True)


def _to_dt_local(s, tz=LOCAL_TZ):
    s = pd.to_datetime(s, errors="coerce")
    if s.dt.tz is None:
        s = s.dt.tz_localize(tz)
    else:
        s = s.dt.tz_convert(tz)
    return s


if not has_utc and not has_loc:
    st.error("Weather CSV needs 'timestamp_utc' or 'timestamp_local'.")
    st.stop()

if has_utc:
    wx["timestamp_utc"] = _to_dt_utc(wx["timestamp_utc"])
    if not has_loc:
        wx["timestamp_local"] = wx["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    else:
        wx["timestamp_local"] = _to_dt_local(
            wx["timestamp_local"], tz=LOCAL_TZ
        )
else:
    wx["timestamp_local"] = _to_dt_local(
        wx["timestamp_local"], tz=LOCAL_TZ
    )
    wx["timestamp_utc"] = wx["timestamp_local"].dt.tz_convert("UTC")

for c in ["temp", "rhum", "prcp", "wspd", "pres"]:
    if c not in wx.columns:
        wx[c] = np.nan

# MERGE
wx_sorted = wx.sort_values("timestamp_utc")
merged = merge_incidents_weather(inc_hourly, wx_sorted, tolerance=MERGE_TOL)

#  KPI helpers 
today = pd.Timestamp.now(tz=LOCAL_TZ).date()
today_calls = int(
    inc_hourly["timestamp_local"].dt.date.eq(today).sum()
)

avg_response_txt = "—"
hr_avg = merged.groupby("hour")["count"].mean()
if not hr_avg.empty:
    peak_hour = int(hr_avg.idxmax())
    peak_hour_txt = f"{peak_hour:02d}:00"
else:
    peak_hour_txt = "—"

# Sticky tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📦 Data & Merge",
        "📊 Demand (Counts)",
        "⏱️ Response Time",
        "🧪 Model Eval (Counts)",
    ]
)

# TAB 1 — Data preview & dataset details
with tab1:
    glass_open(
        "Data & Merge — Dataset Overview",
        right_text=f"Incident: {inc_source_label} • Weather: {wx_source_label}",
    )
    try:
        inc_start = inc_hourly["timestamp_local"].min()
        inc_end = inc_hourly["timestamp_local"].max()
        wx_start = wx["timestamp_local"].min()
        wx_end = wx["timestamp_local"].max()
        st.markdown(
            f"""
**Incident dataset**  
• Rows: `{len(inc):,}` raw incidents  
• Hourly bins: `{len(inc_hourly):,}`  
• Time range (local): `{inc_start}` → `{inc_end}`  

**Weather dataset**  
• Rows: `{len(wx):,}`  
• Time range (local): `{wx_start}` → `{wx_end}`
"""
        )
    except Exception:
        st.caption(
            "Dataset summary not available (timestamps missing)."
        )

    st.subheader("Incidents — hourly")
    st.dataframe(inc_hourly.head(), use_container_width=True)
    st.subheader("Weather — sample")
    st.dataframe(wx.head(), use_container_width=True)
    st.subheader("Merged (counts + weather)")
    st.dataframe(merged.head(), use_container_width=True)
    glass_close()

# TAB 2 — Demand (Counts)
with tab2:
    # 2A: Naive seasonal (hour x day)
    season_tbl, _ = seasonal_table(
        merged[
            (merged["year"] == 2025)
            & (merged["month"].isin(train_months))
        ],
        y_col="count",
    )
    season_mat = (
        season_tbl.pivot(
            index="hour", columns="dow", values="seasonal_avg"
        )
        .reindex(index=range(24), columns=range(7))
    )
    season_mat.columns = DOW_NAMES
    buf_naive, fig_naive = heatmap_png(
        mat_df=season_mat,
        title="Next-Week Forecast (Naive Seasonal): Avg Incidents",
        cbar_label="Avg incidents / hour",
        fmt=".2f",
        cmap="Blues",
        annotate=show_annotations,
    )
    glass_open("Next-Week Forecast (Naive Seasonal)")
    show_chart(buf_naive)
    dl_button(fig_naive, "naive_seasonal_heatmap.png")
    glass_close()

    # 2B: Weather-impact (counts): rain × temp
    temp_bin = pd.cut(
        merged["temp"],
        [-1e9, temp_lo, temp_hi, 1e9],
        labels=[
            f"Low (<{temp_lo}°C)",
            f"Med ({temp_lo}–{temp_hi}°C)",
            f"High (>{temp_hi}°C)",
        ],
    )
    rain_bin = pd.cut(
        merged["prcp"],
        [-1e9, 0, rain_med, 1e9],
        labels=[
            "Low (0 mm)",
            f"Med (1–{int(rain_med)} mm)",
            f"High (>{int(rain_med)} mm)",
        ],
    )
    impact_counts = (
        merged.assign(temp_bin=temp_bin, rain_bin=rain_bin)
        .groupby(["rain_bin", "temp_bin"])["count"]
        .mean()
        .unstack("temp_bin")
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(
        impact_counts,
        annot=show_annotations,
        fmt=".2f",
        cmap="Blues",
        cbar_kws={"label": "Avg incidents/hour"},
        linewidths=0.3,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(
        "Weather Impact (Counts): Avg Incidents by Rain × Temp",
        weight="bold",
    )
    ax.set_xlabel("Temperature bin")
    ax.set_ylabel("Rain bin")
    fig.tight_layout()
    png_imp = io.BytesIO()
    fig.savefig(
        png_imp, format="png", dpi=180, bbox_inches="tight"
    )
    png_imp.seek(0)

    glass_open("Weather Impact (Counts)")
    show_chart(png_imp)
    dl_button(fig, "weather_impact_counts.png")
    glass_close()

    # 2C: Scenario forecast (RF, fixed weather)
    mat_scn, wfix = forecast_week_weather_scenario(
        merged_df=merged,
        train_months=train_months,
        temp_bin_label=sel_temp,
        rain_bin_label=sel_rain,
        temp_lo=temp_lo,
        temp_hi=temp_hi,
        rain_med=rain_med,
    )
    mat_scn_df = pd.DataFrame(
        mat_scn.values, index=range(7), columns=range(24)
    )
    mat_scn_df.index.name = "dow"
    mat_scn_df = mat_scn_df.T
    mat_scn_df.columns = DOW_NAMES
    buf_scn, fig_scn = heatmap_png(
        mat_df=mat_scn_df,
        title=f"Scenario Forecast: {sel_rain} × {sel_temp}",
        cbar_label="Pred incidents / hour",
        fmt=".2f",
        cmap="Blues",
        annotate=show_annotations,
    )
    glass_open(
        f"Next Week Weather Scenario Forecast — {sel_rain} × {sel_temp}"
    )
    show_chart(
        buf_scn,
        caption=(
            f"Representative weather → temp {wfix['temp']:.1f}°C, "
            f"rain {wfix['prcp']:.1f} mm/hr, humidity {wfix['rhum']:.0f}%, "
            f"wind {wfix['wspd']:.1f} m/s, pressure {wfix['pres']:.0f} hPa."
        ),
    )
    dl_button(fig_scn, "scenario_counts_heatmap.png")
    glass_close()

# TAB 3 — Response Time
with tab3:
    glass_open("Compute Response Time")
    if "1ST UNIT ON SCENE" not in inc.columns:
        st.warning(
            "Column '1ST UNIT ON SCENE' not found in incidents — response time cannot be computed."
        )
        glass_close()
    else:
        inc_rt = inc[
            [ts_col_choice, "1ST UNIT ON SCENE"]
        ].copy()
        inc_rt.rename(
            columns={
                ts_col_choice: "alarm_dt",
                "1ST UNIT ON SCENE": "scene_dt",
            },
            inplace=True,
        )
        inc_rt["alarm_dt"] = ensure_dt(inc_rt["alarm_dt"])
        inc_rt["scene_dt"] = ensure_dt(inc_rt["scene_dt"])

        if "DISPATCH CREATED DATE" in inc.columns:
            missing_scene = inc_rt["scene_dt"].isna()
            inc_rt.loc[missing_scene, "scene_dt"] = ensure_dt(
                inc.loc[missing_scene, "DISPATCH CREATED DATE"]
            )

        inc_rt = inc_rt.dropna(
            subset=["alarm_dt", "scene_dt"]
        ).copy()
        inc_rt["alarm_local"] = to_localize_or_convert(
            inc_rt["alarm_dt"], tz=LOCAL_TZ
        )
        inc_rt["scene_local"] = to_localize_or_convert(
            inc_rt["scene_dt"], tz=LOCAL_TZ
        )
        inc_rt["alarm_utc"] = inc_rt["alarm_local"].dt.tz_convert(
            "UTC"
        )

        inc_rt["response_min"] = (
            inc_rt["scene_local"] - inc_rt["alarm_local"]
        ).dt.total_seconds() / 60.0
        inc_rt = inc_rt[
            (inc_rt["response_min"] > 0)
            & (inc_rt["response_min"] <= 60)
        ].copy()

        wx_small = wx.sort_values("timestamp_utc")[
            ["timestamp_utc", "temp", "rhum", "prcp", "wspd", "pres"]
        ]
        inc_rt = pd.merge_asof(
            inc_rt.sort_values("alarm_utc"),
            wx_small,
            left_on="alarm_utc",
            right_on="timestamp_utc",
            direction="nearest",
            tolerance=pd.Timedelta(MERGE_TOL),
        ).dropna(subset=["temp", "rhum", "prcp"])

        inc_rt["alarm_local"] = inc_rt["alarm_utc"].dt.tz_convert(
            LOCAL_TZ
        )
        inc_rt["dow"] = inc_rt["alarm_local"].dt.dayofweek
        inc_rt["hour"] = inc_rt["alarm_local"].dt.hour
        inc_rt["year"] = inc_rt["alarm_local"].dt.year
        inc_rt["month"] = inc_rt["alarm_local"].dt.month

        st.caption(f"Response-time samples: {len(inc_rt):,}")
        glass_close()

        # 3A: Weather impact on response
        temp_bin_rt = pd.cut(
            inc_rt["temp"],
            [-1e9, temp_lo, temp_hi, 1e9],
            labels=[
                f"Low (<{temp_lo}°C)",
                f"Med ({temp_lo}–{temp_hi}°C)",
                f"High (>{temp_hi}°C)",
            ],
        )
        rain_bin_rt = pd.cut(
            inc_rt["prcp"],
            [-1e9, 0, rain_med, 1e9],
            labels=[
                "Low (0 mm)",
                f"Med (1–{int(rain_med)} mm)",
                f"High (>{int(rain_med)} mm)",
            ],
        )
        impact_rt = (
            inc_rt.assign(temp_bin=temp_bin_rt, rain_bin=rain_bin_rt)
            .groupby(["rain_bin", "temp_bin"])["response_min"]
            .mean()
            .unstack("temp_bin")
        )
        fig_rt1, ax = plt.subplots(figsize=(8, 4.2))
        sns.heatmap(
            impact_rt,
            annot=show_annotations,
            fmt=".1f",
            cmap="YlOrRd",
            cbar_kws={"label": "Response time (min)"},
            linewidths=0.3,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(
            "Avg Response Time (min) by Rain × Temp", weight="bold"
        )
        ax.set_xlabel("Temperature bin")
        ax.set_ylabel("Rain bin")
        fig_rt1.tight_layout()
        buf_rt1 = io.BytesIO()
        fig_rt1.savefig(
            buf_rt1, format="png", dpi=180, bbox_inches="tight"
        )
        buf_rt1.seek(0)

        glass_open("Weather Impact (Response Time)")
        show_chart(buf_rt1)
        dl_button(fig_rt1, "weather_impact_response_time.png")
        glass_close()

        # 3B: Day × Hour grid
        rt_dayhour = pivot_dow_hour(
            inc_rt, value_col="response_min"
        )
        buf_rt2, fig_rt2 = heatmap_png(
            mat_df=rt_dayhour,
            title="Avg Response Time (min) by Day × Hour",
            cbar_label="Response time (min)",
            fmt=".1f",
            cmap="YlOrRd",
            annotate=show_annotations,
        )
        glass_open("Avg Response Time by Day × Hour")
        show_chart(buf_rt2)
        dl_button(fig_rt2, "response_time_day_hour.png")
        glass_close()

        # 3C: Modeling response time (Aug hold-out)
        glass_open("Modeling Response Time (Aug hold-out)")
        X_all = inc_rt.copy()
        X_all["hour_sin"] = np.sin(
            2 * np.pi * X_all["hour"] / 24
        )
        X_all["hour_cos"] = np.cos(
            2 * np.pi * X_all["hour"] / 24
        )
        X_all["dow_sin"] = np.sin(
            2 * np.pi * X_all["dow"] / 7
        )
        X_all["dow_cos"] = np.cos(
            2 * np.pi * X_all["dow"] / 7
        )
        FEATURES_RT = [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "temp",
            "rhum",
            "prcp",
            "wspd",
            "pres",
        ]
        train_rt = X_all[
            (X_all["year"] == 2025)
            & (X_all["month"].isin(train_months))
        ].copy()
        test_rt = X_all[
            (X_all["year"] == 2025)
            & (X_all["month"] == test_month)
        ].copy()

        if train_rt.empty or test_rt.empty:
            st.info(
                "Not enough incident-level response-time data in the selected months."
            )
        else:
            models_rt = {
                "TweedieRegressor(power=1.5)": TweedieRegressor(
                    power=1.5, alpha=0.001, max_iter=5000
                ),
                "RandomForestRegressor": RandomForestRegressor(
                    n_estimators=500,
                    random_state=42,
                    n_jobs=-1,
                ),
            }
            rows_rt = []
            for name, model in models_rt.items():
                model.fit(
                    train_rt[FEATURES_RT], train_rt["response_min"]
                )
                pred = model.predict(test_rt[FEATURES_RT])
                rows_rt.append(
                    (
                        name,
                        mean_absolute_error(
                            test_rt["response_min"], pred
                        ),
                        rmse(test_rt["response_min"], pred),
                    )
                )
            rt_df = pd.DataFrame(
                rows_rt, columns=["Model", "MAE (min)", "RMSE (min)"]
            ).sort_values("RMSE (min)")
            st.dataframe(rt_df, use_container_width=True)
        glass_close()

# TAB 4 — Model Eval (Counts)
with tab4:
    glass_open(
        "Model Evaluation on Held-out Month (Aug 2025)",
        right_text="Training on Mar–Jul 2025",
    )
    train_df = merged[
        (merged["year"] == 2025)
        & (merged["month"].isin(train_months))
    ].copy()
    test_df = merged[
        (merged["year"] == 2025)
        & (merged["month"] == test_month)
    ].copy()
    if train_df.empty or test_df.empty:
        st.warning(
            "Train or test split is empty. Check your months / data range."
        )
    else:
        tr_feat, FEATURES = build_feature_set_counts(
            train_df, use_weather=True
        )
        te_feat, _ = build_feature_set_counts(
            test_df, use_weather=True
        )
        X_train, y_train = tr_feat[FEATURES], tr_feat[
            "count"
        ].astype(float)
        X_test, y_test = te_feat[FEATURES], te_feat[
            "count"
        ].astype(float)

        season_tbl_eval, fallback_eval = seasonal_table(
            train_df, y_col="count"
        )
        y_pred_naive = pd.merge(
            te_feat[["dow", "hour"]],
            season_tbl_eval,
            on=["dow", "hour"],
            how="left",
        )["seasonal_avg"].fillna(fallback_eval)
        mae_naive = mean_absolute_error(y_test, y_pred_naive)
        rmse_naive = rmse(y_test, y_pred_naive)

        models = {
            "PoissonRegressor": PoissonRegressor(
                alpha=0.01, max_iter=2000
            ),
            "TweedieRegressor(power=1.5)": TweedieRegressor(
                power=1.5, alpha=0.001, max_iter=5000
            ),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=600,
                random_state=42,
                n_jobs=-1,
            ),
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
                random_state=42
            ),
            "GradientBoostingRegressor": GradientBoostingRegressor(
                random_state=42
            ),
        }

        rows = [("Naive seasonal", mae_naive, rmse_naive)]
        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                rows.append(
                    (
                        name,
                        mean_absolute_error(y_test, y_pred),
                        rmse(y_test, y_pred),
                    )
                )
            except Exception as e:
                rows.append((f"{name} (failed)", np.nan, np.nan))
                st.warning(f"{name} failed: {e}")

        metrics_df = pd.DataFrame(
            rows, columns=["Model", "MAE", "RMSE"]
        ).sort_values("RMSE")
        st.dataframe(metrics_df, use_container_width=True)
    glass_close()


# Downloads
glass_open("Downloads — Irmo Fire Station")
merged_buf = io.StringIO()
merged.to_csv(merged_buf, index=False)
st.download_button(
    "Download merged counts+weather CSV",
    merged_buf.getvalue(),
    file_name="merged_incidents_weather_hourly.csv",
    mime="text/csv",
)
glass_close()
