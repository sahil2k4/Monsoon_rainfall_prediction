"""
Indian Monsoon Rainfall: Analysis & Forecast Dashboard
Author: Santosh Bopche
Run:    streamlit run RainFall.py
Data:   rainfaLLIndia.csv (same folder, or in ./data/), or upload it in the app.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

_PAGE_CONFIG = dict(
    page_title="Monsoon Rainfall Dashboard | India",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/sahil2k4/RainFall_Prediction",
        "Report a bug": "https://github.com/sahil2k4/RainFall_Prediction/issues",
        "About": "Monsoon rainfall analysis and forecasting for India's meteorological subdivisions.",
    },
)
try:
    st.set_page_config(page_icon=":material/water_drop:", **_PAGE_CONFIG)
except Exception:  # older Streamlit without Material icon support
    st.set_page_config(**_PAGE_CONFIG)

# ----------------------------------------------------------------------------
# Constants and palette
# ----------------------------------------------------------------------------
MONTHS = ["JUN", "JUL", "AUG", "SEP"]
MONTH_NAMES = {"JUN": "June", "JUL": "July", "AUG": "August", "SEP": "September"}
TARGET = "JUN-SEP"
FEATURES = ["YEAR", "LAG_1", "LAG_2", "LAG_3", "ROLL_5", "REGION"]
FEATURE_LABELS = {
    "YEAR": "Year (long-term drift)",
    "LAG_1": "Rainfall 1 year earlier",
    "LAG_2": "Rainfall 2 years earlier",
    "LAG_3": "Rainfall 3 years earlier",
    "ROLL_5": "Average of previous 5 years",
    "REGION": "Region",
}

INK = "#12263A"
BLUE = "#1F6FB2"
TEAL = "#16897F"
OCHRE = "#C98A1B"
RUST = "#B5472F"
SERIES = [BLUE, OCHRE, TEAL, RUST, "#6B5B95", "#4B6A88"]
CATEGORY_COLOR = {"Excess": BLUE, "Normal": TEAL, "Deficient": OCHRE, "Scanty": RUST}

PLOT_CONFIG = {"displayModeBar": False, "responsive": True}
RAIN_SCALE = [[0, "#F1EEE6"], [0.3, "#A9CBE2"], [0.65, "#1F6FB2"], [1, "#12263A"]]
DIVERGE_SCALE = [[0, RUST], [0.5, "#F1EEE6"], [1, BLUE]]

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

/* Apply the font to text elements only, so Streamlit's icon font keeps working */
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="select"], .stApp [data-baseweb="tab"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.stApp { background: linear-gradient(180deg, #E9F1F6 0px, #F5F8FA 340px); color: #12263A; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #12263A; border-right: none; }
[data-testid="stSidebar"] * { color: #DCE7F0; }
[data-testid="stSidebar"] hr { border-color: #2A4560; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 14px; border-radius: 4px; width: 100%; cursor: pointer; border-left: 3px solid transparent;
    font-weight: 500; letter-spacing: .2px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.06); }
[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"],
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: rgba(255,255,255,.1); border-left-color: #5FB3A8; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div { width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
.brand-row { display: flex; align-items: center; gap: 12px; }
.brand { font-family: 'Fraunces', serif; font-size: 1.35rem; font-weight: 600; color: #FFFFFF; line-height: 1.25; }
.brand-sub { font-size: .82rem; color: #9DB4C8; margin-top: 4px; }
.side-note { font-size: .8rem; color: #9DB4C8; line-height: 1.5; }

/* Hero */
.hero { background: #FFFFFF; border: 1px solid #DCE6ED; border-radius: 8px; overflow: hidden; margin-bottom: 1.4rem; }
.hero-body { padding: 1.7rem 2rem 1.3rem 2rem; }
.hero h1 { font-family: 'Fraunces', serif; font-weight: 700; font-size: 2.6rem; line-height: 1.12; letter-spacing: -0.01em;
           margin: 0 0 .5rem 0; color: #12263A; padding: 0; border: none; }
.hero p { margin: 0; max-width: 62ch; color: #48627A; font-size: 1.02rem; line-height: 1.55; }
.stripes { display: flex; height: 54px; width: 100%; }
.stripes div { flex: 1; }
.stripes-cap { font-size: .78rem; color: #6B8196; padding: .55rem 2rem .8rem 2rem; border-top: 1px solid #EDF2F6; }

/* Page headings */
.page-title { font-family: 'Fraunces', serif; font-weight: 700; font-size: 1.9rem; color: #12263A; margin: .2rem 0 .2rem 0; }
.page-sub { color: #48627A; margin: 0 0 1.2rem 0; max-width: 70ch; line-height: 1.55; }
.sec { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.3rem; color: #12263A; margin: 1.8rem 0 .15rem 0; }
.sec-sub { color: #5B7389; font-size: .93rem; margin: 0 0 .7rem 0; }

/* Stat band: one continuous strip, not separate cards */
.statband { display: flex; flex-wrap: wrap; background: #FFFFFF; border: 1px solid #DCE6ED; border-radius: 8px; margin: .4rem 0 1rem 0; }
.stat { flex: 1 1 170px; padding: 1rem 1.3rem; border-left: 1px solid #E6EDF2; }
.stat:first-child { border-left: none; }
.stat-label { font-size: .84rem; color: #5B7389; margin-bottom: .2rem; }
.stat-value { font-family: 'Fraunces', serif; font-size: 1.65rem; font-weight: 600; color: #12263A; line-height: 1.2; }
.stat-note { font-size: .82rem; color: #6B8196; margin-top: .15rem; }
.bar-blue { box-shadow: inset 0 3px 0 #1F6FB2; } .bar-teal { box-shadow: inset 0 3px 0 #16897F; }
.bar-ochre { box-shadow: inset 0 3px 0 #C98A1B; } .bar-rust { box-shadow: inset 0 3px 0 #B5472F; }
.bar-ink { box-shadow: inset 0 3px 0 #12263A; }

/* Findings */
.finding { background: #FFFFFF; border: 1px solid #DCE6ED; border-left: 4px solid #1F6FB2; border-radius: 6px;
           padding: .9rem 1.1rem; height: 100%; }
.finding b { display: block; color: #12263A; margin-bottom: .2rem; }
.finding span { color: #48627A; font-size: .93rem; line-height: 1.5; }

/* Forecast result */
.result { background: #12263A; color: #FFFFFF; border-radius: 8px; padding: 1.5rem 1.8rem; margin: .6rem 0 1rem 0;
          display: flex; flex-wrap: wrap; gap: 1.5rem; align-items: center; justify-content: space-between; }
.result .r-label { color: #A9C0D3; font-size: .92rem; }
.result .r-value { font-family: 'Fraunces', serif; font-size: 3rem; font-weight: 700; line-height: 1.1; }
.result .r-value small { font-size: 1.2rem; font-weight: 500; color: #A9C0D3; }
.result .r-range { color: #DCE7F0; font-size: .95rem; margin-top: .2rem; }
.result .r-side { text-align: right; max-width: 320px; color: #DCE7F0; font-size: .95rem; line-height: 1.5; }
.badge { display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-weight: 600; font-size: .9rem;
         margin-bottom: .4rem; color: #FFFFFF; }

/* Tabs, inputs, buttons */
button[data-baseweb="tab"] { font-weight: 500; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    background: #1F6FB2; color: #FFFFFF; border: none; border-radius: 6px; font-weight: 600; padding: .55rem 1.2rem; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    background: #185C95; color: #FFFFFF; }
[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid #DCE6ED; border-radius: 8px; padding: .4rem; }
[data-testid="stDataFrame"] { border: 1px solid #DCE6ED; border-radius: 8px; }
.foot { text-align: center; color: #7A8FA2; font-size: .85rem; padding: 2rem 0 .5rem 0; }

@media (max-width: 700px) {
    .hero h1 { font-size: 1.7rem; } .hero-body { padding: 1.2rem; } .stripes-cap { padding: .5rem 1.2rem .8rem 1.2rem; }
    .result .r-side { text-align: left; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def page_header(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def section(title, subtitle=""):
    sub = f'<p class="sec-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<div class="sec">{title}</div>{sub}', unsafe_allow_html=True)


def stat_band(items):
    """items: list of (label, value, note, bar_class)."""
    cells = "".join(
        f'<div class="stat {bar}"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-note">{note}</div></div>'
        for label, value, note, bar in items
    )
    st.markdown(f'<div class="statband">{cells}</div>', unsafe_allow_html=True)


def finding(title, text):
    st.markdown(f'<div class="finding"><b>{title}</b><span>{text}</span></div>', unsafe_allow_html=True)


def style_fig(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color="#33495E", size=12),
        height=height,
        margin=dict(l=12, r=12, t=58 if title else 30, b=12),
        hoverlabel=dict(bgcolor="#12263A", font_color="#FFFFFF", bordercolor="#12263A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        colorway=SERIES,
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", font=dict(family="Fraunces, serif", size=17, color=INK)))
    fig.update_xaxes(gridcolor="#E6EDF2", zeroline=False, linecolor="#C9D6E0")
    fig.update_yaxes(gridcolor="#E6EDF2", zeroline=False, linecolor="#C9D6E0")
    return fig


def style_3d(fig, height=540, title=None, x="", y="", z="", aspect=(1.6, 1.0, 0.7), eye=(1.5, -1.6, 0.95)):
    axis = dict(backgroundcolor="#F3F7FA", gridcolor="#DCE6ED", showbackground=True, zerolinecolor="#DCE6ED",
                linecolor="#C9D6E0", tickfont=dict(size=11, color="#5B7389"))
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color="#33495E", size=12),
        height=height,
        margin=dict(l=0, r=90, t=56 if title else 8, b=10),
        hoverlabel=dict(bgcolor="#12263A", font_color="#FFFFFF", bordercolor="#12263A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
        scene=dict(
            xaxis=dict(title=x, **axis), yaxis=dict(title=y, **axis), zaxis=dict(title=z, **axis),
            aspectmode="manual", aspectratio=dict(x=aspect[0], y=aspect[1], z=aspect[2]),
            camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]), center=dict(x=0, y=0, z=-0.08)),
        ),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", font=dict(family="Fraunces, serif", size=17, color=INK)))
    return fig


def show_chart(fig, **kwargs):
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, **kwargs)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, **kwargs)


def show_table(frame, **kwargs):
    try:
        st.dataframe(frame, width="stretch", hide_index=True, **kwargs)
    except Exception:
        st.dataframe(frame, use_container_width=True, hide_index=True, **kwargs)


def lerp_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(round(x + (y - x) * t)):02x}" for x, y in zip(a, b))


def stripe_color(z):
    """z in [-1, 1]: dry (rust) -> average (light) -> wet (blue)."""
    z = max(-1.0, min(1.0, z))
    return lerp_color("#F1EEE6", BLUE, z) if z >= 0 else lerp_color("#F1EEE6", RUST, -z)


def trend_per_decade(years, values):
    if len(years) < 5:
        return np.nan
    return float(np.polyfit(years, values, 1)[0] * 10)


def imd_category(deviation_pct):
    """IMD-style classification of seasonal rainfall relative to the long-period average."""
    if deviation_pct >= 20:
        return "Excess"
    if deviation_pct > -20:
        return "Normal"
    if deviation_pct > -60:
        return "Deficient"
    return "Scanty"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def locate_csv():
    here = Path(__file__).resolve().parent
    names = ["rainfaLLIndia.csv", "rainfallIndia.csv", "rainfall_india.csv"]
    for base in (here, here / "data", Path.cwd(), Path.cwd() / "data"):
        for name in names:
            if (base / name).exists():
                return str(base / name)
    return None


@st.cache_data(show_spinner="Loading rainfall data...")
def read_csv(source):
    return pd.read_csv(source)


@st.cache_data(show_spinner=False)
def prepare_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    df = df.rename(columns={"SUBDIVISION": "Sub_Division"})
    required = ["Sub_Division", "YEAR", *MONTHS, TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    for col in ["YEAR", *MONTHS, TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required)
    df["YEAR"] = df["YEAR"].astype(int)
    df["Sub_Division"] = df["Sub_Division"].astype(str).str.strip()
    df = df.sort_values(["Sub_Division", "YEAR"]).reset_index(drop=True)

    grouped = df.groupby("Sub_Division")[TARGET]
    df["YOY_CHANGE"] = grouped.diff()
    for k in (1, 2, 3):
        df[f"LAG_{k}"] = grouped.shift(k)
    df["ROLL_5"] = grouped.transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    return df


def load_dataset():
    path = locate_csv()
    if path is None:
        st.markdown('<div class="page-title">Add your rainfall data</div>', unsafe_allow_html=True)
        st.info("Could not find `rainfaLLIndia.csv` next to RainFall.py. Upload it below, or place it in the app folder.")
        upload = st.file_uploader("Rainfall CSV file", type="csv")
        if upload is None:
            st.stop()
        raw = read_csv(upload)
    else:
        raw = read_csv(path)
    try:
        return prepare_data(raw)
    except ValueError as err:
        st.error(f"{err}. The file needs: subdivision, YEAR, JUN, JUL, AUG, SEP and JUN-SEP columns.")
        st.stop()


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the forecast model...")
def train_models(df):
    """
    Uses only information available BEFORE the forecast year (past rainfall, region, year).
    Evaluation is chronological: train on the earlier 80% of years, test on the latest 20%.
    """
    data = df.dropna(subset=["LAG_1", "LAG_2", "LAG_3", "ROLL_5"]).copy()
    encoder = LabelEncoder()
    data["REGION"] = encoder.fit_transform(data["Sub_Division"])

    cutoff = int(data["YEAR"].quantile(0.8))
    train, test = data[data["YEAR"] <= cutoff], data[data["YEAR"] > cutoff].copy()
    params = dict(n_estimators=300, min_samples_leaf=5, max_features=0.6, random_state=42, n_jobs=-1)

    eval_model = RandomForestRegressor(**params).fit(train[FEATURES], train[TARGET])
    test["PRED"] = eval_model.predict(test[FEATURES])
    test["RESIDUAL"] = test[TARGET] - test["PRED"]

    region_mean = train.groupby("Sub_Division")[TARGET].mean()
    baseline = test["Sub_Division"].map(region_mean).fillna(train[TARGET].mean())

    metrics = {
        "r2": r2_score(test[TARGET], test["PRED"]),
        "mae": mean_absolute_error(test[TARGET], test["PRED"]),
        "rmse": float(np.sqrt(mean_squared_error(test[TARGET], test["PRED"]))),
        "base_r2": r2_score(test[TARGET], baseline),
        "base_mae": mean_absolute_error(test[TARGET], baseline),
        "cutoff": cutoff,
        "n_train": len(train),
        "n_test": len(test),
    }

    final_model = RandomForestRegressor(**params).fit(data[FEATURES], data[TARGET])
    importance = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values()
    resid_std = test.groupby("Sub_Division")["RESIDUAL"].std().to_dict()

    return {
        "model": final_model,
        "encoder": encoder,
        "metrics": metrics,
        "test": test,
        "importance": importance,
        "resid_std": resid_std,
    }


def simulate_forecast(df, bundle, region, target_year, n_sims, seed=42):
    """Recursive multi-year forecast; Monte Carlo noise from the model's out-of-sample errors."""
    sub = df[df["Sub_Division"] == region].sort_values("YEAR")
    history = sub[TARGET].to_numpy()
    last_year = int(sub["YEAR"].max())
    years = list(range(last_year + 1, target_year + 1))

    rng = np.random.default_rng(seed)
    code = bundle["encoder"].transform([region])[0]
    sigma = bundle["resid_std"].get(region, float(np.nanmean(list(bundle["resid_std"].values()))))
    cap = history.max() * 1.15

    window = np.tile(history[-5:], (n_sims, 1))
    paths = np.empty((len(years), n_sims))
    for i, year in enumerate(years):
        X = pd.DataFrame({
            "YEAR": year,
            "LAG_1": window[:, -1],
            "LAG_2": window[:, -2],
            "LAG_3": window[:, -3],
            "ROLL_5": window.mean(axis=1),
            "REGION": code,
        })[FEATURES]
        draw = np.clip(bundle["model"].predict(X) + rng.normal(0, sigma, n_sims), 0, cap)
        paths[i] = draw
        window = np.column_stack([window[:, 1:], draw])
    return years, paths


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_overview(df):
    yearly = df.groupby("YEAR")[TARGET].mean()
    national_avg = yearly.mean()
    z = ((yearly - national_avg) / yearly.std()).to_numpy() / 2.0  # scale so stripes are readable

    stripes = "".join(f'<div style="background:{stripe_color(v)}" title="{y}: {val:,.0f} mm"></div>'
                      for v, y, val in zip(z, yearly.index, yearly.values))
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-body">
            <h1>India's monsoon, {yearly.index.min()} to {yearly.index.max()}</h1>
            <p>Explore {df['Sub_Division'].nunique()} meteorological subdivisions, compare regions,
            and forecast June to September rainfall with a machine learning model.</p>
          </div>
          <div class="stripes">{stripes}</div>
          <div class="stripes-cap">Each stripe is one year. Blue years had more monsoon rain than average; rust years had less. Hover for the value.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_band([
        ("Subdivisions", f"{df['Sub_Division'].nunique()}", "regions covered", "bar-ink"),
        ("Years of records", f"{yearly.size}", f"{yearly.index.min()} to {yearly.index.max()}", "bar-blue"),
        ("Average monsoon rain", f"{national_avg:,.0f} mm", "June to September, all regions", "bar-teal"),
        ("Wettest year", f"{yearly.idxmax()}", f"{yearly.max():,.0f} mm", "bar-blue"),
        ("Driest year", f"{yearly.idxmin()}", f"{yearly.min():,.0f} mm", "bar-rust"),
    ])

    section("The rainfall landscape", "Every region across every year as one surface. Higher and darker means wetter. Drag to rotate, scroll to zoom, double-click to reset.")
    pivot = df.pivot_table(index="Sub_Division", columns="YEAR", values=TARGET)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index].interpolate(axis=1, limit_direction="both")
    smooth = pivot.T.rolling(10, min_periods=1, center=True).mean().T
    names = np.tile(np.array(pivot.index, dtype=object)[:, None], (1, smooth.shape[1]))
    land = go.Figure(go.Surface(
        z=smooth.values, x=smooth.columns.to_numpy(), y=np.arange(len(smooth)), customdata=names,
        colorscale=RAIN_SCALE, hovertemplate="%{customdata}<br>Year %{x}<br>%{z:,.0f} mm<extra></extra>",
        colorbar=dict(title="mm", thickness=12, len=0.6),
        lighting=dict(ambient=0.72, diffuse=0.7, specular=0.18, roughness=0.75),
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
    ))
    style_3d(land, 600, "Monsoon rainfall by region and year (10-year smoothed)", "Year", "Regions, driest to wettest", "Rainfall (mm)",
             aspect=(1.7, 1.1, 0.75))
    land.update_scenes(yaxis_showticklabels=False)
    show_chart(land)

    section("National monsoon rainfall over time", "Simple average across all subdivisions for each year.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly.index, y=yearly.values, name="Yearly average", mode="lines",
                             line=dict(color="#9DB8CE", width=1.6)))
    fig.add_trace(go.Scatter(x=yearly.index, y=yearly.rolling(10, min_periods=5).mean(), name="10-year average",
                             mode="lines", line=dict(color=BLUE, width=3)))
    coef = np.polyfit(yearly.index, yearly.values, 1)
    fig.add_trace(go.Scatter(x=yearly.index, y=np.polyval(coef, yearly.index), name="Linear trend",
                             mode="lines", line=dict(color=RUST, width=2, dash="dash")))
    fig.update_yaxes(title_text="Rainfall (mm)")
    show_chart(style_fig(fig, 380))

    section("Wettest and driest regions", "Average June to September rainfall across all years.")
    region_mean = df.groupby("Sub_Division")[TARGET].mean().sort_values()
    c1, c2 = st.columns(2)
    with c1:
        top = region_mean.tail(6)
        f = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=BLUE,
                             text=[f"{v:,.0f}" for v in top.values], textposition="outside", cliponaxis=False))
        f.update_xaxes(title_text="Average rainfall (mm)", range=[0, top.max() * 1.2])
        show_chart(style_fig(f, 340, "Six wettest regions"))
    with c2:
        low = region_mean.head(6)
        f = go.Figure(go.Bar(x=low.values, y=low.index, orientation="h", marker_color=OCHRE,
                             text=[f"{v:,.0f}" for v in low.values], textposition="outside", cliponaxis=False))
        f.update_xaxes(title_text="Average rainfall (mm)", range=[0, low.max() * 1.2])
        show_chart(style_fig(f, 340, "Six driest regions"))

    section("What each monsoon month contributes")
    monthly = df[MONTHS].mean()
    c1, c2 = st.columns([3, 2])
    with c1:
        f = go.Figure(go.Bar(x=[MONTH_NAMES[m] for m in MONTHS], y=monthly.values,
                             error_y=dict(type="data", array=df[MONTHS].std().values, color="#8AA3B8"),
                             marker_color=[BLUE, TEAL, TEAL, OCHRE]))
        f.update_yaxes(title_text="Average rainfall (mm)")
        show_chart(style_fig(f, 330, "Average by month, with spread across regions and years"))
    with c2:
        f = go.Figure(go.Pie(labels=[MONTH_NAMES[m] for m in MONTHS], values=monthly.values, hole=0.58,
                             marker=dict(colors=[BLUE, TEAL, "#5FB3A8", OCHRE]), sort=False, textinfo="percent"))
        style_fig(f, 330, "Share of seasonal rainfall")
        f.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
        show_chart(f)

    section("Key findings")
    cv = df.groupby("Sub_Division")[TARGET].agg(lambda s: s.std() / s.mean() * 100)
    slope = trend_per_decade(yearly.index, yearly.values)
    peak = monthly.idxmax()
    cols = st.columns(4)
    with cols[0]:
        finding(f"{MONTH_NAMES[peak]} is the peak", f"It delivers {monthly[peak] / monthly.sum() * 100:.0f}% of the June to September total on average.")
    with cols[1]:
        finding(f"{region_mean.index[-1]} is wettest", f"Averages {region_mean.iloc[-1]:,.0f} mm per monsoon, about {region_mean.iloc[-1] / region_mean.iloc[0]:.0f} times the driest region.")
    with cols[2]:
        finding(f"{cv.idxmax()} is least predictable", f"Rainfall varies by {cv.max():.0f}% from year to year, the highest of any region.")
    with cols[3]:
        direction = "rising" if slope > 0 else "falling"
        finding("National trend is " + direction, f"The linear trend is {slope:+.1f} mm per decade. Regional trends can differ a lot.")


def page_regional(df):
    page_header("Regional analysis", "Pick a subdivision to see its long-term trend, monthly pattern and how unusual each year was.")

    regions = sorted(df["Sub_Division"].unique())
    c1, c2 = st.columns([2, 3])
    with c1:
        region = st.selectbox("Region", regions)
    full = df[df["Sub_Division"] == region]
    with c2:
        lo, hi = int(full["YEAR"].min()), int(full["YEAR"].max())
        year_range = st.slider("Years", lo, hi, (lo, hi))
    sub = full[full["YEAR"].between(*year_range)].copy()
    if len(sub) < 8:
        st.warning("Select a wider year range (at least 8 years) to see the analysis.")
        return

    values = sub[TARGET]
    mean, std = values.mean(), values.std()
    slope = trend_per_decade(sub["YEAR"], values)
    stat_band([
        ("Average", f"{mean:,.0f} mm", "June to September", "bar-ink"),
        ("Wettest year", f"{int(sub.loc[values.idxmax(), 'YEAR'])}", f"{values.max():,.0f} mm", "bar-blue"),
        ("Driest year", f"{int(sub.loc[values.idxmin(), 'YEAR'])}", f"{values.min():,.0f} mm", "bar-rust"),
        ("Year-to-year variation", f"{std / mean * 100:.0f}%", f"std dev {std:,.0f} mm", "bar-ochre"),
        ("Trend", f"{slope:+.0f} mm", "per decade", "bar-teal" if slope >= 0 else "bar-rust"),
    ])

    t1, t2, t3, t4, t5 = st.tabs(["Trend", "Monthly pattern", "Year-by-year heatmap", "Distribution", "3D terrain"])

    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sub["YEAR"], y=values, name="Actual", mode="lines+markers",
                                 line=dict(color="#7FA6C6", width=1.5), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=sub["YEAR"], y=values.rolling(10, min_periods=5).mean(), name="10-year average",
                                 mode="lines", line=dict(color=BLUE, width=3)))
        fig.add_trace(go.Scatter(x=sub["YEAR"], y=np.polyval(np.polyfit(sub["YEAR"], values, 1), sub["YEAR"]),
                                 name="Linear trend", mode="lines", line=dict(color=RUST, width=2, dash="dash")))
        fig.update_yaxes(title_text="Rainfall (mm)")
        show_chart(style_fig(fig, 380, f"{region}: monsoon rainfall"))

        anomaly = (values - mean) / mean * 100
        bars = go.Figure(go.Bar(x=sub["YEAR"], y=anomaly, marker_color=[BLUE if a >= 0 else RUST for a in anomaly],
                                hovertemplate="%{x}: %{y:+.0f}% vs average<extra></extra>"))
        bars.update_yaxes(title_text="Difference from average (%)")
        show_chart(style_fig(bars, 300, "How far each year was from average"))

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            f = go.Figure(go.Bar(x=[MONTH_NAMES[m] for m in MONTHS], y=sub[MONTHS].mean().values,
                                 error_y=dict(type="data", array=sub[MONTHS].std().values, color="#8AA3B8"),
                                 marker_color=[BLUE, TEAL, TEAL, OCHRE]))
            f.update_yaxes(title_text="Average rainfall (mm)")
            show_chart(style_fig(f, 360, "Average by month"))
        with c2:
            sub["DECADE"] = (sub["YEAR"] // 10 * 10).astype(str) + "s"
            decade = sub.groupby("DECADE")[MONTHS].mean()
            f = go.Figure()
            for m, color in zip(MONTHS, [BLUE, TEAL, "#5FB3A8", OCHRE]):
                f.add_trace(go.Bar(x=decade.index, y=decade[m], name=MONTH_NAMES[m], marker_color=color))
            f.update_layout(barmode="stack")
            f.update_yaxes(title_text="Average rainfall (mm)")
            show_chart(style_fig(f, 360, "Monthly rainfall by decade"))

        monthly = sub[MONTHS].mean()
        recent = sub[sub["YEAR"] > sub["YEAR"].max() - 10][MONTHS].mean()
        older = sub[sub["YEAR"] <= sub["YEAR"].max() - 10][MONTHS].mean()
        change = (recent - older)
        biggest = change.abs().idxmax()
        st.markdown(
            f"**{MONTH_NAMES[monthly.idxmax()]}** is the wettest month here ({monthly.max():,.0f} mm on average) and "
            f"**{MONTH_NAMES[monthly.idxmin()]}** the driest ({monthly.min():,.0f} mm). "
            f"Compared with earlier years, the last 10 years show the biggest shift in **{MONTH_NAMES[biggest]}**: "
            f"{change[biggest]:+.0f} mm."
        )

    with t3:
        n_years = min(30, len(sub))
        recent_rows = sub.tail(n_years)
        z = (recent_rows[MONTHS] - sub[MONTHS].mean()) / sub[MONTHS].std()
        heat = go.Figure(go.Heatmap(
            z=z.values, x=[MONTH_NAMES[m] for m in MONTHS], y=recent_rows["YEAR"].astype(str),
            colorscale=[[0, RUST], [0.5, "#F1EEE6"], [1, BLUE]], zmid=0, zmin=-2.5, zmax=2.5,
            text=recent_rows[MONTHS].round(0).astype(int).values, texttemplate="%{text}",
            hovertemplate="%{y} %{x}<br>%{text} mm<br>%{z:+.1f} std devs from this month's average<extra></extra>",
            colorbar=dict(title="Std devs", thickness=12),
        ))
        heat.update_yaxes(autorange="reversed", type="category")
        show_chart(style_fig(heat, 120 + n_years * 22, f"Last {n_years} years by month (mm)"))
        st.caption("Blue cells are wetter than that month's average, rust cells are drier. Numbers are millimetres of rain.")

    with t4:
        c1, c2 = st.columns(2)
        pct = np.percentile(values, [10, 50, 90])
        with c1:
            f = go.Figure(go.Histogram(x=values, nbinsx=20, marker_color=BLUE, opacity=0.85))
            for p, label in zip(pct, ["10th", "Median", "90th"]):
                f.add_vline(x=p, line_dash="dash", line_color=INK, annotation_text=label, annotation_position="top")
            f.update_xaxes(title_text="Seasonal rainfall (mm)")
            f.update_yaxes(title_text="Number of years")
            show_chart(style_fig(f, 340, "How often each rainfall level occurs"))
        with c2:
            f = go.Figure(go.Histogram(x=sub["YOY_CHANGE"].dropna(), nbinsx=25, marker_color=OCHRE, opacity=0.9))
            f.update_xaxes(title_text="Change from previous year (mm)")
            f.update_yaxes(title_text="Number of years")
            show_chart(style_fig(f, 340, "Year-to-year swings"))
        st.markdown(
            f"In 1 year out of 10, {region} gets less than **{pct[0]:,.0f} mm**; in another 1 out of 10 it gets more than **{pct[2]:,.0f} mm**. The median year is **{pct[1]:,.0f} mm**."
        )

    with t5:
        mat = sub.set_index("YEAR")[MONTHS].rolling(3, min_periods=1, center=True).mean().T
        terrain = go.Figure(go.Surface(
            z=mat.values, x=mat.columns.to_numpy(), y=np.arange(len(MONTHS)), colorscale=RAIN_SCALE,
            hovertemplate="Year %{x}<br>%{z:,.0f} mm<extra></extra>", colorbar=dict(title="mm", thickness=12, len=0.6),
            lighting=dict(ambient=0.72, diffuse=0.7, specular=0.18, roughness=0.75),
        ))
        style_3d(terrain, 560, f"{region}: monthly monsoon terrain (3-year smoothed)", "Year", "Month", "Rainfall (mm)", aspect=(1.7, 0.7, 0.7), eye=(1.2, -1.35, 0.8))
        terrain.update_scenes(yaxis=dict(tickmode="array", tickvals=list(range(len(MONTHS))), ticktext=[MONTH_NAMES[m] for m in MONTHS]))
        show_chart(terrain)
        st.caption("The surface shows how each monsoon month varied across the years. Drag to rotate and see which months drive the wet and dry years.")

    with st.expander("View and download this region's data"):
        table = sub[["YEAR", *MONTHS, TARGET]].rename(columns={"YEAR": "Year", TARGET: "Jun-Sep total"})
        show_table(table)
        st.download_button("Download CSV", table.to_csv(index=False).encode(), f"{region.replace(' ', '_')}_rainfall.csv", "text/csv")


def page_compare(df):
    page_header("Compare regions", "Choose up to six subdivisions and see how their monsoons differ.")
    regions = sorted(df["Sub_Division"].unique())
    means = df.groupby("Sub_Division")[TARGET].mean().sort_values()
    default = [means.index[-1], means.index[len(means) // 2], means.index[0]]
    chosen = st.multiselect("Regions", regions, default=default, max_selections=6)
    if len(chosen) < 2:
        st.info("Select at least two regions to compare.")
        return

    comp = df[df["Sub_Division"].isin(chosen)].copy()
    comp["MA10"] = comp.groupby("Sub_Division")[TARGET].transform(lambda s: s.rolling(10, min_periods=5).mean())

    fig = px.line(comp, x="YEAR", y="MA10", color="Sub_Division", color_discrete_sequence=SERIES,
                  labels={"YEAR": "Year", "MA10": "Rainfall (mm)", "Sub_Division": ""})
    fig.update_traces(line=dict(width=2.6))
    show_chart(style_fig(fig, 400, "10-year average monsoon rainfall"))

    ribbon = go.Figure()
    for i, name in enumerate(chosen):
        g = comp[comp["Sub_Division"] == name].sort_values("YEAR")
        ribbon.add_trace(go.Scatter3d(x=g["YEAR"], y=[i] * len(g), z=g["MA10"], mode="lines", name=name,
                                      line=dict(color=SERIES[i % len(SERIES)], width=8),
                                      hovertemplate=name + "<br>Year %{x}<br>%{z:,.0f} mm<extra></extra>"))
    style_3d(ribbon, 520, "The same comparison in 3D", "Year", "", "Rainfall (mm)", aspect=(1.8, 0.9, 0.7), eye=(0.85, -1.9, 0.65))
    ribbon.update_scenes(yaxis=dict(tickmode="array", tickvals=list(range(len(chosen))), ticktext=[c[:14] for c in chosen]))
    show_chart(ribbon)

    c1, c2 = st.columns(2)
    with c1:
        f = px.box(comp, x="Sub_Division", y=TARGET, color="Sub_Division", color_discrete_sequence=SERIES,
                   labels={"Sub_Division": "", TARGET: "Rainfall (mm)"})
        f.update_layout(showlegend=False)
        show_chart(style_fig(f, 380, "Range of yearly rainfall"))
    with c2:
        std_table = comp.groupby("Sub_Division")[TARGET].agg(["mean", "std"])
        std_table["cv"] = std_table["std"] / std_table["mean"] * 100
        f = go.Figure(go.Bar(x=std_table.index, y=std_table["cv"], marker_color=OCHRE,
                             text=[f"{v:.0f}%" for v in std_table["cv"]], textposition="outside", cliponaxis=False))
        f.update_yaxes(title_text="Variation (%)")
        show_chart(style_fig(f, 380, "How much rainfall varies year to year"))

    rows = []
    for name, g in comp.groupby("Sub_Division"):
        rows.append({
            "Region": name,
            "Average (mm)": round(g[TARGET].mean()),
            "Wettest year": f"{int(g.loc[g[TARGET].idxmax(), 'YEAR'])} ({g[TARGET].max():,.0f} mm)",
            "Driest year": f"{int(g.loc[g[TARGET].idxmin(), 'YEAR'])} ({g[TARGET].min():,.0f} mm)",
            "Variation (%)": round(g[TARGET].std() / g[TARGET].mean() * 100, 1),
            "Trend (mm/decade)": round(trend_per_decade(g["YEAR"], g[TARGET]), 1),
        })
    section("Side by side")
    show_table(pd.DataFrame(rows))


def render_forecast(df, bundle, region, target_year, n_sims):
    sub = df[df["Sub_Division"] == region].sort_values("YEAR")
    long_avg = sub[TARGET].mean()
    years, paths = simulate_forecast(df, bundle, region, target_year, n_sims)
    p10, p50, p90 = np.percentile(paths, [10, 50, 90], axis=1)

    final = paths[-1]
    deviation = (p50[-1] - long_avg) / long_avg * 100
    category = imd_category(deviation)
    prob_deficient = float((final < 0.8 * long_avg).mean() * 100)
    prob_excess = float((final >= 1.2 * long_avg).mean() * 100)
    prob_normal = 100 - prob_deficient - prob_excess

    st.markdown(
        f"""
        <div class="result">
          <div>
            <div class="r-label">Expected monsoon rainfall in {region}, {target_year}</div>
            <div class="r-value">{p50[-1]:,.0f}<small> mm</small></div>
            <div class="r-range">Likely range (80% of simulations): {p10[-1]:,.0f} to {p90[-1]:,.0f} mm</div>
          </div>
          <div class="r-side">
            <span class="badge" style="background:{CATEGORY_COLOR[category]}">{category} monsoon</span><br>
            {deviation:+.1f}% compared with the long-term average of {long_avg:,.0f} mm
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_band([
        ("Chance of a deficient year", f"{prob_deficient:.0f}%", "20% or more below average", "bar-ochre"),
        ("Chance of a normal year", f"{prob_normal:.0f}%", "within 20% of average", "bar-teal"),
        ("Chance of an excess year", f"{prob_excess:.0f}%", "20% or more above average", "bar-blue"),
    ])

    hist_fig = go.Figure()
    hist_fig.add_trace(go.Scatter(x=sub["YEAR"], y=sub[TARGET], name="Recorded", mode="lines",
                                  line=dict(color="#7FA6C6", width=1.8)))
    hist_fig.add_trace(go.Scatter(x=years, y=p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    hist_fig.add_trace(go.Scatter(x=years, y=p10, mode="lines", line=dict(width=0), fill="tonexty",
                                  fillcolor="rgba(31,111,178,0.18)", name="80% range", hoverinfo="skip"))
    hist_fig.add_trace(go.Scatter(x=years, y=p50, name="Forecast (median)", mode="lines+markers",
                                  line=dict(color=BLUE, width=3, dash="dash"), marker=dict(size=6)))
    hist_fig.add_hline(y=long_avg, line_dash="dot", line_color=INK, annotation_text="Long-term average",
                       annotation_position="bottom left")
    hist_fig.update_yaxes(title_text="Rainfall (mm)")
    show_chart(style_fig(hist_fig, 400, f"{region}: recorded rainfall and forecast"))

    c1, c2 = st.columns(2)
    with c1:
        dist = go.Figure(go.Histogram(x=final, nbinsx=30, marker_color=BLUE, opacity=0.85))
        dist.add_vline(x=0.8 * long_avg, line_dash="dash", line_color=OCHRE, annotation_text="Deficient below", annotation_position="top left")
        dist.add_vline(x=1.2 * long_avg, line_dash="dash", line_color=TEAL, annotation_text="Excess above", annotation_position="top right")
        dist.update_xaxes(title_text="Simulated rainfall (mm)")
        dist.update_yaxes(title_text="Simulations")
        show_chart(style_fig(dist, 340, f"Range of outcomes for {target_year}"))
    with c2:
        shares = sub[MONTHS].mean() / sub[MONTHS].mean().sum()
        monthly_fc = shares * p50[-1]
        mf = go.Figure()
        mf.add_trace(go.Bar(x=[MONTH_NAMES[m] for m in MONTHS], y=sub[MONTHS].mean().values, name="Historical average", marker_color="#9DB8CE"))
        mf.add_trace(go.Bar(x=[MONTH_NAMES[m] for m in MONTHS], y=monthly_fc.values, name=f"Forecast {target_year}", marker_color=BLUE))
        mf.update_layout(barmode="group")
        mf.update_yaxes(title_text="Rainfall (mm)")
        show_chart(style_fig(mf, 340, "Estimated monthly split"))

    if len(years) >= 3:
        edges = np.linspace(max(0.0, paths.min() * 0.9), paths.max() * 1.05, 41)
        centers = (edges[:-1] + edges[1:]) / 2
        dens = np.array([np.histogram(paths[i], bins=edges)[0] for i in range(len(years))]) / n_sims * 100
        kernel = np.array([1, 2, 3, 2, 1]) / 9
        dens = np.array([np.convolve(row, kernel, mode="same") for row in dens])
        prob = go.Figure(go.Surface(
            z=dens.T, x=years, y=centers, colorscale=RAIN_SCALE, colorbar=dict(title="% of runs", thickness=12, len=0.6),
            hovertemplate="Year %{x}<br>%{y:,.0f} mm<br>%{z:.1f}% of simulations<extra></extra>",
            lighting=dict(ambient=0.72, diffuse=0.7, specular=0.18, roughness=0.75),
            contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
        ))
        style_3d(prob, 560, "Probability landscape: how likely each rainfall level is, year by year",
                 "Year", "Rainfall (mm)", "Share of simulations (%)", aspect=(1.5, 1.2, 0.7), eye=(1.55, -1.5, 0.9))
        show_chart(prob)
        st.caption("A narrow ridge means the model is confident. A wide, low hill means many outcomes are possible. Drag to rotate.")

    section("Year-by-year forecast")
    table = pd.DataFrame({
        "Year": years,
        "Expected (mm)": p50.round(0).astype(int),
        "Low, 10th percentile (mm)": p10.round(0).astype(int),
        "High, 90th percentile (mm)": p90.round(0).astype(int),
        "Vs average (%)": ((p50 - long_avg) / long_avg * 100).round(1),
    })
    show_table(table)
    st.download_button("Download forecast (CSV)", table.to_csv(index=False).encode(),
                       f"{region.replace(' ', '_')}_forecast_{target_year}.csv", "text/csv")
    st.caption(
        "Forecasts several years ahead drift toward the region's typical rainfall because the model cannot know future weather. "
        "Read them as climate-based scenarios and risk ranges, not as a prediction for one specific year."
    )


def page_forecast(df):
    page_header("Rainfall forecast", "Choose a region and a future year. The model simulates hundreds of possible monsoons and shows the likely range.")
    bundle = train_models(df)
    last_year = int(df["YEAR"].max())

    with st.form("forecast_form"):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            region = st.selectbox("Region", sorted(df["Sub_Division"].unique()))
        with c2:
            max_year = last_year + 25
            target_year = st.slider("Forecast year", last_year + 1, max_year, min(max_year, max(last_year + 1, 2030)))
        with c3:
            n_sims = st.select_slider("Simulations", [200, 500, 1000, 2000], value=500)
        run = st.form_submit_button("Run forecast")

    if run:
        st.session_state["forecast_params"] = (region, target_year, n_sims)
    params = st.session_state.get("forecast_params")
    if not params:
        st.info("Choose a region and year, then select **Run forecast**.")
        return
    render_forecast(df, bundle, *params)


def page_model(df):
    page_header("How good is the model?", "Tested on years the model never saw during training, and compared against a simple benchmark.")
    bundle = train_models(df)
    m, test = bundle["metrics"], bundle["test"]
    gain = (m["base_mae"] - m["mae"]) / m["base_mae"] * 100

    stat_band([
        ("Typical error (MAE)", f"{m['mae']:,.0f} mm", f"benchmark: {m['base_mae']:,.0f} mm", "bar-blue"),
        ("RMSE", f"{m['rmse']:,.0f} mm", "penalises large misses", "bar-ink"),
        ("R squared", f"{m['r2']:.2f}", f"benchmark: {m['base_r2']:.2f}", "bar-teal"),
        ("Improvement over benchmark", f"{gain:+.1f}%", "lower error is better", "bar-teal" if gain > 0 else "bar-rust"),
    ])
    st.markdown(
        f"The model learned from {m['n_train']:,} region-years up to **{m['cutoff']}** and was tested on **{m['n_test']:,}** later ones. "
        "The benchmark simply predicts each region's average rainfall. "
        + ("The model beats it, but only modestly: seasonal rainfall is hard to predict from past years alone."
           if gain > 0 else "The model does not beat the simple average, so treat forecasts as typical-range estimates.")
    )

    c1, c2 = st.columns(2)
    with c1:
        lim = [0, max(test[TARGET].max(), test["PRED"].max()) * 1.05]
        f = go.Figure()
        f.add_trace(go.Scatter(x=test[TARGET], y=test["PRED"], mode="markers", name="Region-year",
                               marker=dict(color=BLUE, size=6, opacity=0.45), text=test["Sub_Division"] + " " + test["YEAR"].astype(str),
                               hovertemplate="%{text}<br>Actual %{x:.0f} mm<br>Predicted %{y:.0f} mm<extra></extra>"))
        f.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect prediction", line=dict(color=RUST, dash="dash")))
        f.update_xaxes(title_text="Actual (mm)")
        f.update_yaxes(title_text="Predicted (mm)")
        show_chart(style_fig(f, 400, "Predicted vs actual on unseen years"))
    with c2:
        imp = bundle["importance"]
        f = go.Figure(go.Bar(x=imp.values * 100, y=[FEATURE_LABELS[i] for i in imp.index], orientation="h", marker_color=TEAL))
        f.update_xaxes(title_text="Share of model decisions (%)")
        show_chart(style_fig(f, 400, "What the model relies on"))

    lim = float(np.percentile(np.abs(test["RESIDUAL"]), 95))
    err3d = go.Figure(go.Scatter3d(
        x=test[TARGET], y=test["PRED"], z=test["YEAR"], mode="markers",
        marker=dict(size=3.6, color=test["RESIDUAL"], colorscale=[[0, RUST], [0.5, "#9AA9B6"], [1, BLUE]], cmin=-lim, cmax=lim, opacity=0.9,
                    colorbar=dict(title="mm", thickness=12, len=0.6)),
        text=test["Sub_Division"],
        hovertemplate="%{text}<br>Year %{z}<br>Actual %{x:,.0f} mm<br>Predicted %{y:,.0f} mm<extra></extra>",
    ))
    style_3d(err3d, 560, "Errors across actual, predicted and time", "Actual (mm)", "Predicted (mm)", "Year", aspect=(1.2, 1.2, 0.9))
    show_chart(err3d)
    st.caption("Colour shows the error in mm. Blue points: the region got more rain than predicted. Rust points: less. Grey points are close to accurate.")

    f = go.Figure(go.Histogram(x=test["RESIDUAL"], nbinsx=40, marker_color=OCHRE, opacity=0.9))
    f.add_vline(x=0, line_color=INK, line_dash="dash")
    f.update_xaxes(title_text="Actual minus predicted (mm)")
    f.update_yaxes(title_text="Region-years")
    show_chart(style_fig(f, 300, "Prediction errors"))

    with st.expander("How the model works"):
        st.markdown(
            """
            - **Inputs:** the region, the year, rainfall one, two and three years earlier, and the average of the previous five years.
            - **Model:** a random forest of 300 decision trees.
            - **Honest testing:** the model is tested on the most recent 20% of years, never on years mixed into training.
            - **Only past information is used.** The model never sees the rainfall of the year it is predicting, so there is no data leakage.
            - **Forecast ranges:** each forecast runs many simulations, adding random errors sized from the model's real mistakes in each region.
            """
        )


def page_about():
    page_header("About this project", "A machine learning dashboard for exploring and forecasting India's monsoon rainfall.")
    c1, c2 = st.columns(2)
    with c1:
        section("What you can do")
        st.markdown(
            "- See national and regional rainfall history from the first year on record\n"
            "- Rotate 3D views of the rainfall landscape, monthly terrain and forecast probabilities\n"
            "- Compare up to six subdivisions side by side\n"
            "- Forecast June to September rainfall for any region up to 25 years ahead\n"
            "- Check forecast risk: chance of a deficient, normal or excess monsoon\n"
            "- Judge the model honestly against a simple benchmark"
        )
        section("Data")
        st.markdown(
            "Subdivision-wise monthly and seasonal rainfall (mm) compiled from the **India Meteorological Department**. "
            "Seasonal totals cover June to September."
        )
    with c2:
        section("Built with")
        st.markdown("Python, Streamlit, pandas, NumPy, scikit-learn and Plotly.")
        section("Author")
        st.markdown(
            "**Santosh Bopche**, Data Scientist and Machine Learning Engineer.  \n"
            "[Project on GitHub](https://github.com/sahil2k4/RainFall_Prediction)  \n"
            "[sahilbopche3@gmail.com](mailto:sahilbopche3@gmail.com)"
        )


# ----------------------------------------------------------------------------
# App shell
# ----------------------------------------------------------------------------
PAGES = ["Overview", "Regional analysis", "Compare regions", "Forecast", "Model quality", "About"]


def main():
    inject_css()
    df = load_dataset()

    with st.sidebar:
        st.markdown(
            '<div class="brand-row"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
            '<path d="M12 2.5C12 2.5 5 10 5 15a7 7 0 0014 0c0-5-7-12.5-7-12.5z" fill="#5FB3A8"/>'
            '<path d="M9 15.5a3 3 0 003 3" stroke="#12263A" stroke-width="1.7" stroke-linecap="round"/></svg>'
            '<div class="brand">Monsoon Rainfall<br>Dashboard</div></div><div class="brand-sub">India, June to September</div>',
            unsafe_allow_html=True)
        st.write("")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            f'<div class="side-note">{df["Sub_Division"].nunique()} subdivisions<br>'
            f'{df["YEAR"].min()} to {df["YEAR"].max()}<br>{len(df):,} region-year records</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown('<div class="side-note">Built by Santosh Bopche<br>Data: India Meteorological Department</div>', unsafe_allow_html=True)

    if page == PAGES[0]:
        page_overview(df)
    elif page == PAGES[1]:
        page_regional(df)
    elif page == PAGES[2]:
        page_compare(df)
    elif page == PAGES[3]:
        page_forecast(df)
    elif page == PAGES[4]:
        page_model(df)
    else:
        page_about()

    st.markdown('<div class="foot">Monsoon Rainfall Dashboard. Forecasts are statistical estimates, not official weather advisories.</div>', unsafe_allow_html=True)


main()
