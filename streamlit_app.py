import json
import pandas as pd
import streamlit as st
import plotly.express as px
import folium
from folium.features import GeoJsonTooltip
from streamlit_folium import st_folium

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Network Analysis Dashboard (Singapore)",
    layout="wide",
)

# =========================
# CSS (theme close to Flask UI)
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

:root{
  --primary: #1e3a8a;
  --bg: #f4f6f9;
  --card: #ffffff;
  --text: #1f2937;
  --muted: #6b7280;
}

.stApp { background: var(--bg); }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

.h1-title{
  font-size: 26px;
  font-weight: 700;
  margin: 0 0 18px 0;
  color: var(--primary);
}

.card{
  background: var(--card);
  border-radius: 14px;
  padding: 18px 18px;
  box-shadow: 0 8px 20px rgba(0,0,0,0.04);
  height: 92px;
  display:flex;
  flex-direction:column;
  justify-content:center;
}
.card-title{
  font-size: 13px;
  font-weight: 600;
  color: var(--muted);
  margin: 0;
}
.card-value{
  font-size: 30px;
  font-weight: 700;
  color: var(--primary);
  margin: 6px 0 0 0;
  line-height: 1.05;
  display:flex;
  align-items:baseline;
  gap:10px;
}
.badge{
  font-size: 12px;
  font-weight: 800;
  padding: 4px 8px;
  border-radius: 999px;
  border: 1px solid transparent;
}
.badge-inprogress{ color:#065f46; background:#d1fae5; border-color:#a7f3d0; }
.badge-closed{ color:#7f1d1d; background:#fee2e2; border-color:#fecaca; }

.panel{
  background: var(--card);
  border-radius: 14px;
  padding: 14px 14px;
  box-shadow: 0 8px 20px rgba(0,0,0,0.04);
}
.panel-title{
  font-size: 13px;
  font-weight: 600;
  color: #374151;
  margin: 0 0 8px 0;
}
.small-muted{ color: var(--muted); font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# =========================
# Helpers
# =========================
MONTH_ORDER = [
    "January","February","March","April","May","June",
    "July","August","September","October","November","December"
]

def fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except Exception:
        return "0"

def pct(part, total) -> float:
    part = float(part or 0)
    total = float(total or 0)
    return (part / total * 100.0) if total else 0.0

def bucket_signal_strength(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce").fillna(0)

    def _label(v: float) -> str:
        if v <= 0:
            return "No Signal"
        if v <= 2:
            return "Weak"
        if v <= 3:
            return "Moderate"
        return "Strong"

    return x.apply(_label)

@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # standardize key columns
    for col in ["state", "district", "issue_type", "status", "technology", "network_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    # parse date
    if "reported_date" in df.columns:
        df["reported_date"] = pd.to_datetime(df["reported_date"], errors="coerce")
    # signal bucket
    if "signal_strength" in df.columns:
        df["signal_bucket"] = bucket_signal_strength(df["signal_strength"])
    else:
        df["signal_bucket"] = "Unknown"
    return df

@st.cache_data(show_spinner=False)
def load_geojson(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_key_upper(s: str) -> str:
    return (str(s or "").upper().strip().replace("  ", " "))

def planning_area_choropleth_map(geo: dict, district_counts: dict) -> folium.Map:
    # Prepare lookup
    lookup = {normalize_key_upper(k): int(v) for k, v in district_counts.items()}

    # Center map on Singapore
    m = folium.Map(location=[1.3521, 103.8198], zoom_start=11, tiles="OpenStreetMap", control_scale=True)

    # Define a style function with thresholds (similar to your Flask)
    def get_heat_color(v: int) -> str:
        v = int(v or 0)
        if v <= 36:
            return "#9ca3af"  # grey
        if v <= 56:
            return "#22c55e"  # green
        if v <= 63:
            return "#facc15"  # yellow
        return "#dc2626"     # red

    def style_fn(feature):
        props = feature.get("properties", {}) or {}
        name = normalize_key_upper(props.get("PLN_AREA_N", ""))
        val = lookup.get(name, 0)
        return {
            "fillColor": get_heat_color(val),
            "color": "#374151",
            "weight": 0.8,
            "fillOpacity": 0.70,
        }

    def highlight_fn(_):
        return {"weight": 2.0, "fillOpacity": 0.82}

    # Attach tooltip with PLN_AREA_N + total
    def tooltip_fields(feature):
        props = feature.get("properties", {}) or {}
        name = normalize_key_upper(props.get("PLN_AREA_N", ""))
        val = lookup.get(name, 0)
        return {"PLN_AREA_N": props.get("PLN_AREA_N", ""), "Total_Complaints": val}

    # Build a GeoJson layer
    gj = folium.GeoJson(
        geo,
        name="Planning Areas",
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=GeoJsonTooltip(
            fields=["PLN_AREA_N"],
            aliases=["Planning Area:"],
            sticky=True
        )
    )
    gj.add_to(m)

    # Add a second tooltip layer that includes counts (Folium tooltip fields are static)
    # Workaround: add a tooltip via onEachFeature-like behavior is harder in pure folium,
    # so we instead add a popup with counts.
    def popup_html(name: str, val: int) -> str:
        return f"<b>{name}</b><br>Total Complaints: {val}"

    for ft in geo.get("features", []):
        props = ft.get("properties", {}) or {}
        name = props.get("PLN_AREA_N", "")
        key = normalize_key_upper(name)
        val = lookup.get(key, 0)
        folium.GeoJson(
            ft,
            style_function=lambda _f, v=val: {
                "fillColor": get_heat_color(v),
                "color": "#374151",
                "weight": 0.8,
                "fillOpacity": 0.70,
            },
            highlight_function=highlight_fn,
            popup=folium.Popup(popup_html(name, val), max_width=260),
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m

# =========================
# Load inputs
# =========================
CSV_PATH = "complaints_coverage_singapore.csv"
GEO_PATH = "MasterPlan2019PlanningAreaBoundaryNoSea.geojson"

df = load_data(CSV_PATH)
geo = load_geojson(GEO_PATH)

# =========================
# Header
# =========================
st.markdown('<div class="h1-title">Network Analysis Dashboard (Singapore)</div>', unsafe_allow_html=True)

# =========================
# Filters (sidebar)
# =========================
with st.sidebar:
    st.subheader("Filters")

    states = sorted(df["state"].dropna().unique().tolist()) if "state" in df.columns else []
    districts = sorted(df["district"].dropna().unique().tolist()) if "district" in df.columns else []
    techs = sorted(df["technology"].dropna().unique().tolist()) if "technology" in df.columns else []
    statuses = sorted(df["status"].dropna().unique().tolist()) if "status" in df.columns else []

    sel_states = st.multiselect("Region", states, default=states)
    sel_districts = st.multiselect("Planning Area", districts, default=districts)
    sel_techs = st.multiselect("Technology", techs, default=techs)
    sel_status = st.multiselect("Status", statuses, default=statuses)

    st.caption("Tip: Reduce selection for faster exploration.")

# Apply filters
fdf = df.copy()
if sel_states and "state" in fdf.columns:
    fdf = fdf[fdf["state"].isin(sel_states)]
if sel_districts and "district" in fdf.columns:
    fdf = fdf[fdf["district"].isin(sel_districts)]
if sel_techs and "technology" in fdf.columns:
    fdf = fdf[fdf["technology"].isin(sel_techs)]
if sel_status and "status" in fdf.columns:
    fdf = fdf[fdf["status"].isin(sel_status)]

# =========================
# KPI calculations
# =========================
total_complaints = len(fdf)

total_regions = int(fdf["state"].nunique()) if "state" in fdf.columns else 0
total_planning_areas = int(fdf["district"].nunique()) if "district" in fdf.columns else 0

open_cnt = int((fdf["status"] == "Open").sum()) if "status" in fdf.columns else 0
inprog_cnt = int((fdf["status"] == "In Progress").sum()) if "status" in fdf.columns else 0
closed_cnt = int((fdf["status"] == "Closed").sum()) if "status" in fdf.columns else 0

# Use Open as "submitted baseline" for pct like your UI
pct_inprog = pct(inprog_cnt, open_cnt)
pct_closed = pct(closed_cnt, open_cnt)

# =========================
# KPI Cards (6)
# =========================
k1, k2, k3, k4, k5, k6 = st.columns(6, gap="large")

with k1:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total Regions</div>
      <div class="card-value">{fmt_int(total_regions)}</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total Planning Areas</div>
      <div class="card-value">{fmt_int(total_planning_areas)}</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total Complaints</div>
      <div class="card-value">{fmt_int(total_complaints)}</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total Open</div>
      <div class="card-value">{fmt_int(open_cnt)}</div>
    </div>
    """, unsafe_allow_html=True)

with k5:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total In Progress</div>
      <div class="card-value">{fmt_int(inprog_cnt)}
        <span class="badge badge-inprogress">({pct_inprog:.2f}%)</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

with k6:
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Total Closed</div>
      <div class="card-value">{fmt_int(closed_cnt)}
        <span class="badge badge-closed">({pct_closed:.2f}%)</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.write("")  # spacing

# =========================
# Charts helpers
# =========================
def bar_count(series: pd.Series, title: str, x_label: str):
    vc = series.value_counts().reset_index()
    vc.columns = [x_label, "count"]
    fig = px.bar(
        vc,
        x=x_label,
        y="count",
        text="count",
        title=None
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        showlegend=False
    )
    return fig

def stacked_horizontal_ct(df_in: pd.DataFrame, index_col: str, col_col: str, title: str, category_order=None, color_map=None):
    ct = pd.crosstab(df_in[index_col], df_in[col_col])
    ct["__total__"] = ct.sum(axis=1)
    ct = ct.sort_values("__total__", ascending=False).drop(columns=["__total__"])

    if category_order:
        for c in category_order:
            if c not in ct.columns:
                ct[c] = 0
        ct = ct[category_order]

    plot_df = ct.reset_index().melt(id_vars=index_col, var_name=col_col, value_name="count")
    fig = px.bar(
        plot_df,
        x="count",
        y=index_col,
        color=col_col,
        orientation="h",
        text="count",
        color_discrete_map=color_map
    )
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        legend_title_text=None
    )
    return fig

# =========================
# Row 1 (3 charts)
# =========================
c1, c2, c3 = st.columns(3, gap="large")

with c1:
    st.markdown('<div class="panel"><div class="panel-title">Total Complaints by Region</div>', unsafe_allow_html=True)
    if "state" in fdf.columns and len(fdf):
        fig = bar_count(fdf["state"], "Total Complaints by Region", "Region")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown('<div class="panel"><div class="panel-title">Total Complaints by Planning Area</div>', unsafe_allow_html=True)
    if "district" in fdf.columns and len(fdf):
        fig = bar_count(fdf["district"], "Total Complaints by Planning Area", "Planning Area")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

with c3:
    st.markdown('<div class="panel"><div class="panel-title">Total Complaints by Issue Type</div>', unsafe_allow_html=True)
    if "issue_type" in fdf.columns and len(fdf):
        fig = bar_count(fdf["issue_type"], "Total Complaints by Issue Type", "Issue Type")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Row 2 (3 charts)
# =========================
r2c1, r2c2, r2c3 = st.columns(3, gap="large")

with r2c1:
    st.markdown('<div class="panel"><div class="panel-title">Signal Strength by Region</div>', unsafe_allow_html=True)
    if set(["state", "signal_bucket"]).issubset(fdf.columns) and len(fdf):
        fig = stacked_horizontal_ct(
            fdf,
            index_col="state",
            col_col="signal_bucket",
            title="Signal Strength by Region",
            category_order=["Strong", "Moderate", "Weak", "No Signal"],
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

with r2c2:
    st.markdown('<div class="panel"><div class="panel-title">Issue Type by Region</div>', unsafe_allow_html=True)
    if set(["state", "issue_type"]).issubset(fdf.columns) and len(fdf):
        fig = stacked_horizontal_ct(
            fdf,
            index_col="state",
            col_col="issue_type",
            title="Issue Type by Region"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

with r2c3:
    st.markdown('<div class="panel"><div class="panel-title">Status Report by Region</div>', unsafe_allow_html=True)
    if set(["state", "status"]).issubset(fdf.columns) and len(fdf):
        fig = stacked_horizontal_ct(
            fdf,
            index_col="state",
            col_col="status",
            title="Status by Region",
            category_order=["Open", "In Progress", "Closed"],
            color_map={"Open":"#3b82f6", "In Progress":"#f59e0b", "Closed":"#16a34a"}
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No data.")
    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Row 3 (monthly trend)
# =========================
st.markdown('<div class="panel"><div class="panel-title">Complaints Reported (Monthly Trend)</div>', unsafe_allow_html=True)

if "reported_date" in fdf.columns and len(fdf):
    month_series = fdf["reported_date"].dt.month_name()
    counts = month_series.value_counts().to_dict()
    ordered = [{"Month": m, "Count": int(counts.get(m, 0))} for m in MONTH_ORDER]
    mdf = pd.DataFrame(ordered)

    fig = px.line(mdf, x="Month", y="Count", markers=True, text="Count")
    fig.update_traces(textposition="top center")
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("No data for monthly trend (reported_date missing or empty).")

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Map (Choropleth planning areas)
# =========================
st.markdown('<div class="panel"><div class="panel-title">Heatmap: Total Complaints by Planning Area</div>', unsafe_allow_html=True)

if "district" in fdf.columns and len(fdf):
    district_counts = fdf["district"].value_counts().to_dict()
    m = planning_area_choropleth_map(geo, district_counts)
    st_folium(m, width=None, height=420)
else:
    st.caption("No district data available for mapping.")

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Footer note
# =========================
st.markdown('<div class="small-muted">Deployed with Streamlit Community Cloud. Data source: CSV + URA Master Plan 2019 Planning Area Boundary (No Sea).</div>', unsafe_allow_html=True)
