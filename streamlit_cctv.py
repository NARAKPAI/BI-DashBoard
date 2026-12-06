import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st
from scipy.spatial import Voronoi
from shapely.geometry import MultiPoint, MultiPolygon, Polygon, box
from shapely.ops import unary_union

st.set_page_config(page_title="Bangkok CCTV Traffic Zone Clustering", layout="wide")
st.title("Bangkok CCTV Traffic Zone Clustering")

DEFAULT_DRIVE_URL = "https://drive.google.com/drive/folders/1XZGIGKs4Dj_MnHAKTBuCrLGmYZldobfJ?usp=drive_link"
DEFAULT_LOCAL_DIR = Path("gold")
CACHE_DRIVE_DIR = Path(".drive_gold_cache")

CLUSTER_NAMES = {
    0: 'Urban Lifestyle Hubs (ย่านอยู่อาศัยและกินดื่ม)',
    1: 'Congested CBD (ย่านธุรกิจใจกลางเมือง)',
    2: 'Campus & Community (ย่านสถานศึกษาและชุมชน)',
    3: 'Hotels & Retail (ย่านโรงแรมและศูนย์การค้า)'
}

CLUSTER_HEX_COLORS = {
    0: "#1f77b4",  # Blue
    1: "#ff7f0e",  # Orange
    2: "#2ca02c",  # Green
    3: "#d62728",  # Red
}

CLUSTER_COLOR_MAP = {
    CLUSTER_NAMES[k]: v for k, v in CLUSTER_HEX_COLORS.items()
}

CLUSTER_PALETTE = {
    0: [31, 119, 180, 220],   # Blue
    1: [255, 127, 14, 220],   # Orange
    2: [44, 160, 44, 220],    # Green
    3: [214, 39, 40, 220],    # Red
}


def ensure_gdown():
    try:
        import gdown
        return gdown
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
        return gdown


def extract_folder_id(url_or_id: str) -> str:
    text = url_or_id.strip()
    match = re.search(r"/folders/([a-zA-Z0-9_-]+)", text)
    if match:
        return match.group(1)
    match_id = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", text)
    if match_id:
        return match_id.group(1)
    return text


def sync_drive_folder(drive_url: str, target_dir: Path, force_refresh: bool = False) -> Path:
    folder_id = extract_folder_id(drive_url)
    folder_cache = target_dir / folder_id
    marker = folder_cache / ".synced_ok"

    if force_refresh and folder_cache.exists():
        shutil.rmtree(folder_cache)

    if not marker.exists():
        folder_cache.mkdir(parents=True, exist_ok=True)
        gdown = ensure_gdown()
        clean_url = f"https://drive.google.com/drive/folders/{folder_id}"
        gdown.download_folder(
            url=clean_url,
            output=str(folder_cache),
            quiet=True,
            remaining_ok=True,
        )
        marker.touch()

    return folder_cache


@st.cache_data(show_spinner="Loading traffic & cluster data...")
def load_data(source_mode: str, source_value: str, refresh_token: int = 0):
    if source_mode == "Google Drive URL":
        gold_dir = sync_drive_folder(
            source_value,
            CACHE_DRIVE_DIR,
            force_refresh=(refresh_token > 0),
        )
    else:
        gold_dir = Path(source_value)

    feat_pq = gold_dir / "camera_features.parquet"
    feat_csv = gold_dir / "camera_features.csv"
    if feat_pq.exists():
        df_feat = pd.read_parquet(feat_pq)
    elif feat_csv.exists():
        df_feat = pd.read_csv(feat_csv)
    else:
        raise FileNotFoundError(f"ไม่พบ camera_features.parquet หรือ camera_features.csv ใน {gold_dir}")

    z_path = gold_dir / "cluster_zscores.csv"
    df_z = pd.read_csv(z_path) if z_path.exists() else None

    clus_pq = gold_dir / "camera_clusters.parquet"
    if clus_pq.exists():
        df_clus = pd.read_parquet(clus_pq)
        clus_cols = [c for c in df_clus.columns if c not in df_feat.columns or c == "cam"]
        data = df_feat.merge(df_clus[clus_cols], on="cam", how="inner")
    else:
        loadings = pd.read_csv(gold_dir / "pca_loadings.csv", index_col=0)
        z_centroids = df_z.set_index("cluster")
        feat_cols = list(loadings.index)

        X_std = (df_feat[feat_cols] - df_feat[feat_cols].mean()) / df_feat[feat_cols].std(ddof=0)
        pcs = X_std.values @ loadings.values
        for i, col in enumerate(loadings.columns):
            df_feat[col.lower()] = pcs[:, i]

        dists = np.linalg.norm(
            X_std.values[:, None, :] - z_centroids[feat_cols].values[None, :, :],
            axis=2,
        )
        df_feat["cluster"] = z_centroids.index[np.argmin(dists, axis=1)]
        inv_d = 1.0 / np.maximum(dists, 1e-6)
        df_feat["membership"] = (inv_d / inv_d.sum(axis=1, keepdims=True)).max(axis=1)
        df_feat["hybrid"] = (df_feat["membership"] < 0.70).astype(int)
        data = df_feat

    hr_pq = gold_dir / "camera_hourly_profile.parquet"
    hr_csv = gold_dir / "camera_hourly_profile.csv"
    if hr_pq.exists():
        df_hr = pd.read_parquet(hr_pq)
    elif hr_csv.exists():
        df_hr = pd.read_csv(hr_csv)
    else:
        df_hr = None

    data = data.dropna(subset=["lat", "lon", "veh_density"]).copy()
    data["cluster"] = data["cluster"].astype(int)
    data["cluster_label"] = data["cluster"].map(CLUSTER_NAMES).fillna("Cluster " + data["cluster"].astype(str))
    data["zone_type"] = np.where(data.get("hybrid", 0) == 1, "Hybrid (<70%)", "Core Zone")
    data["veh_density_fmt"] = data["veh_density"].map(lambda x: f"{x:.2f}")
    data["occupancy_fmt"] = data["occupancy"].map(lambda x: f"{x:.3f}")
    data["membership_fmt"] = data["membership"].map(lambda x: f"{x:.1%}")
    return data, df_z, df_hr


@st.cache_data(show_spinner=False)
def build_voronoi_polygons(
    lons: tuple,
    lats: tuple,
    cluster_ids: tuple,
    merge_same_cluster: bool = True,
    fill_alpha: int = 120,
    buffer_deg: float = 0.015,
) -> list:
    if len(lons) < 3:
        return []

    pts = np.column_stack([np.asarray(lons, dtype=float), np.asarray(lats, dtype=float)])
    # Apply tiny deterministic jitter only if two cameras share identical coordinates
    unique_pts = np.empty_like(pts)
    seen = {}
    for i, (x, y) in enumerate(pts):
        key = (round(float(x), 7), round(float(y), 7))
        cnt = seen.get(key, 0)
        seen[key] = cnt + 1
        if cnt > 0:
            angle = cnt * 2.3999632
            r = 1.5e-5 * cnt
            unique_pts[i] = [x + r * np.cos(angle), y + r * np.sin(angle)]
        else:
            unique_pts[i] = [x, y]

    min_x, min_y = unique_pts.min(axis=0)
    max_x, max_y = unique_pts.max(axis=0)
    bbox_poly = box(min_x - buffer_deg, min_y - buffer_deg, max_x + buffer_deg, max_y + buffer_deg)
    hull_poly = MultiPoint(unique_pts).convex_hull.buffer(buffer_deg)
    clip_poly = bbox_poly.intersection(hull_poly)

    # Add 4 distant bounding corner points so every real point has a finite Voronoi region
    pad = max(max_x - min_x, max_y - min_y, 0.1) * 4.0
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    dummy_pts = np.array([
        [cx - pad, cy - pad],
        [cx + pad, cy - pad],
        [cx + pad, cy + pad],
        [cx - pad, cy + pad],
    ])
    vor = Voronoi(np.vstack([unique_pts, dummy_pts]))

    cell_polys = []
    for idx in range(len(unique_pts)):
        region_idx = vor.point_region[idx]
        vertices_idx = vor.regions[region_idx]
        if not vertices_idx or -1 in vertices_idx:
            continue
        poly = Polygon(vor.vertices[vertices_idx])
        if not poly.is_valid:
            poly = poly.buffer(0)
        clipped = poly.intersection(clip_poly)
        if not clipped.is_empty:
            cell_polys.append((int(cluster_ids[idx]), clipped))

    def geom_to_records(cid: int, geom) -> list:
        rgb = CLUSTER_PALETTE.get(cid, [148, 103, 189, 200])[:3]
        fill_color = [rgb[0], rgb[1], rgb[2], int(fill_alpha)]
        label = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        out = []
        for p in polys:
            if p.is_empty or p.geom_type != "Polygon":
                continue
            ext = [[float(x), float(y)] for x, y in p.exterior.coords]
            holes = [[[float(x), float(y)] for x, y in ring.coords] for ring in p.interiors]
            out.append({
                "cluster": cid,
                "cluster_label": label,
                "fill_color": fill_color,
                "polygon": [ext] + holes,
            })
        return out

    records = []
    if merge_same_cluster:
        by_cluster = {}
        for cid, geom in cell_polys:
            by_cluster.setdefault(cid, []).append(geom)
        for cid, geoms in by_cluster.items():
            merged = unary_union(geoms)
            records.extend(geom_to_records(cid, merged))
    else:
        for cid, geom in cell_polys:
            records.extend(geom_to_records(cid, geom))

    return records


# --- Sidebar: Data Source ---
st.sidebar.header("Data Source")
source_mode = st.sidebar.radio(
    "Load Data From",
    options=["Google Drive URL", "Local Folder"],
    index=0,
)

if "drive_refresh_token" not in st.session_state:
    st.session_state["drive_refresh_token"] = 0

if source_mode == "Google Drive URL":
    source_value = st.sidebar.text_input("Google Drive Folder Link", value=DEFAULT_DRIVE_URL)
    if st.sidebar.button("Sync Latest Data from Drive"):
        st.session_state["drive_refresh_token"] += 1
        st.cache_data.clear()
else:
    source_value = st.sidebar.text_input("Local Gold Folder Path", value=str(DEFAULT_LOCAL_DIR))

try:
    data, df_z, df_hr = load_data(source_mode, source_value, st.session_state["drive_refresh_token"])
except Exception as e:
    st.error(f"ไม่สามารถโหลดข้อมูลได้: {e}")
    st.info("ตรวจสอบว่าโฟลเดอร์ Google Drive เปิดแชร์แบบ 'Anyone with the link (Viewer)' และติดตั้ง `gdown` แล้ว")
    st.stop()

# Always re-apply CLUSTER_NAMES outside @st.cache_data so edits to CLUSTER_NAMES
# immediately update labels across Parts 1, 2, and 3 without stale cached strings.
data = data.copy()
data["cluster_label"] = data["cluster"].map(CLUSTER_NAMES).fillna("Cluster " + data["cluster"].astype(str))


# --- Sidebar: Filters ---
st.sidebar.header("Filters")


def density_points(vals, mantissas=(1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5)):
    lo, hi = math.floor(vals.min()), math.ceil(vals.max())
    if lo >= hi:
        return [lo, lo + 1]
    stops = set()
    for exp in range(int(math.log10(max(lo, 1))), int(math.log10(hi)) + 1):
        for m in mantissas:
            v = round(m * 10 ** exp, 1)
            if lo < v < hi:
                stops.add(v)
    return [float(lo)] + sorted(stops) + [float(hi)]


dens_stops = density_points(data["veh_density"])
dens_range = st.sidebar.select_slider(
    "Vehicle Density Range (veh/image)",
    options=dens_stops,
    value=(dens_stops[0], dens_stops[-1]),
    format_func=lambda v: f"{v:.1f}",
)

all_clusters = sorted(data["cluster"].unique())
selected_clusters = st.sidebar.multiselect(
    "Select Clusters",
    options=all_clusters,
    default=all_clusters,
    format_func=lambda c: CLUSTER_NAMES.get(c, f"Cluster {c}"),
)

only_hybrid = st.sidebar.checkbox("Show Hybrid Cameras Only (<70% membership)", value=False)

# --- Sidebar: Map & Voronoi Overlay Controls ---
st.sidebar.header("Map & Voronoi Overlay")
MAP_STYLES = {
    "Light": pdk.map_styles.CARTO_LIGHT,
    "Dark": pdk.map_styles.CARTO_DARK,
    "Road": pdk.map_styles.CARTO_ROAD,
}
if (
    st.get_option("server.enableStaticServing")
    and (Path(__file__).parent / "static" / "style.json").exists()
):
    MAP_STYLES["Offline"] = f"http://localhost:{st.get_option('server.port')}/app/static/style.json"

map_style = st.sidebar.selectbox(
    "Select Base Map Style",
    options=list(MAP_STYLES),
    index=list(MAP_STYLES).index("Offline") if "Offline" in MAP_STYLES else 0,
)

show_voronoi = st.sidebar.checkbox("Overlay Voronoi Zone Polygons", value=True)
merge_same_cluster = st.sidebar.checkbox(
    "Merge Adjacent Same-Cluster Zones (No Internal Borders)",
    value=True,
    disabled=not show_voronoi,
)
voronoi_opacity = st.sidebar.slider(
    "Voronoi Zone Opacity",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    disabled=not show_voronoi,
)
show_camera_dots = st.sidebar.checkbox("Show Camera Points on Top", value=True)

zoom_level = st.sidebar.slider(
    "Zoom Level",
    min_value=8,
    max_value=14,
    value=11,
    step=1,
)

# PCA / Feature Scatter Plot Axes
st.sidebar.header("Scatter Plot Axes")
axis_candidates = [
    "pc1", "pc2", "pc3", "veh_density", "occupancy", "weekend_ratio",
    "am_peak_ratio", "midday_ratio", "pm_peak_ratio", "evening_ratio",
    "hourly_cv", "share_moto", "share_heavy", "dist_rail_m", "pop_density",
]
avail_axes = [c for c in axis_candidates if c in data.columns]
x_axis = st.sidebar.selectbox("X-Axis", options=avail_axes, index=0)
y_axis = st.sidebar.selectbox("Y-Axis", options=avail_axes, index=1 if len(avail_axes) > 1 else 0)

# --- Map JPG Download Helpers ---
_KEEP_MAP_PIXELS_JS = """
<script>
const W = window.parent;
if (!W.__keepMapPixels) {
  W.__keepMapPixels = true;
  const orig = W.HTMLCanvasElement.prototype.getContext;
  W.HTMLCanvasElement.prototype.getContext = function (type, attrs) {
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      attrs = Object.assign({}, attrs, { preserveDrawingBuffer: true });
    }
    return orig.call(this, type, attrs);
  };
}
</script>
"""


def _show_html(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)


def enable_map_download():
    _show_html(_KEEP_MAP_PIXELS_JS, height=1)


def map_download_button(filename="map.jpg", label="Download map as JPG"):
    html = _KEEP_MAP_PIXELS_JS + f"""
<button id="dl" style="padding:6px 14px;border:1px solid #bbb;border-radius:6px;
  background:#fff;cursor:pointer;font:14px sans-serif">{label}</button>
<span id="msg" style="font:13px sans-serif;color:#c00;margin-left:8px"></span>
<script>
document.getElementById('dl').onclick = () => {{
  const msg = document.getElementById('msg');
  msg.textContent = '';
  try {{
    const me = window.frameElement;
    let map = null;
    for (const m of W.document.querySelectorAll('[data-testid="stDeckGlJsonChart"]')) {{
      if (m.compareDocumentPosition(me) & 4) map = m;
    }}
    if (!map) {{ msg.textContent = 'No map found above this button.'; return; }}

    const box = map.getBoundingClientRect();
    const dpr = W.devicePixelRatio || 1;
    const out = document.createElement('canvas');
    out.width = Math.round(box.width * dpr);
    out.height = Math.round(box.height * dpr);
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, out.width, out.height);
    const isBase = c => /(mapbox|maplibre)gl-canvas/.test(c.className);
    const canvases = [...map.querySelectorAll('canvas')]
      .sort((a, b) => isBase(b) - isBase(a));
    let wiped = false;
    for (const c of canvases) {{
      const r = c.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (gl && !gl.getContextAttributes().preserveDrawingBuffer) wiped = true;
      ctx.drawImage(c, (r.left - box.left) * dpr, (r.top - box.top) * dpr,
                    r.width * dpr, r.height * dpr);
    }}
    if (wiped) {{
      msg.textContent = 'Map was drawn before capture was enabled. Reload the page (F5) and try again.';
      return;
    }}

    const a = document.createElement('a');
    a.download = '{filename}';
    a.href = out.toDataURL('image/jpeg', 0.92);
    document.body.appendChild(a);
    a.click();
    a.remove();
  }} catch (e) {{
    msg.textContent = 'Could not capture map: ' + e.message;
  }}
}};
</script>
"""
    _show_html(html, height=45)


enable_map_download()

# --- Filter Data ---
filtered_data = data[
    (data["veh_density"] >= dens_range[0])
    & (data["veh_density"] <= dens_range[1])
    & (data["cluster"].isin(selected_clusters))
].copy()

if only_hybrid:
    filtered_data = filtered_data[filtered_data["hybrid"] == 1]

if filtered_data.empty:
    st.warning("No cameras match the current filter selection.")
    st.stop()

# --- Key Metrics ---
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Cameras", f"{len(filtered_data)} / {len(data)}")
with col2:
    core_cnt = int((filtered_data["zone_type"] == "Core Zone").sum())
    st.metric("Core Zone Cameras", f"{core_cnt} ({core_cnt / len(filtered_data):.0%})")
with col3:
    st.metric("Avg Vehicle Density", f"{filtered_data['veh_density'].mean():.2f}")
with col4:
    st.metric("Avg Occupancy", f"{filtered_data['occupancy'].mean():.3f}")
with col5:
    st.metric("Districts Covered", filtered_data["district"].nunique())


def base_hover_data(extra_cols=None):
    cols = {
        "cam": True,
        "district": True,
        "road_name": True,
        "cluster_label": True,
        "zone_type": True,
        "membership": ":.1%",
        "veh_density": ":.2f",
        "occupancy": ":.3f",
    }
    if extra_cols:
        cols.update(extra_cols)
    return cols


# --- 1. Spatial Cluster Map (Voronoi Zone Overlay + Camera ScatterplotLayer) ---
st.header("1. Traffic Zone Spatial Cluster Map")

legend_items = []
for cid in sorted(filtered_data["cluster"].unique()):
    hex_color = CLUSTER_HEX_COLORS.get(cid, "#9467bd")
    label = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
    legend_items.append(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;margin-bottom:6px;font-size:0.9rem;">'
        f'<span style="display:inline-block;width:13px;height:13px;border-radius:3px;'
        f'background:{hex_color};border:1px solid rgba(128,128,128,0.45);flex-shrink:0;"></span>'
        f'<span>{label}</span>'
        f'</span>'
    )
st.markdown(
    f'<div style="display:flex;flex-wrap:wrap;align-items:center;margin:4px 0 10px 0;">{"".join(legend_items)}</div>',
    unsafe_allow_html=True,
)

filtered_data["color"] = filtered_data["cluster"].map(
    lambda c: CLUSTER_PALETTE.get(c, [148, 103, 189, 220])
)

map_layers = []

if show_voronoi:
    voronoi_records = build_voronoi_polygons(
        lons=tuple(filtered_data["lon"].round(7).tolist()),
        lats=tuple(filtered_data["lat"].round(7).tolist()),
        cluster_ids=tuple(filtered_data["cluster"].astype(int).tolist()),
        merge_same_cluster=merge_same_cluster,
        fill_alpha=int(round(voronoi_opacity * 255)),
    )
    if voronoi_records:
        voronoi_records = [
            {**r, "cluster_label": CLUSTER_NAMES.get(r["cluster"], f"Cluster {r['cluster']}")}
            for r in voronoi_records
        ]
        voronoi_layer = pdk.Layer(
            "PolygonLayer",
            voronoi_records,
            get_polygon="polygon",
            get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 210],
            line_width_min_pixels=1.2 if merge_same_cluster else 0.8,
            stroked=True,
            filled=True,
            pickable=not show_camera_dots,
            auto_highlight=not show_camera_dots,
        )
        map_layers.append(voronoi_layer)

if show_camera_dots or not map_layers:
    cluster_layer = pdk.Layer(
        "ScatterplotLayer",
        filtered_data,
        get_position=["lon", "lat"],
        get_color="color",
        get_radius=145,
        radius_min_pixels=3.5,
        radius_max_pixels=9,
        stroked=True,
        get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=1,
        pickable=True,
    )
    map_layers.append(cluster_layer)

map_tooltip = (
    {
        "html": "<b>{cluster_label}</b> ({zone_type})<br/>"
        "<b>Camera:</b> [{cam}] {name_th}<br/>"
        "<b>District:</b> {district} | <b>Road:</b> {road_name}<br/>"
        "<b>Veh Density:</b> {veh_density_fmt} | <b>Occupancy:</b> {occupancy_fmt}<br/>"
        "<b>Membership:</b> {membership_fmt}"
    }
    if (show_camera_dots or not show_voronoi)
    else {"html": "<b>{cluster_label}</b>"}
)

st.pydeck_chart(
    pdk.Deck(
        layers=map_layers,
        initial_view_state=pdk.ViewState(
            latitude=filtered_data["lat"].mean(),
            longitude=filtered_data["lon"].mean(),
            zoom=zoom_level,
            pitch=0,
        ),
        map_style=MAP_STYLES[map_style],
        tooltip=map_tooltip,
    ),
    height=620,
)
map_download_button("cctv_cluster_map.jpg")

# Cluster Statistics Summary (Table & Sample Cameras, No Heatmap)
with st.expander("View Cluster Statistics & Sample Cameras", expanded=False):
    summary_rows = []
    for cluster_id in sorted(filtered_data["cluster"].unique()):
        c_data = filtered_data[filtered_data["cluster"] == cluster_id]
        row = {
            "Cluster": CLUSTER_NAMES.get(cluster_id, f"Cluster {cluster_id}"),
            "Cameras": len(c_data),
            "Core (%)": f"{(c_data['zone_type'] == 'Core Zone').mean():.1%}",
            "Avg Veh Density": round(c_data["veh_density"].mean(), 2),
            "Avg Occupancy": round(c_data["occupancy"].mean(), 3),
            "Avg Membership": f"{c_data['membership'].mean():.1%}",
            "Districts": c_data["district"].nunique(),
        }
        if "share_moto" in c_data.columns:
            row["Moto Share"] = f"{c_data['share_moto'].mean():.1%}"
        if "share_heavy" in c_data.columns:
            row["Heavy Share"] = f"{c_data['share_heavy'].mean():.1%}"
        summary_rows.append(row)

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if df_z is not None:
        st.write("**Cluster Feature Centroids (Standardized Z-Scores):**")
        z_table = df_z.copy()
        z_table["cluster"] = z_table["cluster"].map(
            lambda c: CLUSTER_NAMES.get(int(c), f"Cluster {c}")
        )
        st.dataframe(z_table.round(2), use_container_width=True, hide_index=True)

    for cluster_id in sorted(filtered_data["cluster"].unique()):
        c_data = filtered_data[filtered_data["cluster"] == cluster_id]
        st.markdown(f"**{CLUSTER_NAMES.get(cluster_id, f'Cluster {cluster_id}')}** ({len(c_data)} cameras)")
        districts_list = c_data["district"].dropna().unique()
        st.caption(
            "Districts: "
            + ", ".join(districts_list[:10])
            + (f" ... (+{len(districts_list) - 10} more)" if len(districts_list) > 10 else "")
        )
        sample_cols = [
            "cam", "name_th", "district", "road_name", "veh_density",
            "occupancy", "am_peak_ratio", "pm_peak_ratio", "membership", "zone_type",
        ]
        st.dataframe(
            c_data[[c for c in sample_cols if c in c_data.columns]].head(5),
            use_container_width=True,
            hide_index=True,
        )


# --- 2. Cluster Separation & Distribution ---
st.header("2. Cluster Separation & Traffic Density Distribution")

tab_pca, tab_hist = st.tabs(["Feature / PCA Scatter Plot", "Vehicle Density Distribution"])

with tab_pca:
    pca_hover = base_hover_data({
        "share_moto": ":.1%",
        "share_heavy": ":.1%",
        x_axis: ":.3f",
        y_axis: ":.3f",
    })
    pca_hover = {k: v for k, v in pca_hover.items() if k in filtered_data.columns}

    fig_pca = px.scatter(
        filtered_data,
        x=x_axis,
        y=y_axis,
        color="cluster_label",
        symbol="zone_type",
        hover_name="name_th",
        hover_data=pca_hover,
        title=f"{x_axis} vs {y_axis} by Traffic Cluster",
        labels={"cluster_label": "Cluster", "zone_type": "Zone Type"},
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
    )
    fig_pca.update_traces(marker=dict(size=10, opacity=0.88, line=dict(width=1, color="white")))
    st.plotly_chart(fig_pca, use_container_width=True)

with tab_hist:
    fig_hist = px.histogram(
        filtered_data,
        x="veh_density",
        color="cluster_label",
        nbins=40,
        barmode="overlay",
        title="Distribution of Mean Vehicle Density by Cluster",
        labels={"veh_density": "Mean Vehicles per Image", "cluster_label": "Cluster"},
        color_discrete_map=CLUSTER_COLOR_MAP,
        category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# --- 3. Deep-Dive Cluster Insights (from 07_final_insights.ipynb) ---
st.header("3. Deep-Dive Cluster Insights")

insight_tabs = st.tabs([
    "1. Land Use vs. Cluster",
    "2. Congestion vs. Throughput",
    "3. Night Economy",
    "4. Hourly Profile & Volatility",
    "5. Heavy Vehicle & Safety Risk",
])

# Insight 1: Land Use vs. Traffic Behavior Mismatch (Cluster Composition Stacked Bar instead of Heatmap)
with insight_tabs[0]:
    st.subheader("Land Use vs. Traffic Behavior Mismatch (ผังเมืองกับพฤติกรรมจราจรจริง)")
    st.caption(
        "เปรียบเทียบสัดส่วนการกระจายตัวของแต่ละ Traffic Cluster ภายในประเภทการใช้ประโยชน์ที่ดินทางการ (landuse_main) "
        "เพื่อระบุโซนที่พฤติกรรมจราจรจริงแตกต่างจากผังเมืองที่กำหนด"
    )
    landuse_col = (
        "landuse_main"
        if "landuse_main" in filtered_data.columns
        else next((col for col in filtered_data.columns if "land" in col.lower() or "zone_use" in col.lower()), None)
    )
    if landuse_col and filtered_data[landuse_col].dropna().shape[0] > 0:
        ct_pct = pd.crosstab(
            filtered_data[landuse_col],
            filtered_data["cluster_label"],
            normalize="index",
        ) * 100
        ct_counts = pd.crosstab(filtered_data[landuse_col], filtered_data["cluster_label"])

        ct_long = (
            ct_pct.reset_index()
            .melt(id_vars=landuse_col, var_name="cluster_label", value_name="percentage")
        )
        ct_counts_long = (
            ct_counts.reset_index()
            .melt(id_vars=landuse_col, var_name="cluster_label", value_name="camera_count")
        )
        ct_long = ct_long.merge(ct_counts_long, on=[landuse_col, "cluster_label"])

        fig_landuse = px.bar(
            ct_long,
            x="percentage",
            y=landuse_col,
            color="cluster_label",
            orientation="h",
            text=ct_long["percentage"].map(lambda v: f"{v:.1f}%" if v >= 6 else ""),
            hover_data={"camera_count": True, "percentage": ":.1f"},
            title="Traffic Cluster Composition (%) by Official Land Use Zone",
            labels={
                "percentage": "Share of Cameras (%)",
                landuse_col: "Official Land Use",
                "cluster_label": "Cluster",
                "camera_count": "Cameras",
            },
            color_discrete_map=CLUSTER_COLOR_MAP,
            category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
        )
        fig_landuse.update_layout(barmode="stack", xaxis_range=[0, 100], height=500)
        st.plotly_chart(fig_landuse, use_container_width=True)

        with st.expander("View Land Use vs. Cluster Breakdown Table (%)", expanded=False):
            st.dataframe(ct_pct.round(1), use_container_width=True)
    else:
        st.info("ไม่พบคอลัมน์ข้อมูลการใช้ประโยชน์ที่ดิน (landuse_main) ในชุดข้อมูลที่โหลด")

# Insight 2: Congestion vs. Throughput
with insight_tabs[1]:
    st.subheader("Congestion vs. Throughput (รถติดสะสม vs. รถวิ่งผ่านคล่องตัว)")
    st.caption(
        "• High Throughput (High Density, Low Occupancy): ปริมาณรถมากแต่ระบายได้คล่องตัว\n"
        "• Gridlock Zone (Low/Medium Density, High Occupancy): รถจอดแช่หรือเคลื่อนตัวได้ช้า"
    )
    if {"veh_density", "occupancy"}.issubset(filtered_data.columns):
        fig_cong = px.scatter(
            filtered_data,
            x="veh_density",
            y="occupancy",
            color="cluster_label",
            symbol="zone_type",
            hover_name="name_th",
            hover_data={k: v for k, v in base_hover_data().items() if k in filtered_data.columns},
            title="Congestion vs. Throughput Analysis by Traffic Cluster",
            labels={
                "veh_density": "Vehicle Density (veh/image)",
                "occupancy": "Road Occupancy",
                "cluster_label": "Cluster",
                "zone_type": "Zone Type",
            },
            color_discrete_map=CLUSTER_COLOR_MAP,
            category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
        )
        fig_cong.add_vline(
            x=filtered_data["veh_density"].median(),
            line_dash="dash",
            line_color="gray",
            annotation_text="Median Density",
        )
        fig_cong.add_hline(
            y=filtered_data["occupancy"].median(),
            line_dash="dot",
            line_color="gray",
            annotation_text="Median Occupancy",
        )
        fig_cong.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="white")))
        st.plotly_chart(fig_cong, use_container_width=True)
    else:
        st.info("ไม่พบคอลัมน์ veh_density หรือ occupancy")

# Insight 3: Night Economy Indicator
with insight_tabs[2]:
    st.subheader("Night Economy Indicator (สัญญาณชีพของเศรษฐกิจกลางคืน)")
    st.caption(
        "วิเคราะห์ความสัมพันธ์ระหว่างสัดส่วนปริมาณรถช่วงค่ำ (evening_ratio) กับจำนวนร้านอาหารและแหล่งท่องเที่ยวกลางคืน (poi_food_nightlife) ของแต่ละ Cluster"
    )
    if {"poi_food_nightlife", "evening_ratio"}.issubset(filtered_data.columns):
        night_hover = base_hover_data({
            "poi_food_nightlife": True,
            "evening_ratio": ":.3f",
        })
        fig_night = px.scatter(
            filtered_data,
            x="poi_food_nightlife",
            y="evening_ratio",
            color="cluster_label",
            symbol="zone_type",
            hover_name="name_th",
            hover_data={k: v for k, v in night_hover.items() if k in filtered_data.columns},
            title="Night Economy Analysis: Evening Traffic Ratio vs. Food & Nightlife POIs",
            labels={
                "poi_food_nightlife": "Number of Food & Nightlife POIs",
                "evening_ratio": "Evening Traffic Ratio",
                "cluster_label": "Cluster",
                "zone_type": "Zone Type",
            },
            color_discrete_map=CLUSTER_COLOR_MAP,
            category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
        )
        fig_night.add_vline(
            x=filtered_data["poi_food_nightlife"].median(),
            line_dash="dash",
            line_color="gray",
            annotation_text="Median POIs",
        )
        fig_night.add_hline(
            y=filtered_data["evening_ratio"].median(),
            line_dash="dot",
            line_color="gray",
            annotation_text="Median Evening Ratio",
        )
        fig_night.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="white")))
        st.plotly_chart(fig_night, use_container_width=True)
    else:
        st.info("ไม่พบคอลัมน์ poi_food_nightlife หรือ evening_ratio ในชุดข้อมูลที่โหลด")

# Insight 4: Hourly Traffic Profiles & Volatility (CV)
with insight_tabs[3]:
    st.subheader("Traffic Volatility & Predictability (รูปแบบรายชั่วโมงและความผันผวนของแต่ละ Cluster)")
    st.caption(
        "วิเคราะห์ค่าเฉลี่ยปริมาณรถรายชั่วโมง (0–23 น.) และดัชนีความผันผวน Coefficient of Variation (CV = Std / Mean) แยกตาม Cluster"
    )
    if df_hr is not None and {"cam", "hour"}.issubset(df_hr.columns):
        val_col = "veh_mean" if "veh_mean" in df_hr.columns else next(
            (c for c in df_hr.columns if c not in {"cam", "hour"}), None
        )
        if val_col:
            df_hr_merged = df_hr.merge(
                filtered_data[["cam", "cluster", "cluster_label"]],
                on="cam",
                how="inner",
            )
            if not df_hr_merged.empty:
                hourly_profile = (
                    df_hr_merged.groupby(["cluster", "cluster_label", "hour"])[val_col]
                    .agg(mean="mean", std="std")
                    .reset_index()
                )
                hourly_profile["cv"] = np.where(
                    hourly_profile["mean"] > 0,
                    hourly_profile["std"] / hourly_profile["mean"],
                    np.nan,
                )

                fig_hr_mean = px.line(
                    hourly_profile,
                    x="hour",
                    y="mean",
                    color="cluster_label",
                    markers=True,
                    title="Average Hourly Traffic Profile by Cluster (0–23h)",
                    labels={
                        "hour": "Hour of Day (0-23)",
                        "mean": f"Average Vehicle Count ({val_col})",
                        "cluster_label": "Cluster",
                    },
                    color_discrete_map=CLUSTER_COLOR_MAP,
                    category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
                )
                fig_hr_mean.update_xaxes(dtick=1)
                st.plotly_chart(fig_hr_mean, use_container_width=True)

                fig_hr_cv = px.line(
                    hourly_profile,
                    x="hour",
                    y="cv",
                    color="cluster_label",
                    markers=True,
                    title="Traffic Volatility Index (CV = Std / Mean) by Hour & Cluster",
                    labels={
                        "hour": "Hour of Day (0-23)",
                        "cv": "Coefficient of Variation (CV)",
                        "cluster_label": "Cluster",
                    },
                    color_discrete_map=CLUSTER_COLOR_MAP,
                    category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
                )
                fig_hr_cv.update_xaxes(dtick=1)
                st.plotly_chart(fig_hr_cv, use_container_width=True)
            else:
                st.warning("ไม่พบข้อมูลรายชั่วโมงที่ตรงกับกล้องที่เลือกในตัวกรองปัจจุบัน")
        else:
            st.info("ไม่พบคอลัมน์ค่าปริมาณรถใน camera_hourly_profile")
    else:
        st.info("ไม่พบไฟล์ camera_hourly_profile.parquet ในโฟลเดอร์ข้อมูล")

# Insight 5: Heavy Vehicle Routing & Urban Safety
with insight_tabs[4]:
    st.subheader("Heavy Vehicle Routing & Urban Safety (จุดเสี่ยงรถบรรทุกและผลกระทบต่อชุมชน)")
    st.caption(
        "เปรียบเทียบความหนาแน่นประชากร (pop_density) กับสัดส่วนรถบรรทุกขนาดใหญ่ (share_heavy) "
        "เพื่อระบุพื้นที่ชุมชนที่มีความเสี่ยงด้านความปลอดภัยและฝุ่น PM 2.5 สูง (High Pop Density + High Heavy Share)"
    )
    if {"pop_density", "share_heavy"}.issubset(filtered_data.columns):
        heavy_hover = base_hover_data({
            "pop_density": ":.0f",
            "share_heavy": ":.1%",
        })
        fig_heavy = px.scatter(
            filtered_data,
            x="pop_density",
            y="share_heavy",
            color="cluster_label",
            symbol="zone_type",
            hover_name="name_th",
            hover_data={k: v for k, v in heavy_hover.items() if k in filtered_data.columns},
            title="Heavy Vehicle Share vs. Population Density by Traffic Cluster",
            labels={
                "pop_density": "Population Density (people / sq.km)",
                "share_heavy": "Heavy Vehicle Share",
                "cluster_label": "Cluster",
                "zone_type": "Zone Type",
            },
            color_discrete_map=CLUSTER_COLOR_MAP,
            category_orders={"cluster_label": [CLUSTER_NAMES[i] for i in sorted(CLUSTER_NAMES)]},
        )
        med_pop = filtered_data["pop_density"].median()
        med_heavy = filtered_data["share_heavy"].median()
        fig_heavy.add_vline(
            x=med_pop,
            line_dash="dash",
            line_color="gray",
            annotation_text="Median Pop Density",
        )
        fig_heavy.add_hline(
            y=med_heavy,
            line_dash="dot",
            line_color="gray",
            annotation_text="Median Heavy Share",
        )
        fig_heavy.update_traces(marker=dict(size=10, opacity=0.88, line=dict(width=1, color="white")))
        st.plotly_chart(fig_heavy, use_container_width=True)

        high_risk = filtered_data[
            (filtered_data["pop_density"] >= med_pop) & (filtered_data["share_heavy"] >= med_heavy)
        ].sort_values("share_heavy", ascending=False)
        if not high_risk.empty:
            with st.expander(f"View High-Risk Cameras ({len(high_risk)} cameras above both medians)", expanded=False):
                risk_cols = ["cam", "name_th", "district", "road_name", "cluster_label", "pop_density", "share_heavy", "veh_density"]
                st.dataframe(
                    high_risk[[c for c in risk_cols if c in high_risk.columns]].head(15),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.info("ไม่พบคอลัมน์ pop_density หรือ share_heavy ในชุดข้อมูลที่โหลด")