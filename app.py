import io as std_io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy import ndimage as ndi
from skimage import color, feature, filters, io, measure, morphology, segmentation

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="BrainScope | Histology Analysis",
    page_icon="🔬",
    layout="wide",
)

# ---------------- Minimal Modern Styling ----------------
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(37, 99, 235, 0.08);
            border: 1px solid rgba(37, 99, 235, 0.25);
            padding: 0.8rem 1rem;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Header ----------------
st.title("🔬 BrainScope")
st.caption(
    "Computational Brain Histology & Cell Nuclei Analysis · Classical CV Pipeline "
    "(Educational / Research-Method Prototype — Not for Clinical Diagnosis)"
)

# ---------------- Sidebar Controls ----------------
st.sidebar.header("Input & Parameters")
uploaded_file = st.sidebar.file_uploader(
    "Upload microscopy image (.tif, .png, .jpg)",
    type=["tif", "tiff", "png", "jpg", "jpeg"],
)

sigma = st.sidebar.slider("Gaussian Denoise (sigma)", 0.5, 5.0, 2.0, 0.1)
max_noise_size = st.sidebar.slider("Remove small specks (px²)", 20, 500, 150, 10)
min_distance = st.sidebar.slider("Watershed min peak distance (px)", 5, 40, 18, 1)

st.sidebar.divider()
st.sidebar.info(
    "Using **classical computer vision** (Gaussian smoothing, Otsu thresholding, "
    "and Euclidean Distance Watershed) — no black-box ML claims."
)

# ---------------- Load Image ----------------
@st.cache_data
def load_default_image():
    return io.imread("data/raw/sample_nuclei.tif")

if uploaded_file is not None:
    raw_img = io.imread(std_io.BytesIO(uploaded_file.read()))
    if raw_img.ndim == 3:
        raw_img = color.rgb2gray(raw_img[:, :, :3])
    source_name = uploaded_file.name
else:
    raw_img = load_default_image()
    source_name = "sample_nuclei.tif (default)"

# ---------------- Processing Pipeline ----------------
denoised = filters.gaussian(raw_img, sigma=sigma)
thresh = filters.threshold_otsu(denoised)
binary_raw = denoised > thresh

clean_mask = morphology.remove_small_objects(binary_raw, max_size=max_noise_size)
clean_mask = morphology.remove_small_holes(clean_mask, max_size=max_noise_size)

# Before Watershed count
raw_labels = measure.label(clean_mask)
num_before_ws = int(raw_labels.max())

# Watershed segmentation
distance = ndi.distance_transform_edt(clean_mask)
coords = feature.peak_local_max(distance, min_distance=min_distance, labels=clean_mask)
peak_mask = np.zeros(distance.shape, dtype=bool)
if len(coords) > 0:
    peak_mask[tuple(coords.T)] = True
markers, _ = ndi.label(peak_mask)
ws_labels = segmentation.watershed(-distance, markers, mask=clean_mask)
num_after_ws = int(ws_labels.max())

# Quantitative features
props = measure.regionprops_table(
    ws_labels,
    intensity_image=raw_img,
    properties=("label", "area", "perimeter", "eccentricity", "mean_intensity"),
)
df = pd.DataFrame(props)
if not df.empty:
    df["circularity"] = (4 * np.pi * df["area"]) / np.maximum(df["perimeter"] ** 2, 1e-6)
    mean_area = df["area"].mean()
    mean_circ = df["circularity"].mean()
else:
    mean_area = 0.0
    mean_circ = 0.0

# ---------------- KPI Row ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Nuclei (Before WS)", f"{num_before_ws}")
k2.metric("Nuclei (After WS)", f"{num_after_ws}", delta=f"{num_after_ws - num_before_ws:+d} split")
k3.metric("Mean Area (px²)", f"{mean_area:.1f}")
k4.metric("Otsu Threshold", f"{thresh:.3f}")

st.divider()

# ---------------- Tabs ----------------
tab1, tab2, tab3 = st.tabs([
    "Segmentation Pipeline",
    "Distance Transform & Stats",
    "Quantitative Report (CSV)",
])

with tab1:
    st.subheader(f"Stage A Pipeline — {source_name}")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    panels = [
        (raw_img, "gray", "1. Original Image"),
        (denoised, "gray", f"2. Denoised (σ={sigma})"),
        (clean_mask, "gray", "3. Cleaned Otsu Mask"),
        (ws_labels, "nipy_spectral", f"4. Watershed ({num_after_ws} nuclei)"),
    ]
    for ax, (im, cmap, title) in zip(axes, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Euclidean Distance Transform")
        fig_d, ax_d = plt.subplots(figsize=(5.5, 4.2))
        ax_d.imshow(distance, cmap="inferno")
        ax_d.set_title("Peaks mark cell centers for Watershed")
        ax_d.axis("off")
        plt.tight_layout()
        st.pyplot(fig_d, use_container_width=True)
        plt.close(fig_d)

    with c2:
        st.subheader("Nucleus Area Distribution")
        fig_h, ax_h = plt.subplots(figsize=(5.5, 4.2))
        if not df.empty:
            ax_h.hist(df["area"], bins=10, color="#2563eb", edgecolor="white", alpha=0.9)
            ax_h.set_xlabel("Area (px²)")
            ax_h.set_ylabel("Count")
            ax_h.set_title("Distribution of Segmented Nuclei Areas")
        plt.tight_layout()
        st.pyplot(fig_h, use_container_width=True)
        plt.close(fig_h)

with tab3:
    st.subheader("Per-Nucleus Morphological Measurements")
    st.dataframe(df.round(3), use_container_width=True, hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Measurements CSV",
        data=csv_bytes,
        file_name="brainscope_cell_measurements.csv",
        mime="text/csv",
    )
