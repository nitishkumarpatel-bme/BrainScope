import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import io, filters, morphology, measure, segmentation, feature

# 1. Load & preprocess (same as Step 5)
raw_path = "data/raw/sample_nuclei.tif"
img = io.imread(raw_path)
denoised = filters.gaussian(img, sigma=2.0)
thresh = filters.threshold_otsu(denoised)
clean_mask = morphology.remove_small_objects(denoised > thresh, min_size=150)
clean_mask = morphology.remove_small_holes(clean_mask, area_threshold=150)

# 2. Watershed to split touching nuclei
distance = ndi.distance_transform_edt(clean_mask)
coords = feature.peak_local_max(distance, min_distance=18, labels=clean_mask)
mask_peaks = np.zeros(distance.shape, dtype=bool)
mask_peaks[tuple(coords.T)] = True
markers, _ = ndi.label(mask_peaks)
ws_labels = segmentation.watershed(-distance, markers, mask=clean_mask)

num_raw = measure.label(clean_mask).max()
num_ws = ws_labels.max()

# 3. Quantitative morphological analysis
props = measure.regionprops_table(
    ws_labels,
    intensity_image=img,
    properties=("label", "area", "perimeter", "eccentricity", "mean_intensity"),
)
df = pd.DataFrame(props)
df["circularity"] = (4 * np.pi * df["area"]) / np.maximum(df["perimeter"] ** 2, 1e-6)

csv_path = "data/processed/cell_measurements.csv"
df.to_csv(csv_path, index=False)

print("=== BrainScope Step 6: Watershed & Quantitative Analysis ===")
print(f"Objects BEFORE Watershed (connected components): {num_raw}")
print(f"Objects AFTER Watershed  (split touching cells): {num_ws}")
print(f"Saved quantitative CSV to: {csv_path}\n")
print(df[["label", "area", "perimeter", "eccentricity", "circularity"]].head(8).to_string(index=False))

# 4. Visualize Before vs After Watershed + Area Distribution
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].imshow(distance, cmap="inferno")
axes[0].set_title("1. Distance Transform")
axes[0].axis("off")

axes[1].imshow(ws_labels, cmap="nipy_spectral")
axes[1].set_title(f"2. Watershed Result ({num_ws} nuclei)")
axes[1].axis("off")

axes[2].hist(df["area"], bins=10, color="#16a34a", edgecolor="black", alpha=0.85)
axes[2].set_title("3. Nucleus Area Distribution (px²)")
axes[2].set_xlabel("Area (pixels)")
axes[2].set_ylabel("Count")

plt.tight_layout()
out_path = "data/processed/03_watershed_analysis.png"
plt.savefig(out_path, dpi=150)
print(f"Saved figure to: {out_path}")
plt.show()
