import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, filters, morphology, measure

# 1. Load the saved raw microscopy slice
raw_path = "data/raw/sample_nuclei.tif"
img = io.imread(raw_path)

# 2. Preprocessing: Gaussian smoothing to reduce sensor noise
denoised = filters.gaussian(img, sigma=2.0)

# 3. Classical Segmentation: Otsu automatic thresholding
thresh = filters.threshold_otsu(denoised)
binary_mask = denoised > thresh

# 4. Morphological cleanup (remove tiny specks, fill small holes)
clean_mask = morphology.remove_small_objects(binary_mask, min_size=150)
clean_mask = morphology.remove_small_holes(clean_mask, area_threshold=150)

# 5. Connected-component labeling to count distinct objects
labels = measure.label(clean_mask)
num_cells = labels.max()

print("=== BrainScope Stage A: Classical Detection ===")
print(f"Otsu threshold (normalized 0-1): {thresh:.4f}")
print(f"Detected candidate nuclei      : {num_cells}")

# 6. Visualize the full 4-panel pipeline
fig, axes = plt.subplots(2, 2, figsize=(10, 9))

axes[0, 0].imshow(img, cmap="gray")
axes[0, 0].set_title("1. Original Microscopy Slice")
axes[0, 0].axis("off")

axes[0, 1].imshow(denoised, cmap="gray")
axes[0, 1].set_title("2. Gaussian Denoised (sigma=2.0)")
axes[0, 1].axis("off")

axes[1, 0].imshow(clean_mask, cmap="gray")
axes[1, 0].set_title(f"3. Binary Mask (Otsu={thresh:.3f})")
axes[1, 0].axis("off")

axes[1, 1].imshow(labels, cmap="nipy_spectral")
axes[1, 1].set_title(f"4. Detected Objects: {num_cells}")
axes[1, 1].axis("off")

plt.tight_layout()
out_path = "data/processed/02_detection.png"
plt.savefig(out_path, dpi=150)
print(f"Saved detection figure to: {out_path}")
plt.show()
