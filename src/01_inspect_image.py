import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, io

# Ensure output folders exist
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# 1. Load a real 2D microscopy slice (nuclei channel from cells3d)
volume = data.cells3d()
nuclei_slice = volume[30, 1, :, :]  # middle z-slice, nuclei channel

# Save raw slice locally
raw_path = "data/raw/sample_nuclei.tif"
io.imsave(raw_path, nuclei_slice, check_contrast=False)

# 2. Reload from disk & inspect fundamental image properties
img = io.imread(raw_path)

print("=== BrainScope Image Inspection ===")
print(f"File path    : {raw_path}")
print(f"Shape (H,W)  : {img.shape}")
print(f"Data type    : {img.dtype}")
print(f"Min intensity: {img.min()}")
print(f"Max intensity: {img.max()}")
print(f"Mean         : {img.mean():.2f}")
print(f"Std Dev      : {img.std():.2f}")

# 3. Plot the image alongside its pixel intensity histogram
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(img, cmap="gray")
axes[0].set_title("Raw Microscopy Slice (Nuclei)")
axes[0].axis("off")

axes[1].hist(img.ravel(), bins=64, color="#2563eb", edgecolor="none")
axes[1].set_title("Pixel Intensity Histogram")
axes[1].set_xlabel("Pixel Intensity")
axes[1].set_ylabel("Count")

plt.tight_layout()
out_path = "data/processed/01_inspection.png"
plt.savefig(out_path, dpi=150)
print(f"Saved inspection figure to: {out_path}")
plt.show()
