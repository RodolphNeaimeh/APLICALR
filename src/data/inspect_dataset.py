from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Locate the project using this script's location.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
RESULTS_DIR = PROJECT_ROOT / "results"

# Image–mask pair to inspect.
SAMPLE_ID = "1_1"


def main():
    # Count ultrasound files separately from mask files.
    image_files = [
        path for path in TRAIN_DIR.glob("*.tif")
        if not path.stem.endswith("_mask")
    ]
    mask_files = list(TRAIN_DIR.glob("*_mask.tif"))

    print(f"Ultrasound images: {len(image_files)}")
    print(f"Mask files: {len(mask_files)}")

    # Load the selected image and its matching mask.
    image_path = TRAIN_DIR / f"{SAMPLE_ID}.tif"
    mask_path = TRAIN_DIR / f"{SAMPLE_ID}_mask.tif"

    with Image.open(image_path) as file:
        image = np.array(file)

    with Image.open(mask_path) as file:
        mask = np.array(file)

    print(f"\nSelected image: {image_path.name}")
    print(f"Image shape (height, width): {image.shape}")
    print(f"Mask shape (height, width): {mask.shape}")
    print(f"Image data type: {image.dtype}")
    print(f"Mask pixel values: {np.unique(mask)}")

    # Check that both arrays are grayscale and aligned in size.
    if image.ndim != 2 or mask.ndim != 2:
        raise ValueError("Expected a grayscale image and a grayscale mask.")

    if image.shape != mask.shape:
        raise ValueError("The image and mask have different dimensions.")

    # True means an annotated pixel; False means background.
    binary_mask = mask > 0
    print(f"Annotated pixels: {100 * binary_mask.mean():.2f}%")

    if not binary_mask.any():
        print("Empty mask: no target region is annotated in this example.")

    # Create a red overlay, transparent outside the annotated region.
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[..., 0] = 1.0
    overlay[..., 3] = binary_mask * 0.45

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5), layout="constrained"
    )

    axes[0].imshow(image, cmap="gray", interpolation="nearest")
    axes[0].set_title("Original ultrasound")

    axes[1].imshow(
        binary_mask, cmap="gray", vmin=0, vmax=1,
        interpolation="nearest"
    )
    axes[1].set_title("Provided annotation mask")

    axes[2].imshow(image, cmap="gray", interpolation="nearest")
    axes[2].imshow(overlay, interpolation="nearest")
    axes[2].set_title("Annotation overlay")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(f"Dataset inspection — sample {SAMPLE_ID}")

    # Save the figure in the results folder.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"{SAMPLE_ID}_inspection.png"
    fig.savefig(output_path, dpi=150)
    print(f"\nFigure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()