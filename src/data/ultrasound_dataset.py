r"""Load APLICALR image-mask pairs for PyTorch and preview the training inputs.

Place this file in src/data, then run it from the project directory:
    .\.venv\Scripts\python.exe .\src\data\ultrasound_dataset.py

Input: data/processed/train.csv and val.csv from split_dataset.py.
Output: results/preprocessing_preview.png (existing training annotations).
This script does not train a model. Original images and CSVs are only read.
"""

from pathlib import Path
import argparse
import csv
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
# Height, width. Both are divisible by 16 for a four-level U-Net.
# This rectangle closely matches the original 420:580 aspect ratio.
SIZE_HW = (256, 352)
BATCH_SIZE = 4
SEED = 42


class UltrasoundDataset(Dataset):
    """Read one CSV row and return its image, target mask, and sample ID.

    Each image/mask is a float32 tensor with shape [1, height, width].
    Image values are in [0, 1]; mask values are exactly 0 or 1.
    The leading 1 is the single grayscale channel.
    No random augmentation is applied at this stage.
    """

    def __init__(self, csv_path, root=ROOT, size_hw=SIZE_HW):
        self.root = Path(root).resolve()
        self.size_hw = tuple(size_hw)
        if (len(self.size_hw) != 2
                or any(not isinstance(value, int) or value <= 0
                       for value in self.size_hw)):
            raise ValueError("size_hw must contain two positive integers: height, width.")

        csv_path = Path(csv_path)
        if not csv_path.is_absolute():
            csv_path = self.root / csv_path
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split file: {csv_path}. Run split_dataset.py first.")

        with csv_path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            required = {"sample_id", "image_path", "mask_path", "empty_mask"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"Required columns are missing from {csv_path.name}.")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"The split is empty: {csv_path}")
        if any(row["empty_mask"] not in {"0", "1"} for row in self.rows):
            raise ValueError(f"Invalid empty_mask labels in {csv_path.name}.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image_path"]) as file:
            image = np.array(file)
        with Image.open(self.root / row["mask_path"]) as file:
            mask = np.array(file)

        if image.ndim != 2 or image.size == 0 or mask.shape != image.shape:
            raise ValueError(f"Invalid image-mask dimensions for {row['sample_id']}.")
        if image.dtype != np.uint8:
            raise ValueError(
                f"Expected an 8-bit grayscale image for {row['sample_id']}; "
                f"received {image.dtype}. Review scaling before continuing."
            )
        values = set(np.unique(mask).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f"Non-binary mask for {row['sample_id']}.")
        binary_mask = (mask > 0).astype(np.uint8)
        if int(not binary_mask.any()) != int(row["empty_mask"]):
            raise ValueError(f"Mask differs from the split record: {row['sample_id']}.")

        height, width = self.size_hw
        # Pillow expects (width, height). Both use the same spatial resize.
        image = Image.fromarray(image).resize(
            (width, height), resample=Image.Resampling.BILINEAR
        )
        mask = Image.fromarray(binary_mask).resize(
            (width, height), resample=Image.Resampling.NEAREST
        )
        # Nearest-neighbor resizing keeps masks binary (no blended labels).
        image = np.array(image, dtype=np.float32) / np.float32(255.0)
        mask = np.array(mask, dtype=np.float32)
        if binary_mask.any() and not mask.any():
            raise ValueError(
                f"Resizing removed the entire annotation for {row['sample_id']}. "
                "Use a larger input size before training."
            )

        return {
            "image": torch.from_numpy(image[None, :, :]),
            "mask": torch.from_numpy(mask[None, :, :]),
            "sample_id": row["sample_id"],
        }


def make_loaders(root=ROOT, batch_size=BATCH_SIZE, size_hw=SIZE_HW, seed=SEED):
    """Create train/validation loaders; shuffle only the training samples."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    loaders = {}
    for split in ("train", "val"):
        dataset = UltrasoundDataset(
            f"data/processed/{split}.csv", root=root, size_hw=size_hw
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,  # Simple and compatible with Windows.
            drop_last=False,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders


def save_preview(dataset, output_path):
    """Show up to two nonempty and two empty training masks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(SEED)
    indices = []
    for empty in ("0", "1"):
        candidates = [i for i, row in enumerate(dataset.rows) if row["empty_mask"] == empty]
        indices.extend(rng.sample(candidates, min(2, len(candidates))))

    fig, axes = plt.subplots(
        len(indices), 3, figsize=(12, 3 * len(indices)), squeeze=False
    )
    height, width = dataset.size_hw
    fig.suptitle(
        f"Training inputs: {height} high x {width} wide\n"
        "Existing annotation masks (before any model training)",
        fontsize=15,
    )
    for row_number, index in enumerate(indices):
        sample = dataset[index]
        image = sample["image"][0].numpy()
        mask = sample["mask"][0].numpy()
        axes[row_number, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row_number, 0].set_title(f"{sample['sample_id']} - resized image")
        axes[row_number, 1].imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row_number, 1].set_title("Mask: region annotated" if mask.any() else "Mask: empty")
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 1.0
        overlay[..., 3] = mask * 0.45
        axes[row_number, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row_number, 2].imshow(overlay, interpolation="nearest")
        axes[row_number, 2].set_title("Image + existing mask in red")
        for axis in axes[row_number]:
            axis.axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="APLICALR project folder")
    args = parser.parse_args()
    root = args.root.resolve()
    loaders = make_loaders(root=root)

    print(f"PyTorch: {torch.__version__}")
    print(f"Input size: {SIZE_HW[0]} high x {SIZE_HW[1]} wide")
    for split, loader in loaders.items():
        batch = next(iter(loader))
        images, masks = batch["image"], batch["mask"]
        print(f"\n{split}: {len(loader.dataset)} samples; {len(loader)} batches")
        print(f"Image batch shape: {tuple(images.shape)}")
        print(f"Mask batch shape:  {tuple(masks.shape)}")
        print(f"Data type: {images.dtype}")
        print(f"Image values in this batch: {images.min().item():.4f} to {images.max().item():.4f}")
        print(f"Mask values in this batch: {torch.unique(masks).tolist()}")

    output_path = root / "results" / "preprocessing_preview.png"
    save_preview(loaders["train"].dataset, output_path)
    print(f"\nSaved: {output_path}")
    print("Checked one batch per split plus the preview samples; this is not a full dataset scan.")
    print("The test set is reserved for final model evaluation.")


if __name__ == "__main__":
    main()
