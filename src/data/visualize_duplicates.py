from pathlib import Path
from collections import defaultdict
import csv

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
REPORT_PATH = PROJECT_ROOT / "results" / "duplicate_groups.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "duplicate_review"

# Examples selected from your duplicate report.
GROUP_IDS = [1, 5, 8, 9]


def read_tif(path):
    with Image.open(path) as image:
        return np.array(image)


def main():
    groups = defaultdict(list)
    with REPORT_PATH.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            groups[int(row["group_id"])].append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for group_id in GROUP_IDS:
        if group_id not in groups:
            raise ValueError(f"Group {group_id} is absent from the CSV.")

        samples = []
        for row in groups[group_id]:
            image = read_tif(TRAIN_DIR / row["image"])
            mask = read_tif(TRAIN_DIR / row["mask"])

            if image.ndim != 2 or image.size == 0 or mask.shape != image.shape:
                raise ValueError(f"Invalid image or mask shape: {row['image']}")

            values = set(np.unique(mask).tolist())
            if not (values <= {0, 1} or values <= {0, 255}):
                raise ValueError(f"Mask is not binary: {row['mask']}")

            samples.append((row, image, mask > 0))

        # Confirm that every ultrasound in the group is identical.
        reference = samples[0][1]
        for row, image, _ in samples:
            if image.dtype != reference.dtype or not np.array_equal(image, reference):
                raise ValueError(
                    f"Group {group_id} contains different images. "
                    "Run check_duplicates.py again."
                )

        subjects = sorted({row["subject_id"] for row, _, _ in samples}, key=int)
        distinct_masks = len({mask.tobytes() for _, _, mask in samples})

        fig, axes = plt.subplots(
            len(samples), 3, figsize=(13, 4 * len(samples)), squeeze=False
        )
        fig.suptitle(
            f"Duplicate group {group_id}: identical ultrasound pixels\n"
            f"Subject IDs: {', '.join(subjects)}; distinct masks: {distinct_masks}",
            fontsize=14,
        )

        vmin = float(reference.min())
        vmax = max(float(reference.max()), vmin + 1)

        for index, (row, image, mask) in enumerate(samples):
            foreground = int(np.count_nonzero(mask))
            mask_description = (
                "Empty mask" if foreground == 0
                else f"{foreground:,} foreground pixels"
            )

            # First column: original ultrasound.
            axes[index, 0].imshow(
                image, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest"
            )
            axes[index, 0].set_title(
                f"{row['image']}\nSubject ID: {row['subject_id']}"
            )

            # Second column: existing annotation mask.
            axes[index, 1].imshow(
                mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest"
            )
            axes[index, 1].set_title(f"{row['mask']}\n{mask_description}")

            # Third column: annotation overlaid in transparent red.
            overlay = np.zeros((*mask.shape, 4), dtype=float)
            overlay[..., 0] = 1.0
            overlay[..., 3] = mask * 0.45

            axes[index, 2].imshow(
                image, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest"
            )
            axes[index, 2].imshow(overlay, interpolation="nearest")
            axes[index, 2].set_title("Image + existing annotation in red")

            for axis in axes[index]:
                axis.axis("off")

        fig.tight_layout(rect=(0, 0, 1, 0.92))
        output_path = OUTPUT_DIR / f"group_{group_id:02d}.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()