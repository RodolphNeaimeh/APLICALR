from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data" / "raw" / "train"
RESULTS_DIR = ROOT / "results"


def pixel_hash(array):
    """Create a fingerprint from the pixels, dimensions, and data type."""
    digest = hashlib.sha256()
    digest.update(f"{array.shape}|{array.dtype.str}|".encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def main():
    image_files = sorted(
        path for path in TRAIN_DIR.glob("*.tif")
        if path.is_file() and not path.stem.endswith("_mask")
    )

    if not image_files:
        raise FileNotFoundError(
            f"No ultrasound images found in {TRAIN_DIR}"
        )

    groups = defaultdict(list)

    for index, image_path in enumerate(image_files, start=1):
        mask_path = image_path.with_name(
            f"{image_path.stem}_mask.tif"
        )

        with Image.open(image_path) as file:
            image = np.array(file)

        with Image.open(mask_path) as file:
            mask = np.array(file)

        if image.ndim != 2 or image.size == 0 or mask.shape != image.shape:
            raise ValueError(
                f"Unexpected dimensions for {image_path.name}"
            )

        values = set(np.unique(mask).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(
                f"Unexpected mask values in {mask_path.name}"
            )

        # Compare the annotated regions consistently for both encodings.
        binary_mask = (mask > 0).astype(np.uint8)

        # Group by ultrasound pixels, not by mask pixels.
        groups[pixel_hash(image)].append({
            "image": image_path.name,
            "mask": mask_path.name,
            "subject_id": image_path.stem.split("_")[0],
            "mask_hash": pixel_hash(binary_mask),
            "foreground_pixels": int(np.count_nonzero(binary_mask)),
        })

        if index % 500 == 0 or index == len(image_files):
            print(
                f"Checked {index}/{len(image_files)} images",
                flush=True
            )

    # Keep groups containing at least two identical ultrasound images.
    duplicates = [
        members for members in groups.values()
        if len(members) > 1
    ]

    rows = []
    conflicting_groups = cross_subject_groups = 0

    for group_id, members in enumerate(duplicates, start=1):
        distinct_masks = len({
            member["mask_hash"] for member in members
        })
        distinct_subjects = len({
            member["subject_id"] for member in members
        })

        conflicting = int(distinct_masks > 1)
        cross_subject = int(distinct_subjects > 1)

        conflicting_groups += conflicting
        cross_subject_groups += cross_subject

        for member in members:
            rows.append({
                "group_id": group_id,
                "group_size": len(members),
                "distinct_masks": distinct_masks,
                "conflicting_masks": conflicting,
                "cross_subject": cross_subject,
                **member,
            })

    summary = {
        "images_checked": len(image_files),
        "unique_image_contents": len(groups),
        "exact_duplicate_groups": len(duplicates),
        "images_in_duplicate_groups": sum(
            len(group) for group in duplicates
        ),
        "extra_image_copies": sum(
            len(group) - 1 for group in duplicates
        ),
        "groups_with_conflicting_masks": conflicting_groups,
        "groups_spanning_subjects": cross_subject_groups,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fields = [
        "group_id", "group_size", "distinct_masks",
        "conflicting_masks", "cross_subject",
        "image", "mask", "subject_id",
        "mask_hash", "foreground_pixels",
    ]

    with (RESULTS_DIR / "duplicate_groups.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_text = json.dumps(summary, indent=2)

    (RESULTS_DIR / "duplicates_summary.json").write_text(
        summary_text, encoding="utf-8"
    )

    print("\n" + summary_text)
    print(f"\nReports saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()