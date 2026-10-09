"""Create a reproducible split of the filtered, labeled prototype dataset.

Whole split_group values are assigned together. Approximately 70/15/15 of
the groups go to train/validation/test; sample percentages can differ.
The original TIFF files and the selection manifest are preserved.
"""

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import random

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SEED = 42
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames


def read_tif(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Expected one TIFF frame: {path.name}")
        return np.array(image)


def pixel_hash(array):
    digest = hashlib.sha256()
    digest.update(f"{array.shape}|{array.dtype.str}|".encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    manifest_path = PROCESSED / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run src/data/build_manifest.py first to create manifest.csv.")
    rows, fields = read_csv(manifest_path)
    required = {"sample_id", "subject_id", "split_group", "image_path", "mask_path", "empty_mask"}
    require(bool(rows), "The manifest is empty.")
    require(required <= set(fields or []), "The manifest is missing required columns.")
    require(len(fields) == len(set(fields)), "Repeated manifest column names.")
    require("split" not in fields, "Use the original selection manifest as input.")

    subject_groups = defaultdict(set)
    seen_ids = set()
    for row in rows:
        sample_id = row["sample_id"]
        parts = sample_id.split("_")
        require(len(parts) == 2 and all(part.isdigit() for part in parts),
                f"Unexpected sample ID: {sample_id}")
        require(sample_id not in seen_ids, f"Repeated sample: {sample_id}")
        seen_ids.add(sample_id)
        require(row["subject_id"] == parts[0], f"Subject ID disagrees with {sample_id}")
        require(bool(row["split_group"]), f"Missing split_group for {sample_id}")
        require(row["empty_mask"] in {"0", "1"}, f"Invalid empty_mask for {sample_id}")
        require(row["image_path"] == f"data/raw/train/{sample_id}.tif"
                and row["mask_path"] == f"data/raw/train/{sample_id}_mask.tif",
                f"Unexpected image or mask path for {sample_id}")
        subject_groups[row["subject_id"]].add(row["split_group"])
    require(all(len(groups) == 1 for groups in subject_groups.values()),
            "A subject belongs to multiple split groups. Rebuild the manifest.")

    # Confirm that recorded cross-subject duplicate links are still respected.
    duplicate_rows, _ = read_csv(RESULTS / "duplicate_groups.csv")
    linked_subjects = defaultdict(set)
    for row in duplicate_rows:
        linked_subjects[row["group_id"]].add(row["subject_id"])
    for subjects in linked_subjects.values():
        linked_groups = {group for subject in subjects for group in subject_groups.get(subject, set())}
        require(len(linked_groups) <= 1,
                "Linked subjects have different split_group values. Rebuild the manifest.")

    group_ids = sorted({row["split_group"] for row in rows})
    require(len(group_ids) >= 3, "At least three independent split groups are required.")
    require(0 < VALIDATION_FRACTION < 1 and 0 < TEST_FRACTION < 1
            and VALIDATION_FRACTION + TEST_FRACTION < 1, "Invalid split fractions.")
    random.Random(SEED).shuffle(group_ids)
    n_validation = max(1, round(len(group_ids) * VALIDATION_FRACTION))
    n_test = max(1, round(len(group_ids) * TEST_FRACTION))
    n_train = len(group_ids) - n_validation - n_test
    require(n_train >= 1, "The chosen fractions leave no training group.")

    group_sets = {
        "train": set(group_ids[:n_train]),
        "val": set(group_ids[n_train:n_train + n_validation]),
        "test": set(group_ids[n_train + n_validation:]),
    }
    assignment = {group: split for split, groups in group_sets.items() for group in groups}
    rows.sort(key=lambda row: tuple(int(part) for part in row["sample_id"].split("_")))
    partitions = {split: [] for split in group_sets}
    for row in rows:
        split = assignment[row["split_group"]]
        partitions[split].append({**row, "split": split})

    # Verify the actual pixels before writing any split files.
    seen_images = {}
    dataset_digest = hashlib.sha256()
    for index, row in enumerate(rows, start=1):
        image = read_tif(ROOT / row["image_path"])
        mask = read_tif(ROOT / row["mask_path"])
        require(image.ndim == 2 and image.size > 0 and mask.shape == image.shape,
                f"Invalid image or mask dimensions: {row['sample_id']}")
        require(np.isfinite(image).all() and np.isfinite(mask).all(),
                f"Non-finite pixels: {row['sample_id']}")
        values = set(np.unique(mask).tolist())
        require(values <= {0, 1} or values <= {0, 255},
                f"Unexpected mask values: {row['sample_id']}")
        binary_mask = (mask > 0).astype(np.uint8)
        require(int(not np.any(binary_mask)) == int(row["empty_mask"]),
                f"Mask changed for {row['sample_id']}. Rerun data preparation.")
        fingerprint = pixel_hash(image)
        require(fingerprint not in seen_images,
                f"Exact duplicate remains: {seen_images.get(fingerprint)} and {row['sample_id']}. "
                "Rerun the audit, duplicate check and manifest builder.")
        seen_images[fingerprint] = row["sample_id"]
        dataset_digest.update(
            f"{row['sample_id']}|{fingerprint}|{pixel_hash(binary_mask)}\n".encode("ascii")
        )
        if index % 500 == 0 or index == len(rows):
            print(f"Checked pixels for {index}/{len(rows)} samples", flush=True)

    split_names = list(partitions)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            for key in ("sample_id", "subject_id", "split_group"):
                overlap = {r[key] for r in partitions[left]} & {r[key] for r in partitions[right]}
                require(not overlap, f"Overlap in {key} between {left} and {right}.")
    require(sum(len(part) for part in partitions.values()) == len(rows), "Some samples were not assigned.")

    statistics = {}
    for split, samples in partitions.items():
        empty = sum(int(row["empty_mask"]) for row in samples)
        require(0 < empty < len(samples),
                f"The {split} set lacks empty or nonempty masks. Review the group assignment.")
        statistics[split] = {
            "samples": len(samples),
            "percent_of_samples": round(100 * len(samples) / len(rows), 2),
            "empty_masks": empty,
            "nonempty_masks": len(samples) - empty,
            "nonempty_percent": round(100 * (len(samples) - empty) / len(samples), 2),
            "subject_ids": len({row["subject_id"] for row in samples}),
            "split_groups": len(group_sets[split]),
        }

    summary = {
        "seed": SEED,
        "input_samples": len(rows),
        "input_split_groups": len(group_ids),
        "target_group_fractions": {
            "train": round(1 - VALIDATION_FRACTION - TEST_FRACTION, 8),
            "val": VALIDATION_FRACTION,
            "test": TEST_FRACTION,
        },
        "splits": statistics,
        "checks": {
            "every_sample_assigned_once": True,
            "overlapping_subject_ids": 0,
            "overlapping_split_groups": 0,
            "exact_duplicate_images_remaining": 0,
        },
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selected_image_and_mask_pixels_sha256": dataset_digest.hexdigest(),
    }
    for split, samples in partitions.items():
        with (PROCESSED / f"{split}.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields + ["split"])
            writer.writeheader()
            writer.writerows(samples)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(summary, indent=2)
    (RESULTS / "split_summary.json").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text)
    print(f"\nSplit CSV files saved in: {PROCESSED}")


if __name__ == "__main__":
    main()