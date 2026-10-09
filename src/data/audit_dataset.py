from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data" / "raw" / "train"
RESULTS_DIR = ROOT / "results"


def read_tif(path, label, issues):
    if path is None:
        issues.append(f"Missing {label}")
        return None

    try:
        with Image.open(path) as file:
            if getattr(file, "n_frames", 1) != 1:
                issues.append(f"Multiple frames in {label}")
            return np.array(file)
    except Exception as error:
        issues.append(f"Unreadable {label}: {error}")
        return None


def main():
    files = sorted(p for p in TRAIN_DIR.glob("*.tif") if p.is_file())

    if not files:
        raise FileNotFoundError(f"No TIFF files found in {TRAIN_DIR}")

    images = {p.stem: p for p in files if not p.stem.endswith("_mask")}
    masks = {p.stem[:-5]: p for p in files if p.stem.endswith("_mask")}
    sample_ids = sorted(images.keys() | masks.keys())

    rows = []
    subjects = set()
    image_shapes = Counter()
    mask_shapes = Counter()
    issue_counts = Counter()
    passing_pairs = empty_masks = nonempty_masks = 0

    for index, sample_id in enumerate(sample_ids, start=1):
        issues = []

        # Extract the subject ID from names such as "1_23".
        parts = sample_id.split("_")
        subject_id = ""

        if len(parts) == 2 and all(part.isdigit() for part in parts):
            subject_id = parts[0]
            subjects.add(subject_id)
        else:
            issues.append("Unexpected filename")

        image_path = images.get(sample_id)
        mask_path = masks.get(sample_id)

        image = read_tif(image_path, "image", issues)
        mask = read_tif(mask_path, "mask", issues)

        row = {
            "sample_id": sample_id,
            "subject_id": subject_id,
            "image": image_path.name if image_path else "",
            "mask": mask_path.name if mask_path else "",
            "image_shape": "",
            "mask_shape": "",
            "image_dtype": "",
            "mask_values": "",
            "empty_mask": "",
            "foreground_percent": "",
            "issues": "",
        }

        # Check that the arrays contain grayscale pixel data.
        for label, array in (("image", image), ("mask", mask)):
            if array is not None:
                row[f"{label}_shape"] = str(array.shape)

                if array.ndim != 2 or array.size == 0:
                    issues.append(f"Expected nonempty grayscale {label}")

                if not np.isfinite(array).all():
                    issues.append(f"Non-finite pixels in {label}")

        if image is not None:
            row["image_dtype"] = str(image.dtype)
            image_shapes[str(image.shape)] += 1

        if mask is not None:
            mask_shapes[str(mask.shape)] += 1

            if mask.ndim == 2 and mask.size > 0:
                values = np.unique(mask).tolist()
                row["mask_values"] = str(values)

                # Accept binary masks encoded as 0/1 or 0/255.
                if not (set(values) <= {0, 1} or set(values) <= {0, 255}):
                    issues.append("Unexpected mask values")
                else:
                    row["empty_mask"] = int(not np.any(mask))
                    row["foreground_percent"] = round(
                        100 * np.mean(mask > 0), 4
                    )

        if image is not None and mask is not None:
            if image.shape != mask.shape:
                issues.append("Image and mask dimensions differ")

        if not issues:
            passing_pairs += 1

            if row["empty_mask"] == 1:
                empty_masks += 1
            else:
                nonempty_masks += 1

        issue_counts.update(issue.split(":", 1)[0] for issue in issues)
        row["issues"] = "; ".join(issues)
        rows.append(row)

        if index % 500 == 0 or index == len(sample_ids):
            print(
                f"Checked {index}/{len(sample_ids)} sample IDs",
                flush=True
            )

    summary = {
        "image_files": len(images),
        "mask_files": len(masks),
        "subject_ids_in_filenames": len(subjects),
        "matching_filename_pairs": len(images.keys() & masks.keys()),
        "missing_masks": len(images.keys() - masks.keys()),
        "masks_without_images": len(masks.keys() - images.keys()),
        "pairs_passing_file_checks": passing_pairs,
        "samples_with_issues": len(sample_ids) - passing_pairs,
        "empty_masks_in_passing_pairs": empty_masks,
        "nonempty_masks_in_passing_pairs": nonempty_masks,
        "image_shapes": dict(image_shapes),
        "mask_shapes": dict(mask_shapes),
        "multiple_image_sizes": len(image_shapes) > 1,
        "issues_by_type": dict(issue_counts),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with (RESULTS_DIR / "dataset_audit.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_text = json.dumps(summary, indent=2)
    summary_path = RESULTS_DIR / "dataset_summary.json"
    summary_path.write_text(summary_text, encoding="utf-8")

    print("\n" + summary_text)
    print(f"\nReports saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()