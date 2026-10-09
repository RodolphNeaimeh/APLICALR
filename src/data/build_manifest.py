"""Prototype policy v1: set aside conflicting labels, deduplicate matching pairs.

Raw files are preserved. All subject IDs linked by exact duplicates receive
the same split_group, including links found in excluded samples.
This selects a prototype subset; it does not adjudicate annotation correctness.
"""

from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import json


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "raw" / "train"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "data" / "processed"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def sample_key(sample_id):
    return tuple(int(part) for part in sample_id.split("_"))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    audit_path = RESULTS / "dataset_audit.csv"
    duplicates_path = RESULTS / "duplicate_groups.csv"
    audit = read_csv(audit_path)
    duplicate_rows = read_csv(duplicates_path)

    if not audit or any(row["issues"].strip() for row in audit):
        raise ValueError("The dataset audit is empty or contains unresolved issues.")
    if any(row["empty_mask"] not in {"0", "1"} for row in audit):
        raise ValueError("Missing or invalid empty_mask values in the audit.")

    by_image = {row["image"]: row for row in audit}
    if len(by_image) != len(audit):
        raise ValueError("The audit lists an image more than once.")
    for row in audit:
        parts = row["sample_id"].split("_")
        if (len(parts) != 2 or not all(part.isdigit() for part in parts)
                or parts[0] != row["subject_id"]
                or row["image"] != row["sample_id"] + ".tif"
                or row["mask"] != row["sample_id"] + "_mask.tif"):
            raise ValueError(f"Unexpected audit entry: {row['sample_id']}")

    expected_files = {row[key] for row in audit for key in ("image", "mask")}
    actual_files = {path.name for path in TRAIN.glob("*.tif") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError("Training files changed. Run the audit and duplicate check again.")

    # Union-find connects subject IDs that share any exact duplicate image.
    parent = {row["subject_id"]: row["subject_id"] for row in audit}

    def find(subject):
        while parent[subject] != subject:
            parent[subject] = parent[parent[subject]]
            subject = parent[subject]
        return subject

    groups = defaultdict(list)
    group_for_image = {}
    for row in duplicate_rows:
        name = row["image"]
        if name not in by_image or name in group_for_image:
            raise ValueError(f"Unknown or repeated image in duplicate report: {name}")
        source = by_image[name]
        if (row["subject_id"] != source["subject_id"]
                or row["mask"] != source["mask"]
                or int(source["empty_mask"]) != int(int(row["foreground_pixels"]) == 0)):
            raise ValueError(f"The reports disagree for {name}. Rerun both checks.")
        group_for_image[name] = row["group_id"]
        groups[row["group_id"]].append(row)

    excluded = {}
    kept_copy = {}
    for group_id, members in groups.items():
        subjects = sorted({row["subject_id"] for row in members}, key=int)
        mask_count = len({row["mask_hash"] for row in members})
        if len(members) < 2 or any(
            int(row["group_size"]) != len(members)
            or int(row["distinct_masks"]) != mask_count
            or int(row["conflicting_masks"]) != int(mask_count > 1)
            or int(row["cross_subject"]) != int(len(subjects) > 1)
            for row in members
        ):
            raise ValueError(f"Inconsistent duplicate group: {group_id}")

        # Keep the subject link even when its duplicate samples are excluded.
        for subject in subjects[1:]:
            parent[find(subject)] = find(subjects[0])

        if mask_count > 1:
            for row in members:
                excluded[row["image"]] = "conflicting_masks"
        else:
            keeper = min(members, key=lambda row: sample_key(Path(row["image"]).stem))
            for row in members:
                kept_copy[row["image"]] = Path(keeper["image"]).stem
                if row["image"] != keeper["image"]:
                    excluded[row["image"]] = "duplicate_copy"

    components = defaultdict(list)
    for subject in sorted(parent, key=int):
        components[find(subject)].append(subject)
    split_group = {
        subject: "subjects_" + "_".join(subjects)
        for subjects in components.values() for subject in subjects
    }

    kept, removed = [], []
    for row in sorted(audit, key=lambda row: sample_key(row["sample_id"])):
        name = row["image"]
        record = {
            "sample_id": row["sample_id"],
            "subject_id": row["subject_id"],
            "split_group": split_group[row["subject_id"]],
            "image_path": f"data/raw/train/{name}",
            "mask_path": f"data/raw/train/{row['mask']}",
            "empty_mask": int(row["empty_mask"]),
            "duplicate_group": group_for_image.get(name, ""),
            "reason": excluded.get(name, "kept"),
            "kept_copy_sample_id": kept_copy.get(name, ""),
        }
        (removed if name in excluded else kept).append(record)

    if not kept:
        raise ValueError("No samples remain under this policy. Review the reports.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = list(kept[0])
    write_csv(OUTPUT / "manifest.csv", kept, fields)
    write_csv(OUTPUT / "excluded_samples.csv", removed, fields)

    reasons = Counter(row["reason"] for row in removed)
    summary = {
        "policy": "prototype_v1_exclude_conflicts_keep_one_matching_copy",
        "input_samples": len(audit),
        "kept_samples": len(kept),
        "excluded_conflicting_masks": reasons["conflicting_masks"],
        "excluded_duplicate_copies": reasons["duplicate_copy"],
        "kept_empty_masks": sum(row["empty_mask"] for row in kept),
        "kept_nonempty_masks": sum(not row["empty_mask"] for row in kept),
        "kept_subject_ids": len({row["subject_id"] for row in kept}),
        "kept_split_groups": len({row["split_group"] for row in kept}),
        "linked_subject_ids": [ids for ids in components.values() if len(ids) > 1],
        "input_report_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (audit_path, duplicates_path)
        },
    }
    text = json.dumps(summary, indent=2)
    (RESULTS / "preparation_summary.json").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSelection lists saved in: {OUTPUT}")


if __name__ == "__main__":
    main()