"""Download and arrange the labeled Kaggle ultrasound data for APLICALR.

Run with the project virtual environment's Python:
    python src/data/download_dataset.py --prepare

First sign in with `python -m kaggle auth login` and accept the competition
rules on Kaggle using the same account. No credentials belong in this file.

An existing downloaded ZIP can be used without the Kaggle CLI:
    python src/data/download_dataset.py --archive /path/to/download.zip --prepare

The download includes the competition archive. Only labeled TIFF pairs are
extracted to data/raw/train. Original pixel data is not modified.
"""

from pathlib import Path, PurePosixPath
import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
COMPETITION = "ultrasound-nerve-segmentation"
COMPETITION_URL = f"https://www.kaggle.com/competitions/{COMPETITION}"
EXPECTED_PAIRS = 5635
SAMPLE_FILE = re.compile(r"[0-9]+_[0-9]+(?:_mask)?\.tif")
PREPARATION_SCRIPTS = (
    "audit_dataset.py",
    "check_duplicates.py",
    "build_manifest.py",
    "split_dataset.py",
)


def check_pairs(folder, expected_pairs=EXPECTED_PAIRS):
    """Check filenames and pair counts; audit_dataset.py checks actual pixels."""
    files = [path for path in Path(folder).glob("*.tif") if path.is_file()]
    invalid = [path.name for path in files if not SAMPLE_FILE.fullmatch(path.name)]
    images = {p.stem for p in files if not p.stem.endswith("_mask")}
    masks = {p.stem[:-5] for p in files if p.stem.endswith("_mask")}
    if invalid or images != masks or len(images) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} image-mask pairs, but found "
            f"{len(images)} images and {len(masks)} masks; "
            f"missing masks: {len(images - masks)}, "
            f"masks without images: {len(masks - images)}, "
            f"unexpected TIFF names: {len(invalid)}. "
            "Check that this is the labeled training data from the correct competition."
        )
    return len(images)


def existing_data_ready(destination, expected_pairs=EXPECTED_PAIRS):
    if not destination.exists():
        return False
    if not destination.is_dir():
        raise ValueError(f"The destination is not a directory: {destination}")
    if not any(destination.iterdir()):
        return False
    try:
        check_pairs(destination, expected_pairs)
    except ValueError as error:
        raise ValueError(
            f"The existing folder is incomplete or unexpected: {destination}\n"
            f"{error}\nNo existing files were changed. Review or move this folder "
            "aside before retrying."
        ) from error
    print(f"Found {expected_pairs} existing pairs in {destination}; download skipped.", flush=True)
    return True


def download_archive(root):
    if importlib.util.find_spec("kaggle") is None:
        raise ValueError(
            'Install Kaggle in this Python environment first: python -m pip install "kaggle==2.2.4"'
        )
    downloads = root / "data" / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    print("Downloading the competition archive using your Kaggle account...", flush=True)
    command = [
        sys.executable, "-m", "kaggle", "competitions", "download",
        COMPETITION, "-p", str(downloads),
    ]
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise ValueError(
            "Kaggle download failed. Run python -m kaggle auth login, and check "
            f"that the same account has access and has accepted the rules at {COMPETITION_URL}. "
            "You can also download through Kaggle's website and use --archive."
        )
    archive = downloads / f"{COMPETITION}.zip"
    if not archive.is_file():
        raise FileNotFoundError(
            f"Kaggle did not produce the expected ZIP: {archive}. "
            "Check the CLI output and use --archive with the downloaded ZIP's actual path."
        )
    return archive


def copy_labeled_members(archive, destination, seen, max_files, depth=0):
    """Handle flat ZIPs, train/ folders, and nested training ZIPs.

    Files are streamed into a staging directory under checked basenames.
    The unlabeled competition test files are not included in the training set.
    """
    if depth > 3:
        raise ValueError("Too many nested ZIP levels; inspect the downloaded archive.")
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            path = PurePosixPath(member.filename.replace("\\", "/"))
            name = path.name
            if "__MACOSX" in path.parts:
                continue
            if SAMPLE_FILE.fullmatch(name):
                if ".." in path.parts or path.is_absolute():
                    raise ValueError(f"Unexpected archive path: {member.filename}")
                if name in seen:
                    raise ValueError(f"Repeated filename in archive: {name}")
                if len(seen) >= max_files:
                    raise ValueError("The archive contains more labeled TIFFs than expected.")
                with bundle.open(member) as source, (destination / name).open("xb") as target:
                    shutil.copyfileobj(source, target)
                seen.add(name)
                if len(seen) % 1000 == 0:
                    print(f"Extracted {len(seen)} labeled TIFF files...", flush=True)
            elif name.lower().endswith(".zip") and not name.lower().startswith("test"):
                # A full competition ZIP may contain a second train.zip.
                with tempfile.TemporaryFile(dir=destination.parent) as nested:
                    with bundle.open(member) as source:
                        shutil.copyfileobj(source, nested)
                    nested.seek(0)
                    copy_labeled_members(nested, destination, seen, max_files, depth + 1)


def extract_training_archive(archive, destination, expected_pairs=EXPECTED_PAIRS):
    destination = Path(destination)
    if existing_data_ready(destination, expected_pairs):
        return
    archive = Path(archive).expanduser().resolve()
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise ValueError(f"Not a readable ZIP archive: {archive}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Commit the new folder only after the whole extraction succeeds.
    with tempfile.TemporaryDirectory(prefix="dataset-staging-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "train"
        staging.mkdir()
        copy_labeled_members(archive, staging, set(), max_files=2 * expected_pairs)
        count = check_pairs(staging, expected_pairs)
        if destination.exists():
            destination.rmdir()  # Succeeds only if the destination is still empty.
        staging.rename(destination)
    print(f"Ready: {count} images + {count} masks in {destination}", flush=True)


def run_preparation(root):
    for filename in PREPARATION_SCRIPTS:
        script = root / "src" / "data" / filename
        print(f"\nRunning {filename}...", flush=True)
        subprocess.run([sys.executable, str(script)], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="APLICALR project folder")
    parser.add_argument("--archive", type=Path, help="Use an existing ZIP instead of downloading")
    parser.add_argument("--prepare", action="store_true", help="Also run audit, duplicate check, manifest, and split")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    destination = root / "data" / "raw" / "train"

    if args.prepare:
        for filename in PREPARATION_SCRIPTS:
            if not (root / "src" / "data" / filename).is_file():
                raise FileNotFoundError(f"Missing preparation script: src/data/{filename}")

    if not existing_data_ready(destination):
        archive = args.archive if args.archive is not None else download_archive(root)
        extract_training_archive(archive, destination)

    if args.prepare:
        run_preparation(root)
        print("\nPreparation completed. See results/split_summary.json for the final split.")
    else:
        print("Run audit_dataset.py next to check the actual images and masks.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        raise SystemExit(f"\nDataset setup stopped: {error}")
