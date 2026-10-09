# APLICALR

**Ultrasound segmentation · ENSTA engineering project**

> **Current milestone:** Dataset preparation, automatic download, and PyTorch data loading.
>
> Downloading into an empty test project succeeded. Preprocessed inputs were checked visually and on one batch per train/validation split. Model training has not started.

| Selected samples | Subject IDs | Splitting groups |
| :---: | :---: | :---: |
| **5,558** | **47** | **46** |

**Contents:** [Overview](#overview) · [Dataset](#dataset) · [Audit](#audit-results) · [Duplicates](#duplicate-handling) · [Split](#dataset-split) · [Scripts](#scripts) · [Setup](#getting-started) · [Outputs](#generated-files) · [Roadmap](#roadmap)

---

## Overview

APLICALR is an engineering project at ENSTA aiming to develop an Android application for identifying and segmenting nerves, blood vessels, and muscles in ultrasound images of the axillary region.

The first prototype uses an existing labeled ultrasound dataset to establish the preparation and training workflow. No trained model or performance results are available at this milestone.

**Completed so far**

- [x] Inspect example images and masks.
- [x] Audit all image-mask pairs.
- [x] Identify exact duplicates and conflicting annotations.
- [x] Visually review selected duplicate groups.
- [x] Create the prototype selection manifest.
- [x] Generate the training, validation, and test split.
- [x] Download and extract the dataset automatically in a separate, initially empty test project.
- [x] Load image-mask pairs with PyTorch, resize them, normalize the images, and form batches.
- [x] Check one training batch, one validation batch, and an image/mask overlay preview.

**For teammates:** follow [Getting started](#getting-started) to reproduce the preparation and generate the preview. Each teammate downloads the data through their own Kaggle account. The scripts and this guide are shared through GitHub; generated data and results are created locally.

## Dataset

The prototype uses Kaggle's [Ultrasound Nerve Segmentation dataset](https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data). It provides ultrasound images and binary annotation masks for the brachial plexus task.

This initial task has one annotated foreground class and a background class. The later axillary application will require appropriate data and annotations for nerves, vessels, and muscles.

**One sample = one ultrasound image + its corresponding mask.**

| Example file | Role |
| --- | --- |
| `10_100.tif` | Ultrasound image: model input |
| `10_100_mask.tif` | Annotation mask: expected segmentation |

The first number is the recorded **subject ID**. A subject can contribute multiple images.

An **empty mask** is a valid annotation with no marked target region. It is different from a missing mask.

## Audit results

These counts describe the local dataset processed for this milestone.

| Technical audit | Result |
| --- | ---: |
| Image-mask pairs | 5,635 |
| Subject IDs in filenames | 47 |
| Image and mask dimensions, height x width | 420 x 580 |
| Missing images or masks | 0 |
| Samples failing the implemented file checks | 0 |
| Empty masks | 3,312 |
| Nonempty masks | 2,323 |

The audit checks readability, pairing, grayscale dimensions, finite pixel values, and binary mask values. Passing these checks does not establish that every annotation is anatomically correct.

## Duplicate handling

Samples are grouped by identical decoded ultrasound pixel data, including image shape and data type. Masks are compared after grouping. A duplicate group therefore contains two or more copies of the same image, possibly with different annotations.

| Duplicate analysis | Result |
| --- | --- |
| Exact duplicate groups | **39 groups**, containing 84 samples |
| Extra image copies | **45** |
| Groups with conflicting masks | **32 groups**, containing 69 samples |
| Groups with matching masks | **7 groups**, containing 15 samples |
| Groups spanning subject IDs | **6 groups**, all linking IDs 17 and 18 |

### Selection policy

1. Set aside all 69 samples in conflicting groups, pending annotation review.
2. Keep one sample per group with matching masks, excluding 8 redundant copies.
3. Retain ordinary empty-mask samples.
4. Assign subjects 17 and 18 to the same splitting group, while preserving their original subject IDs. This is a precaution based on shared image content, not a conclusion that they are the same person.

**Final selection: 5,635 - 69 - 8 = 5,558 samples.**

| Selected dataset | Count |
| --- | ---: |
| Samples retained: 5,635 - 69 - 8 | **5,558** |
| Empty masks retained | 3,292 |
| Nonempty masks retained | 2,266 |
| Subject IDs retained | 47 |
| Independent splitting groups | 46 |

Selection is recorded in CSV files. The original image and mask files remain available for later review.

## Dataset split

The splitting script uses a fixed seed of **42** and assigns whole splitting groups with approximate targets of:

| Set | Target share of groups | Purpose |
| --- | ---: | --- |
| Training | 70% | Learn model parameters |
| Validation | 15% | Monitor training and choose model settings |
| Test | 15% | Evaluate the final selected model |

**Grouping rules**

- All images from one subject stay in one set.
- Subjects 17 and 18 stay together.
- The exact percentages of samples can differ from the group targets.
- Actual counts and mask distributions are saved in `results/split_summary.json`.

**Checks performed before saving**

- Every selected sample is assigned exactly once.
- Subject IDs and splitting groups do not overlap between sets.
- No exact duplicate images remain.
- Each set contains empty and nonempty masks.

All three sets come from the selected, labeled Kaggle training data. Our held-out `test.csv` is separate from Kaggle's unlabeled competition test data. Near-duplicate frames are not covered by the exact-duplicate check.

## Scripts

The preparation scripts, download helper, and PyTorch data loader are located in `src/data/`.

| Script | Purpose |
| --- | --- |
| `download_dataset.py` | Download the Kaggle archive, arrange labeled TIFF pairs, and optionally run the preparation pipeline |
| `inspect_dataset.py` | Inspect an example image and its annotation |
| `audit_dataset.py` | Check all image-mask pairs and summarize technical issues |
| `check_duplicates.py` | Identify exact duplicate images, mask disagreements, and cross-subject duplicates |
| `visualize_duplicates.py` | Produce image, mask, and overlay comparisons for selected duplicate groups |
| `build_manifest.py` | Apply the prototype selection policy and record exclusions and splitting groups |
| `split_dataset.py` | Create and check the training, validation, and test lists |
| `ultrasound_dataset.py` | Load the train/validation CSVs, preprocess image-mask pairs, create batches, and save an overlay preview |

## Getting started

The commands below use **Windows PowerShell** and Python 3.12. Install Git and Python 3.12 first if they are not already available. After cloning, run the remaining commands from the `APLICALR` project root.

### 0. Get the project from GitHub

In a terminal, go to the parent folder where you want to keep the project, then run:

```powershell
git clone https://github.com/RodolphNeaimeh/APLICALR.git
cd APLICALR
```

Open this `APLICALR` folder in VS Code. If you already have a clone, open it and run `git pull origin main` to get the latest committed scripts. Keep any local edits safe before updating.

### 1. Prepare the environment

On a new checkout, create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install the preparation dependencies and the official Kaggle CLI:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pillow matplotlib "kaggle==2.2.4"
```

The Kaggle CLI version is pinned to the version checked for this setup guide. The explicit Python path means you do not need to activate the environment.

On Linux or macOS, create the environment with `python3 -m venv .venv`, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`, and write script paths with forward slashes, for example `src/data/download_dataset.py`. For PyTorch installation on another platform, use the [official installation guide](https://pytorch.org/get-started/locally/).

### 2. Sign in to Kaggle once

Each teammate needs their own Kaggle account and access to the competition data.

1. Open the [Ultrasound Nerve Segmentation competition](https://www.kaggle.com/competitions/ultrasound-nerve-segmentation).
2. Sign in and accept the required competition rules/data-access terms on Kaggle.
3. Authenticate the CLI using the **same account**:

```powershell
.\.venv\Scripts\python.exe -m kaggle auth login
```

Complete the authorization flow that opens in the browser. Account sign-in and accepting the terms are one-time setup steps for each teammate; the project script does not perform them on anyone's behalf.

### 3. Download and prepare automatically

Run one command from the project root:

```powershell
.\.venv\Scripts\python.exe .\src\data\download_dataset.py --prepare
```

The helper performs these steps:

| Step | Action |
| --- | --- |
| Download | Use the official Kaggle CLI to obtain the competition archive in `data/downloads/` |
| Extract | Find labeled TIFF files in ZIP folders or nested ZIP archives and place the pairs directly in `data/raw/train/` |
| Check completeness | Require 5,635 image files and 5,635 matching masks, the counts for our current dataset |
| Prepare | Run the audit, duplicate check, manifest builder, and splitting script in order |

The full download can include Kaggle's unlabeled competition test files; only the labeled pairs are extracted into our training-data folder. The archive remains in `data/downloads/`, so allow space for both the ZIP and the extracted training data.

If `data/raw/train/` already contains the expected pairs, the helper skips the download. It stops on an incomplete or unexpected existing folder instead of overwriting it. The optional `--prepare` step still runs when the data already exists.

The helper checks filenames and pair counts; `audit_dataset.py` then checks the actual image and mask data. Review the printed summaries. For the dataset used in this milestone, the selected sample count should be **5,558**.

To download and extract without running the preparation scripts, omit `--prepare`.

### 4. Review the results

Open `results/split_summary.json` for the split counts and checks. To inspect a sample and the selected duplicate groups visually:

```powershell
.\.venv\Scripts\python.exe .\src\data\inspect_dataset.py
.\.venv\Scripts\python.exe .\src\data\visualize_duplicates.py
```

The visualization script currently shows duplicate groups 1, 5, 8, and 9 from the analyzed dataset.

### 5. Load and preview the inputs with PyTorch

Install the CPU version of PyTorch for this first loading check. No GPU is required:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then run:

```powershell
.\.venv\Scripts\python.exe .\src\data\ultrasound_dataset.py
```

The loader reads `data/processed/train.csv` and `val.csv`. It resizes each image and its mask to **256 pixels high by 352 pixels wide**, converts image values to `[0, 1]`, and keeps mask values binary. Images use bilinear resizing; masks use nearest-neighbor resizing to preserve their labels. It returns `float32` tensors, shuffles the training set, and leaves the validation order fixed.

| Check | Expected result for a full batch |
| --- | --- |
| Image shape | `(4, 1, 256, 352)` |
| Mask shape | `(4, 1, 256, 352)` |
| Data type | `torch.float32` |
| Image values | Within `[0, 1]` |
| Mask values | Only `0` and/or `1`; an all-empty batch can contain only `0` |

The dimensions mean **batch size, channels, height, width**. The final batch can be smaller than four. The validated local validation split contains **822 samples in 206 batches**.

Open `results/preprocessing_preview.png`. Each row shows the resized ultrasound image, its existing annotation mask, and the same mask overlaid in red. Empty masks have no red overlay. This preview shows dataset annotations, not model predictions.

This script checks **one batch per train/validation split plus the preview samples**, not the entire dataset. It does not read the held-out test set. Reaching this step confirms the local setup is ready for the next development milestone; it does not train a model.

### Manual download alternative

After signing in and accepting the terms, download the ZIP through the competition's **Data** page. You can use either the complete competition ZIP or a ZIP containing the labeled training pairs:

```powershell
.\.venv\Scripts\python.exe .\src\data\download_dataset.py --archive "C:\path\to\download.zip" --prepare
```

Replace the example path with the ZIP's actual location. This route does not require CLI authentication. It supports ZIP files; for another archive format, extract it manually and put the image-mask TIFF pairs directly in `data/raw/train/`.

### Keep local data and credentials out of commits

Add these entries to the project's `.gitignore`, preserving any existing rules:

```gitignore
data/
results/
.venv/
__pycache__/
*.py[cod]
.env
.env.*
.kaggle/
kaggle.json
```

Each teammate authenticates separately. Do not share API tokens or commit credential files. Files that were already tracked by Git are not untracked merely by adding ignore rules.

### Troubleshooting

| Problem | What to check |
| --- | --- |
| Authentication error / HTTP 401 | Run `python -m kaggle auth login` using the project's Python environment |
| HTTP 403 / access denied | Check that the authenticated account has accepted the rules and can download from the competition's Data page |
| Existing data folder is incomplete | Review or move the incomplete folder aside, then retry; the helper preserves it |
| ZIP contents do not match the expected count | Check the source and that it includes the labeled training data; review changed dataset versions before changing the expected count |
| `No module named torch` | Install PyTorch with the same `.venv` Python used to run the loader, as shown in step 5 |
| Missing `train.csv` or `val.csv` | Complete the preparation command in step 3 and check its output for errors |

**Verification recorded on 9 October 2026**

- A live Kaggle login, archive download, and extraction succeeded in a separate `APLICALR-test` project with no initial dataset. The helper reported **5,635 images + 5,635 masks**.
- The audit, duplicate handling, manifest creation, and split generation completed on the original project, producing **5,558 selected samples**.
- The PyTorch loader completed its batch checks; the preprocessing preview was visually reviewed. The reported validation batch had the expected shape, `float32` values, image range `[0, 1]`, and mask values `[0, 1]`.
- The new combined `--prepare` command has not yet been verified end-to-end in a fresh checkout. Its download/extraction and preparation stages were validated separately as described above.

The helper's extraction and existing-folder behavior were also checked with synthetic ZIP archives. Its pair-count check verifies filenames and completeness; the audit checks the decoded images and masks.

Official references: [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication) and [competition download commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download).

## Generated files

| Location | Contents |
| --- | --- |
| `data/downloads/` | Downloaded competition archive |
| `data/raw/train/` | Original labeled TIFF images and corresponding masks |
| `results/dataset_audit.csv` and `results/dataset_summary.json` | Per-sample technical audit and overall counts |
| `results/duplicate_groups.csv` and `results/duplicates_summary.json` | Exact-duplicate details and totals |
| `results/duplicate_review/` | PNG comparisons for selected duplicate groups |
| `data/processed/manifest.csv` | Selected samples, source paths, subject IDs, and splitting groups |
| `data/processed/excluded_samples.csv` | Excluded samples and their reasons |
| `results/preparation_summary.json` | Selection totals and provenance of the input reports |
| `data/processed/train.csv`, `val.csv`, and `test.csv` | Lists defining the three sets |
| `results/split_summary.json` | Actual split sizes, mask distributions, and verification results |
| `results/preprocessing_preview.png` | Resized training images, existing masks, and red overlays |

The CSV lists refer to the original TIFF files; the split does not require separate copies of the images.

## Roadmap

- [x] Integrate `ultrasound_dataset.py` and check example batches and preprocessing previews.
- [ ] Implement a first U-Net and its training loop.
- [ ] Monitor validation performance with segmentation metrics such as Dice and IoU.
- [ ] Evaluate the selected model on the held-out test set.
- [ ] Adapt the approach to the axillary data and target structures.
- [ ] Work toward Android integration.
