# APLICALR

APLICALR is an engineering project at ENSTA aiming to develop an Android application for identifying and segmenting nerves, blood vessels, and muscles in ultrasound images of the axillary region.

The current milestone is **dataset preparation for a first segmentation prototype**. Data inspection, technical auditing, exact-duplicate analysis, sample selection, and the training/validation/test split have been completed locally. U-Net training is the next development stage; no trained model or performance results are available at this milestone.

## First prototype: dataset and scope

The prototype uses Kaggle's [Ultrasound Nerve Segmentation dataset](https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data). It provides ultrasound images and binary annotation masks for the brachial plexus task.

This initial task has one annotated foreground class and a background class. The later axillary application will require appropriate data and annotations for nerves, vessels, and muscles.

One **sample** consists of an image and its corresponding mask, for example:

- `10_100.tif`: the ultrasound image.
- `10_100_mask.tif`: the annotation mask.

The first number in the filename is the recorded subject ID. A subject can contribute multiple images. An empty mask is a valid annotation with no marked target region; it is different from a missing mask.

## Preparation results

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

### Exact duplicates and selection

Samples are grouped by identical decoded ultrasound pixel data, including image shape and data type. Masks are compared after grouping. A duplicate group therefore contains two or more copies of the same image, possibly with different annotations.

The duplicate check found:

- **39 duplicate groups**, containing **84 samples** and **45 extra image copies**.
- **32 groups with conflicting masks**, containing **69 samples**.
- **7 groups with matching masks**, containing **15 samples**.
- **6 groups spanning subject IDs**; all link IDs **17 and 18**.

For this first prototype, the selection policy is to:

1. Set aside all 69 samples in conflicting groups, pending annotation review.
2. Keep one sample per group with matching masks, excluding 8 redundant copies.
3. Retain ordinary empty-mask samples.
4. Assign subjects 17 and 18 to the same splitting group, while preserving their original subject IDs. This is a precaution based on shared image content, not a conclusion that they are the same person.

| Selected dataset | Count |
| --- | ---: |
| Samples retained: 5,635 - 69 - 8 | **5,558** |
| Empty masks retained | 3,292 |
| Nonempty masks retained | 2,266 |
| Subject IDs retained | 47 |
| Independent splitting groups | 46 |

Selection is recorded in CSV files. The original image and mask files remain available for later review.

### Training, validation, and test split

The splitting script uses a fixed seed of **42** and assigns whole splitting groups with approximate targets of:

| Set | Target share of groups | Purpose |
| --- | ---: | --- |
| Training | 70% | Learn model parameters |
| Validation | 15% | Monitor training and choose model settings |
| Test | 15% | Evaluate the final selected model |

All images from one subject stay in one set. Subjects 17 and 18 stay together. The exact percentages of samples can differ from these targets because groups contain different numbers of images. Actual counts and mask distributions are recorded in `results/split_summary.json`.

Before saving the split, the script checks that every selected sample is assigned once, subject IDs and splitting groups do not overlap between sets, no exact duplicate images remain, and each set contains empty and nonempty masks.

All three sets come from the selected, labeled Kaggle training data. Our held-out `test.csv` is separate from Kaggle's unlabeled competition test data. Near-duplicate frames are not covered by the exact-duplicate check.

## Preparation scripts

All six scripts are located in `src/data/`.

| Script | Purpose |
| --- | --- |
| `inspect_dataset.py` | Inspect an example image and its annotation |
| `audit_dataset.py` | Check all image-mask pairs and summarize technical issues |
| `check_duplicates.py` | Identify exact duplicate images, mask disagreements, and cross-subject duplicates |
| `visualize_duplicates.py` | Produce image, mask, and overlay comparisons for selected duplicate groups |
| `build_manifest.py` | Apply the prototype selection policy and record exclusions and splitting groups |
| `split_dataset.py` | Create and check the training, validation, and test lists |

## Run the preparation pipeline

The commands below use **Windows PowerShell** from the project root. The current local environment uses Python 3.12.

On a new checkout, create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install the preparation dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pillow matplotlib
```

Obtain the dataset through Kaggle and place the labeled training TIFF files directly in `data/raw/train/`. Each teammate should obtain their own dataset access through the source page. Keep downloaded data, generated outputs, and the virtual environment out of commits.

Run the scripts in this order, reviewing each result before continuing:

```powershell
.\.venv\Scripts\python.exe .\src\data\inspect_dataset.py
.\.venv\Scripts\python.exe .\src\data\audit_dataset.py
.\.venv\Scripts\python.exe .\src\data\check_duplicates.py
.\.venv\Scripts\python.exe .\src\data\visualize_duplicates.py
.\.venv\Scripts\python.exe .\src\data\build_manifest.py
.\.venv\Scripts\python.exe .\src\data\split_dataset.py
```

The visualization script currently shows duplicate groups 1, 5, 8, and 9 from the analyzed dataset.

### Local outputs

| Location | Contents |
| --- | --- |
| `results/dataset_audit.csv` and `results/dataset_summary.json` | Per-sample technical audit and overall counts |
| `results/duplicate_groups.csv` and `results/duplicates_summary.json` | Exact-duplicate details and totals |
| `results/duplicate_review/` | PNG comparisons for selected duplicate groups |
| `data/processed/manifest.csv` | Selected samples, source paths, subject IDs, and splitting groups |
| `data/processed/excluded_samples.csv` | Excluded samples and their reasons |
| `results/preparation_summary.json` | Selection totals and provenance of the input reports |
| `data/processed/train.csv`, `val.csv`, and `test.csv` | Lists defining the three sets |
| `results/split_summary.json` | Actual split sizes, mask distributions, and verification results |

The CSV lists refer to the original TIFF files; the split does not require separate copies of the images.

## Next steps

1. Integrate and verify `ultrasound_dataset.py` for image loading, preprocessing, and batching.
2. Implement a first U-Net and its training loop.
3. Monitor validation performance with segmentation metrics such as Dice and IoU.
4. Evaluate the selected model on the held-out test set.
5. Adapt the approach to the axillary data and target structures, then work toward Android integration.
