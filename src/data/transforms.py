r"""Preprocessing and data augmentation for APLICALR.

Run from the project directory to self-test every function:
    .venv/Scripts/python.exe src/data/transforms.py

Output once everything passes: results/augmentation_preview.png.

Tensor convention (same as ultrasound_dataset.py):
    image: float32, shape [1, H, W], values in [0, 1] before normalization
    mask:  float32, shape [1, H, W], values exactly 0 or 1
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# Mild, generic augmentation to start with; each strength is a hyperparameter.
HFLIP_P = 0.5
MAX_ANGLE_DEG = 10.0
SCALE_RANGE = (0.9, 1.1)
GAMMA_RANGE = (0.7, 1.5)
SEED = 42


# ---------------------------------------------------------------------------
# 1. Fixed preprocessing: train, val, test, and later the Android app
# ---------------------------------------------------------------------------

def zscore_normalize(image, eps=1e-6):
    """Return (image - mean) / std, using the statistics of this image only.

    eps avoids a division by zero on a constant (e.g. fully black) image.
    """
    mean = image.mean()
    std = image.std()
    return (image - mean) / (std + eps)


# ---------------------------------------------------------------------------
# 2. Random augmentation: training split only
# ---------------------------------------------------------------------------

def random_hflip(image, mask, p=HFLIP_P):
    """With probability p, mirror image AND mask left-right (never up-down:
    the probe is always at the top of an ultrasound image)."""
    # One draw decides for both tensors; dims=[-1] is the width axis of [1, H, W].
    if torch.rand(1).item() < p:
        return torch.flip(image, dims=[-1]), torch.flip(mask, dims=[-1])
    return image, mask


def random_affine(image, mask, max_angle_deg=MAX_ANGLE_DEG, scale_range=SCALE_RANGE):
    """Small random rotation + zoom about the centre, identical for image and mask."""
    _, height, width = image.shape
    # Parameters are drawn ONCE, then used for both image and mask.
    angle = math.radians(torch.empty(1).uniform_(-max_angle_deg, max_angle_deg).item())
    scale = torch.empty(1).uniform_(*scale_range).item()

    # A. theta maps each OUTPUT position to the INPUT position to read, in
    #    normalized coordinates [-1, 1]. The H/W and W/H factors compensate for
    #    the non-square image; dividing by scale zooms in by that factor.
    c, s = math.cos(angle), math.sin(angle)
    theta = torch.tensor(
        [[c / scale, -s / scale * height / width, 0.0],
         [s / scale * width / height, c / scale, 0.0]],
        dtype=image.dtype,
    )[None]  # [1, 2, 3]

    # B. One (x, y) input address per output pixel: grid shape [1, H, W, 2].
    grid = F.affine_grid(theta, size=image[None].shape, align_corners=False)

    # C. Read both tensors at the SAME addresses. Nearest keeps the mask 0/1.
    image = F.grid_sample(image[None], grid, mode="bilinear",
                          padding_mode="zeros", align_corners=False)[0]
    mask = F.grid_sample(mask[None], grid, mode="nearest",
                         padding_mode="zeros", align_corners=False)[0]
    return image, mask


def random_gamma(image, gamma_range=GAMMA_RANGE):
    """Return image ** gamma with a random gamma (image only, mask untouched).

    Needs an image in [0, 1], so apply it BEFORE zscore_normalize.
    Linear brightness/contrast (a * x + b) is deliberately absent: the
    per-image z-score would cancel it exactly. Gamma is non-linear, so it survives.
    """
    # For x in [0, 1] and gamma > 0, x ** gamma stays in [0, 1]: no clamp needed.
    gamma = torch.empty(1).uniform_(*gamma_range).item()
    return image ** gamma


# ---------------------------------------------------------------------------
# 3. Putting it together
# ---------------------------------------------------------------------------

class TrainTransform:
    """Random augmentation, then normalization. Training split only.

    normalize=False keeps the [0, 1] scaling, to measure augmentation alone.
    """

    def __init__(self, hflip_p=HFLIP_P, max_angle_deg=MAX_ANGLE_DEG,
                 scale_range=SCALE_RANGE, gamma_range=GAMMA_RANGE, normalize=True):
        self.hflip_p = hflip_p
        self.max_angle_deg = max_angle_deg
        self.scale_range = scale_range
        self.gamma_range = gamma_range
        self.normalize = normalize

    def __call__(self, image, mask):
        # Geometry on both tensors, then intensity on the image (still in
        # [0, 1]), then normalization last.
        image, mask = random_hflip(image, mask, self.hflip_p)
        image, mask = random_affine(image, mask, self.max_angle_deg, self.scale_range)
        image = random_gamma(image, self.gamma_range)
        return (zscore_normalize(image) if self.normalize else image), mask


class EvalTransform:
    """Deterministic: normalization only. Validation, test and the app.

    normalize=False returns the inputs unchanged (the original [0, 1] scaling).
    """

    def __init__(self, normalize=True):
        self.normalize = normalize

    def __call__(self, image, mask):
        # No randomness: a score must not depend on a random draw.
        return (zscore_normalize(image) if self.normalize else image), mask


class TransformedDataset(Dataset):
    """Wrap an UltrasoundDataset and apply a transform to every sample.

    ultrasound_dataset.py stays untouched; this class adds a layer on top.
    """

    def __init__(self, base_dataset, transform):
        self.base = base_dataset
        self.transform = transform

    @property
    def rows(self):
        """CSV rows of the base dataset (used by the training scripts)."""
        return self.base.rows

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        image, mask = self.transform(sample["image"], sample["mask"])
        return {"image": image, "mask": mask, "sample_id": sample["sample_id"]}


# ---------------------------------------------------------------------------
# Self-test: do not edit below. Rerun after each TODO you fill.
# ---------------------------------------------------------------------------

def _test_zscore():
    x = torch.rand(1, 64, 80)
    z = zscore_normalize(x)
    assert z.shape == x.shape, f"shape changed: {tuple(z.shape)}"
    assert abs(z.mean().item()) < 1e-4, f"mean = {z.mean().item():.4f}, expected 0"
    assert abs(z.std().item() - 1) < 1e-3, f"std = {z.std().item():.4f}, expected 1"
    assert torch.allclose(zscore_normalize(0.5 * x + 0.2), z, atol=1e-4), \
        "a*x + b should give the same result as x"
    assert torch.isfinite(zscore_normalize(torch.zeros(1, 8, 8))).all(), \
        "a constant image gives NaN or inf (eps?)"


def _test_hflip():
    image = torch.arange(12.0).reshape(1, 3, 4)
    mask = (image > 5).float()
    flipped_image, flipped_mask = random_hflip(image, mask, p=1.0)
    assert flipped_image.shape == image.shape, "shape changed"
    assert flipped_image[0, 0].tolist() == [3.0, 2.0, 1.0, 0.0], \
        f"first row should read 3 2 1 0, got {flipped_image[0, 0].tolist()}"
    assert torch.equal(flipped_mask, (flipped_image > 5).float()), \
        "mask was not flipped like the image"
    same_image, same_mask = random_hflip(image, mask, p=0.0)
    assert torch.equal(same_image, image) and torch.equal(same_mask, mask), \
        "p=0 should leave both tensors unchanged"


def _test_affine():
    image = torch.rand(1, 64, 96)
    mask = torch.zeros(1, 64, 96)
    mask[:, 24:40, 36:60] = 1
    out_image, out_mask = random_affine(image, mask, max_angle_deg=0.0, scale_range=(1.0, 1.0))
    assert out_image.shape == image.shape and out_mask.shape == mask.shape, \
        f"shapes changed: {tuple(out_image.shape)}, {tuple(out_mask.shape)}"
    assert torch.allclose(out_image, image, atol=1e-5), \
        "angle 0 and scale 1 should return the same image"
    assert torch.equal(out_mask, mask), "angle 0 and scale 1 should return the same mask"
    for _ in range(5):
        out_image, out_mask = random_affine(mask.clone(), mask)
        assert set(torch.unique(out_mask).tolist()) <= {0.0, 1.0}, \
            "mask is no longer binary: check its interpolation mode"
        agreement = ((out_image > 0.5).float() == out_mask).float().mean().item()
        assert agreement > 0.98, \
            "image and mask moved differently: are the same theta/grid used for both?"


def _test_gamma():
    x = torch.rand(1, 32, 32)
    y = random_gamma(x)
    assert y.shape == x.shape, "shape changed"
    assert y.min() >= 0 and y.max() <= 1, "values left [0, 1]"
    assert torch.allclose(random_gamma(x, (1.0, 1.0)), x), "gamma = 1 should change nothing"
    assert (random_gamma(x, (2.0, 2.0)) <= x + 1e-6).all(), "gamma > 1 should darken"


def _test_train_transform():
    image = torch.rand(1, 64, 96)
    mask = torch.zeros(1, 64, 96)
    mask[:, 24:40, 36:60] = 1
    out_image, out_mask = TrainTransform()(image, mask)
    assert out_image.shape == image.shape and out_mask.shape == mask.shape, "shape changed"
    assert set(torch.unique(out_mask).tolist()) <= {0.0, 1.0}, "mask is no longer binary"
    assert abs(out_image.mean().item()) < 1e-3, "output is not normalized (mean != 0)"


def _test_eval_transform():
    image = torch.rand(1, 64, 96)
    mask = (torch.rand(1, 64, 96) > 0.5).float()
    first = EvalTransform()(image, mask)
    second = EvalTransform()(image, mask)
    assert torch.equal(first[0], second[0]), "two calls should give the same image"
    assert torch.equal(first[1], mask), "the mask must not change"
    assert abs(first[0].mean().item()) < 1e-3, "output is not normalized (mean != 0)"


def _test_on_real_data():
    from torch.utils.data import DataLoader
    from ultrasound_dataset import ROOT, UltrasoundDataset

    base = UltrasoundDataset("data/processed/train.csv")
    dataset = TransformedDataset(base, TrainTransform())
    assert len(dataset) == len(base), "length differs from the base dataset"
    sample = dataset[0]
    assert set(sample) == {"image", "mask", "sample_id"}, f"keys: {sorted(sample)}"

    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=True)))
    print(f"       batch image {tuple(batch['image'].shape)}, "
          f"mask {tuple(batch['mask'].shape)}, dtype {batch['image'].dtype}")
    print(f"       image mean {batch['image'].mean().item():+.3f}, "
          f"std {batch['image'].std().item():.3f}")
    _save_preview(base, dataset, ROOT / "results" / "augmentation_preview.png")


def _save_preview(base, dataset, output_path, versions=4):
    """One nonempty sample: original, then several random augmentations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = next(i for i, row in enumerate(base.rows) if row["empty_mask"] == "0")
    samples = [EvalTransform()(base[index]["image"], base[index]["mask"])]
    samples += [(s["image"], s["mask"]) for s in (dataset[index] for _ in range(versions))]

    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.6))
    for number, (axis, (image, mask)) in enumerate(zip(axes, samples)):
        axis.imshow(image[0].numpy(), cmap="gray")
        axis.contour(mask[0].numpy(), levels=[0.5], colors="red", linewidths=1.2)
        axis.set_title("Original (z-score only)" if number == 0 else f"Augmented #{number}")
        axis.axis("off")
    fig.suptitle(f"{base.rows[index]['sample_id']}: random training augmentations "
                 "(red = mask contour)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"       saved {output_path}")


def main():
    torch.manual_seed(SEED)
    tests = [
        ("1. zscore_normalize", _test_zscore),
        ("2. random_hflip", _test_hflip),
        ("3. random_affine", _test_affine),
        ("4. random_gamma", _test_gamma),
        ("5. TrainTransform", _test_train_transform),
        ("6. EvalTransform", _test_eval_transform),
        ("7. TransformedDataset (real data)", _test_on_real_data),
    ]
    passed = 0
    for name, test in tests:
        try:
            test()
        except NotImplementedError:
            print(f"[TODO] {name}: not implemented yet")
            continue
        except AssertionError as error:
            print(f"[FAIL] {name}: {error}")
            continue
        print(f"[ OK ] {name}")
        passed += 1
    print(f"\n{passed}/{len(tests)} passed")


if __name__ == "__main__":
    main()
