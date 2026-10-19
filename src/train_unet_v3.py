"""APLICALR U-Net V3: V2 plus per-image z-score and training augmentation.

Save as APLICALR/src/train_unet_v3.py, next to the data/ subfolder.
Quick check: python src/train_unet_v3.py --smoke-test
Training:    python src/train_unet_v3.py --epochs 30 --output results/unet_v3_run1
Resume:      python src/train_unet_v3.py --resume results/unet_v3_run1/last.pt --epochs 30

Requires: torch, numpy, Pillow, matplotlib, src/data/ultrasound_dataset.py and
src/data/transforms.py. Only train.csv and val.csv are read; no test evaluation.
The model starts from random weights. V1/V2 code and checkpoints are not modified.
V3 adds two switches on top of V2, so each change can be measured on its own:
  --normalization {zscore,unit}   per-image z-score (default) or V2's uint8 / 255
  --augment / --no-augment        random flip, rotation/zoom and gamma on TRAIN only
With --normalization unit --no-augment, V3 feeds exactly V2's inputs.
This is an experimental research prototype, not a clinical tool.
"""

from pathlib import Path
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
try:
    from src.data import transforms
    from src.data.transforms import EvalTransform, TrainTransform, TransformedDataset
    from src.data.ultrasound_dataset import UltrasoundDataset
except ModuleNotFoundError as error:
    if error.name in {"src", "src.data", "src.data.ultrasound_dataset", "src.data.transforms"}:
        raise SystemExit("Put train_unet_v3.py in APLICALR/src/ and keep ultrasound_dataset.py "
                         "and transforms.py in APLICALR/src/data/.") from error
    raise


def make_loaders(root, batch_size, size_hw, seed, normalization="zscore", augment=True):
    """Same loaders as ultrasound_dataset.make_loaders, plus V3 transforms.

    Augmentation is applied to the training split only; validation always
    gets the deterministic EvalTransform so its scores do not depend on chance.
    """
    normalize = normalization == "zscore"
    transforms_by_split = {
        "train": TrainTransform(normalize=normalize) if augment else EvalTransform(normalize),
        "val": EvalTransform(normalize),
    }
    loaders = {}
    for split, transform in transforms_by_split.items():
        base = UltrasoundDataset(f"data/processed/{split}.csv", root=root, size_hw=size_hw)
        loaders[split] = DataLoader(
            TransformedDataset(base, transform),
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,  # Simple and compatible with Windows.
            drop_last=False,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders


class DoubleConv(nn.Sequential):
    """Two 3x3 convolutions with padding to preserve spatial dimensions."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels * 2, out_channels)

    def forward(self, x, skip):
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class UNet(nn.Module):
    """Small four-level U-Net: [B, 1, H, W] -> raw scores of the same shape.

    H and W must be divisible by 16. The final sigmoid belongs in the loss
    or prediction code, not here: BCEWithLogitsLoss already includes it.
    """

    def __init__(self, base_channels=16):
        super().__init__()
        b = base_channels
        self.enc1 = DoubleConv(1, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(b * 8, b * 16)
        self.up4 = UpBlock(b * 16, b * 8)
        self.up3 = UpBlock(b * 8, b * 4)
        self.up2 = UpBlock(b * 4, b * 2)
        self.up1 = UpBlock(b * 2, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or any(n % 16 or n < 16 for n in x.shape[-2:]):
            raise ValueError("Expected [batch, 1, height, width], with height/width divisible by 16.")
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        x = self.bottleneck(self.pool(s4))
        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        return self.head(self.up1(x, s1))


def segmentation_loss(logits, masks, pos_weight=10.0):
    """V2: weighted BCE + original per-image soft Dice loss.

    Positive-pixel BCE terms get pos_weight times more weight; negative terms
    are unchanged. Keep V1's soft Dice definition for an isolated experiment.
    """
    weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, masks, pos_weight=weight
    )
    probabilities = logits.sigmoid().flatten(1)
    targets = masks.flatten(1)
    intersection = (probabilities * targets).sum(dim=1)
    # Smoothing of 1 makes empty-target Dice defined and rewards empty outputs.
    dice = (2 * intersection + 1) / (probabilities.sum(1) + targets.sum(1) + 1)
    return 0.5 * bce + 0.5 * (1 - dice).mean()


class Metrics:
    """Image-wise hard Dice/IoU at threshold 0.5; correct empty-empty = 1."""

    def __init__(self):
        self.n = self.positive_n = self.empty_n = 0
        self.dice_sum = self.iou_sum = self.positive_dice_sum = 0.0
        self.positive_iou_sum = self.empty_fp_sum = self.empty_correct = 0.0

    @torch.no_grad()
    def update(self, logits, masks):
        prediction = (logits.sigmoid() >= 0.5).flatten(1)
        target = (masks > 0.5).flatten(1)
        p, t = prediction.sum(1).double(), target.sum(1).double()
        intersection = (prediction & target).sum(1).double()
        total, union = p + t, p + t - intersection
        dice = torch.where(total > 0, 2 * intersection / total.clamp_min(1), 1.0)
        iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
        positive, empty = t > 0, t == 0
        self.n += len(t)
        self.positive_n += int(positive.sum().item())
        self.empty_n += int(empty.sum().item())
        self.dice_sum += dice.sum().item()
        self.iou_sum += iou.sum().item()
        self.positive_dice_sum += dice[positive].sum().item()
        self.positive_iou_sum += iou[positive].sum().item()
        self.empty_fp_sum += (p[empty] / prediction.shape[1]).sum().item()
        self.empty_correct += (p[empty] == 0).sum().item()

    def result(self):
        def average(total, count):
            return total / count if count else None
        return {
            "samples": self.n,
            "dice": average(self.dice_sum, self.n),
            "iou": average(self.iou_sum, self.n),
            "dice_nonempty": average(self.positive_dice_sum, self.positive_n),
            "iou_nonempty": average(self.positive_iou_sum, self.positive_n),
            "empty_fp_pixel_fraction": average(self.empty_fp_sum, self.empty_n),
            "empty_correct_fraction": average(self.empty_correct, self.empty_n),
        }


def run_epoch(model, loader, device, optimizer=None, limit=0, pos_weight=10.0):
    training = optimizer is not None
    model.train(training)
    metrics = Metrics()
    loss_sum, count = 0.0, 0
    steps = min(len(loader), limit) if limit else len(loader)
    phase = "train" if training else "val"
    started = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            if logits.shape != masks.shape:
                raise RuntimeError(f"Output/mask mismatch: {logits.shape} versus {masks.shape}")
            loss = segmentation_loss(logits, masks, pos_weight=pos_weight)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite {phase} loss in batch {step}.")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        n = images.shape[0]
        count += n
        loss_sum += loss.item() * n
        if not training:
            metrics.update(logits, masks)
        if step == 1 or step % 50 == 0 or step == steps:
            seconds = time.perf_counter() - started
            print(f"  {phase} {step}/{steps} batches | loss {loss_sum / count:.4f} | {seconds:.0f}s", flush=True)
        if step == steps:
            break
    result = {"loss": loss_sum / count, "samples": count}
    if not training:
        result.update(metrics.result())
    return result


def validate_splits(loaders, root):
    """Check CSV membership, subject/group separation, and referenced files.

    This does not recompute the earlier pixel-level duplicate audit. test.csv
    is deliberately never opened or used for model selection.
    """
    rows = {name: loader.dataset.rows for name, loader in loaders.items()}
    for name, entries in rows.items():
        required = {"sample_id", "subject_id", "split_group", "image_path", "mask_path", "empty_mask"}
        if not required <= set(entries[0]):
            raise ValueError(f"{name}.csv needs columns from split_dataset.py: {sorted(required)}")
        for column in ("sample_id", "subject_id", "split_group", "image_path", "mask_path"):
            if any(not r[column] for r in entries):
                raise ValueError(f"Missing {column} in {name}.csv")
        for column in ("sample_id", "image_path", "mask_path"):
            if len({r[column] for r in entries}) != len(entries):
                raise ValueError(f"Repeated {column} in {name}.csv")
        if not any(r["empty_mask"] == "0" for r in entries):
            raise ValueError(f"{name}.csv has no annotated images; review the split.")
        for row in entries:
            for column in ("image_path", "mask_path"):
                if not (root / row[column]).is_file():
                    raise FileNotFoundError(root / row[column])
    for column in ("sample_id", "subject_id", "split_group", "image_path", "mask_path"):
        overlap = {r[column] for r in rows["train"]} & {r[column] for r in rows["val"]}
        if overlap:
            raise ValueError(f"Train/validation overlap in {column}: {sorted(overlap)[:5]}")
    for name, entries in rows.items():
        empty_fraction = sum(r["empty_mask"] == "1" for r in entries) / len(entries)
        print(f"{name}: {len(entries)} samples, {len(loaders[name])} batches, "
              f"{empty_fraction:.1%} empty masks", flush=True)
        if name == "val":
            print(f"Always-empty predictor: mean validation Dice = {empty_fraction:.4f}; "
                  "Dice on nonempty masks = 0.0000", flush=True)
    return {name: hashlib.sha256((root / "data/processed" / f"{name}.csv").read_bytes()).hexdigest()
            for name in ("train", "val")}


def atomic_torch_save(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_history(history, output):
    temporary = output / "history.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, output / "history.csv")


def save_curves(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in (("train_loss", "Training"), ("val_loss", "Validation")):
        axes[0].plot(epochs, [row[key] for row in history], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE + soft Dice loss")
    for key, label in (("val_dice", "Dice: all images"),
                       ("val_dice_nonempty", "Dice: annotated images")):
        axes[1].plot(epochs, [row[key] for row in history], label=label)
    axes[1].set(xlabel="Epoch", ylabel="Validation Dice", ylim=(0, 1))
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=130)
    plt.close(fig)


@torch.no_grad()
def save_predictions(model, dataset, device, output, epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model.eval()
    indices = []
    for label in ("0", "1"):
        indices.extend([i for i, row in enumerate(dataset.rows) if row["empty_mask"] == label][:2])
    fig, axes = plt.subplots(len(indices), 4, figsize=(13, 2.8 * len(indices)), squeeze=False)
    for axes_row, index in zip(axes, indices):
        sample = dataset[index]
        image, target = sample["image"], sample["mask"]
        probability = model(image.unsqueeze(0).to(device)).sigmoid()[0, 0].cpu().numpy()
        prediction = probability >= 0.5
        panels = (image[0].numpy(), target[0].numpy(), probability, prediction)
        titles = (sample["sample_id"], "Existing annotation", "Predicted probability", "Prediction at 0.5")
        for column, (axis, panel, title) in enumerate(zip(axes_row, panels, titles)):
            # Column 0 may be z-scored (values outside [0, 1]): let matplotlib scale it.
            limits = {} if column == 0 else {"vmin": 0, "vmax": 1}
            axis.imshow(panel, cmap="viridis" if column == 2 else "gray", **limits)
            axis.set_title(title)
            axis.axis("off")
    fig.suptitle(f"Fixed validation examples - best checkpoint at epoch {epoch}")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "best_predictions.png", dpi=130)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="APLICALR project/data folder")
    parser.add_argument("--output", type=Path, help="New output folder, relative to the project root")
    parser.add_argument("--epochs", type=int, default=30, help="Total target epochs, including on resume (default 30)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--pos-weight", type=float, default=10.0, help="BCE positive pixel weight (default 10; 1 approximates V1)")
    parser.add_argument("--normalization", choices=("zscore", "unit"), default="zscore",
                        help="zscore: per-image (x - mean) / std (default); unit: V2's uint8 / 255")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                        help="Random hflip, rotation/zoom and gamma on the training split (default on)")
    parser.add_argument("--base-channels", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=352)
    parser.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without lower validation loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU computation threads")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path, help="Path to this script's last.pt checkpoint")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch, at most two batches per split, separate output")
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.root.expanduser().resolve()
    source_hashes = {
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "loader_sha256": hashlib.sha256(Path(sys.modules[UltrasoundDataset.__module__].__file__).read_bytes()).hexdigest(),
        "transforms_sha256": hashlib.sha256(Path(transforms.__file__).read_bytes()).hexdigest(),
    }
    checkpoint = None
    config_keys = ("batch_size", "lr", "pos_weight", "normalization", "augment",
                   "base_channels", "height", "width", "patience", "seed")
    if args.resume:
        resume = args.resume.expanduser()
        resume = (resume if resume.is_absolute() else root / resume).resolve()
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Checkpoint format not supported by this script.")
        if any(checkpoint["metadata"].get(key) != value for key, value in source_hashes.items()):
            raise ValueError("Trainer or preprocessing code changed since the checkpoint. Start a new run.")
        if args.smoke_test or checkpoint["config"]["smoke_test"]:
            raise ValueError("Smoke-test checkpoints cannot resume a full run. Start a new output folder.")
        if resume.name != "last.pt":
            raise ValueError("Resume from last.pt; best.pt is reserved for the selected model.")
        output = resume.parent
        if args.output and (root / args.output).resolve() != output:
            raise ValueError("Resume uses the existing checkpoint folder; omit --output.")
        config = checkpoint["config"]
        print("Resuming saved hyperparameters; --epochs is the new TOTAL target.", flush=True)
    else:
        config = {name: getattr(args, name) for name in config_keys}
        config["smoke_test"] = args.smoke_test
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        default = Path("results") / (("unet_v3_smoke_" if args.smoke_test else "unet_v3_") + stamp)
        output = (root / (args.output or default)).resolve()
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Output is not empty: {output}. Choose a new --output or resume last.pt.")
    if args.epochs < 1 or args.threads < 1 or config["batch_size"] < 1 or config["patience"] < 1:
        raise ValueError("Epochs, threads, batch size, and patience must be positive.")
    if not 0 < config["pos_weight"] < float("inf"):
        raise ValueError("Positive BCE weight must be finite and positive.")
    if not 0 < config["lr"] < float("inf"):
        raise ValueError("Learning rate must be finite and positive.")
    if any(config[name] < 16 or config[name] % 16 for name in ("height", "width")):
        raise ValueError("Height and width must be positive multiples of 16.")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu or install an appropriate GPU build.")
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    loaders = make_loaders(root=root, batch_size=config["batch_size"],
                           size_hw=(config["height"], config["width"]), seed=config["seed"],
                           normalization=config["normalization"], augment=config["augment"])
    fingerprints = validate_splits(loaders, root)
    if checkpoint and fingerprints != checkpoint["split_sha256"]:
        raise ValueError("Train/validation CSVs changed since the checkpoint. Start a new run.")
    model = UNet(config["base_channels"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    history, best_loss, best_epoch, bad_epochs, start_epoch = [], float("inf"), 0, 0, 1
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint["history"]
        best_loss, best_epoch = checkpoint["best_val_loss"], checkpoint["best_epoch"]
        bad_epochs, start_epoch = checkpoint["bad_epochs"], checkpoint["epoch"] + 1
        torch.set_rng_state(checkpoint["torch_rng_state"])
        for split, loader in loaders.items():
            loader.generator.set_state(checkpoint["loader_rng_states"][split])
        if device.type == "cuda" and len(checkpoint["cuda_rng_states"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        # Rebuild CSV from the last completed epoch if an interruption left it behind.
        write_history(history, output)
    total_epochs = 1 if config["smoke_test"] else args.epochs
    if start_epoch > total_epochs:
        print(f"Already completed {start_epoch - 1} epochs. Increase --epochs to continue.")
        return
    if bad_epochs >= config["patience"]:
        print("This run already reached early stopping. Review its results before starting a new experiment.")
        return
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": config, "root": str(root), "output": str(output), "device": str(device),
        "pytorch_version": str(torch.__version__), "split_sha256": fingerprints,
        **source_hashes,
        "loss": f"0.5 weighted BCEWithLogits (pos_weight={config['pos_weight']}) + 0.5 per-image soft Dice loss (smooth=1)",
        "selection": "minimum validation loss", "threshold": 0.5,
        "augmentation": (
            f"train only: hflip p={transforms.HFLIP_P}, rotation +/-{transforms.MAX_ANGLE_DEG} deg, "
            f"zoom {transforms.SCALE_RANGE}, gamma {transforms.GAMMA_RANGE}"
            if config["augment"] else "none"),
        "input_scaling": ("uint8 / 255, then per-image z-score" if config["normalization"] == "zscore"
                          else "uint8 / 255"),
        "test_set_used": False,
    }
    if not checkpoint:
        (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nDevice: {device} | PyTorch: {torch.__version__}", flush=True)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Input: {config['height']} x {config['width']} | Batch size: {config['batch_size']}", flush=True)
    print(f"BCE positive weight: {config['pos_weight']} | normalization: {config['normalization']} "
          f"| augmentation: {'on (train only)' if config['augment'] else 'off'}", flush=True)
    print(f"Output: {output}", flush=True)
    if device.type == "cpu":
        print("CPU training selected. Full epochs may be slow; watch the printed elapsed time.", flush=True)
    limit = 2 if config["smoke_test"] else 0
    if limit:
        print("SMOKE TEST: at most 2 batches per split. Scores are NOT performance estimates.", flush=True)
    try:
        for epoch in range(start_epoch, total_epochs + 1):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            print(f"\nEpoch {epoch}/{total_epochs} | learning rate {lr:.2g}", flush=True)
            train = run_epoch(model, loaders["train"], device, optimizer, limit, config["pos_weight"])
            val = run_epoch(model, loaders["val"], device, limit=limit, pos_weight=config["pos_weight"])
            scheduler.step(val["loss"])
            improved = val["loss"] < best_loss
            if improved:
                best_loss, best_epoch, bad_epochs = val["loss"], epoch, 0
            else:
                bad_epochs += 1
            row = {"epoch": epoch, "lr": lr, "train_loss": train["loss"], "train_samples": train["samples"]}
            row.update({"val_" + key: value for key, value in val.items()})
            row["seconds"] = time.perf_counter() - started
            history.append(row)
            payload = {
                "format_version": 1, "epoch": epoch, "config": config,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "history": history,
                "best_val_loss": best_loss, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                "split_sha256": fingerprints, "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "loader_rng_states": {name: loader.generator.get_state() for name, loader in loaders.items()},
                "metadata": metadata,
            }
            atomic_torch_save(payload, output / "last.pt")
            if improved:
                atomic_torch_save(payload, output / "best.pt")
            write_history(history, output)
            save_curves(history, output)
            if improved:
                save_predictions(model, loaders["val"].dataset, device, output, epoch)
            positive = "n/a" if val["dice_nonempty"] is None else f"{val['dice_nonempty']:.4f}"
            print(f"Epoch {epoch}: train loss={train['loss']:.4f}, val loss={val['loss']:.4f}, "
                  f"Dice={val['dice']:.4f}, Dice nonempty={positive}, IoU={val['iou']:.4f}", flush=True)
            print(f"Saved last.pt | best epoch: {best_epoch} | epoch time: {time.perf_counter() - started:.0f}s", flush=True)
            if bad_epochs >= config["patience"]:
                print(f"Early stopping: no lower validation loss for {bad_epochs} epochs.", flush=True)
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Resume last.pt to restart after the last fully saved epoch.", flush=True)
        if not (output / "last.pt").is_file():
            print("No complete epoch saved yet. Restart with a new output folder.", flush=True)
        return
    print(f"\nFinished. Best epoch: {best_epoch}; validation loss: {best_loss:.4f}", flush=True)
    print(f"Results: {output}\nThe test set was not used.", flush=True)


if __name__ == "__main__":
    main()
