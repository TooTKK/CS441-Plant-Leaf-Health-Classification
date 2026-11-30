"""Fine-tune an ImageNet ResNet18 on the train manifest and score the val manifest."""

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parents[1]
SIDE = 192
SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Leaves(Dataset):
    def __init__(self, split, transform):
        self.transform = transform
        with (ROOT / "metadata" / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            self.samples = [
                (r["relative_path"], int(r["label"]), r["species"]) for r in csv.DictReader(f)
            ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, _ = self.samples[index]
        with Image.open(ROOT / path) as image:
            pixels = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return pixels, label


def validate(model, loader, labels, device):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images)
            probabilities.append(logits.float().softmax(1)[:, 1].cpu())
    probabilities = torch.cat(probabilities).numpy()
    predicted = (probabilities > 0.5).astype(int)
    report = classification_report(
        labels, predicted, labels=[0, 1], target_names=["healthy", "diseased"],
        output_dict=True, zero_division=0,
    )
    return {
        "count": len(labels),
        "correct": int(np.sum(predicted == labels)),
        "accuracy": report["accuracy"],
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "class_metrics": {name: report[name] for name in ("healthy", "diseased")},
        "confusion_true_rows_predicted_columns_0_then_1": confusion_matrix(
            labels, predicted, labels=[0, 1]
        ).tolist(),
    }, predicted, probabilities


def main(args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    device_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    args.output.mkdir(parents=True, exist_ok=True)
    normalize = [T.ToTensor(), T.Normalize(MEAN, STD)]
    train = Leaves("train", T.Compose([
        T.RandomResizedCrop(SIDE, scale=(0.80, 1.0), ratio=(0.90, 1.10)),
        T.RandomHorizontalFlip(), *normalize,
    ]))
    val = Leaves("val", T.Compose([T.Resize((SIDE, SIDE)), *normalize]))
    loader_options = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_cuda,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        train, shuffle=True, generator=torch.Generator().manual_seed(SEED), **loader_options
    )
    val_loader = DataLoader(val, shuffle=False, **loader_options)
    train_counts = np.bincount([s[1] for s in train.samples], minlength=2)
    val_labels = np.array([s[1] for s in val.samples])

    torch.hub.set_dir(str(ROOT))  # torchvision stores its official weights in ROOT/checkpoints.
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device=device, memory_format=torch.channels_last)
    class_weights = torch.tensor(len(train) / (2 * train_counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    print(f"{device_name} | {len(train)} train | {len(val)} val | {args.epochs} epochs", flush=True)

    history = []
    best_f1 = -1.0
    checkpoint = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        for batch, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_cuda):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if batch in (1, len(train_loader) // 2):
                print(f"epoch {epoch} batch {batch}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        scheduler.step()
        result, _, _ = validate(model, val_loader, val_labels, device)
        history.append({
            "epoch": epoch, "lr": lr, "seconds": round(time.monotonic() - started, 1),
            "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
        })
        print(f"epoch {epoch} val {result['correct']}/{len(val)} | "
              f"accuracy {result['accuracy']:.4f} | macro-F1 {result['macro_f1']:.4f} | "
              f"{history[-1]['seconds']}s", flush=True)
        if result["macro_f1"] > best_f1:
            best_epoch, best_f1 = epoch, result["macro_f1"]
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)

    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    result, predicted, probabilities = validate(model, val_loader, val_labels, device)
    with (args.output / "val_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "species", "true_label", "predicted_label", "p_diseased"])
        for (path, label, species), guess, prob in zip(val.samples, predicted, probabilities):
            writer.writerow([path, species, label, int(guess), format(float(prob), ".10g")])
    metrics = {
        "architecture": "torchvision ResNet18, two logits, all layers fine-tuned",
        "initial_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "image_size": SIDE, "mean": MEAN, "std": STD,
        "train_augmentation": "RandomResizedCrop scale 0.80-1.00 ratio 0.90-1.10; horizontal flip p=0.5",
        "validation_transform": "EXIF transpose, RGB, bilinear full-frame resize, normalize",
        "train_counts_healthy_diseased": train_counts.tolist(),
        "class_weights": class_weights.tolist(), "seed": SEED, "batch_size": args.batch_size,
        "optimizer": "AdamW, lr=0.0003, weight_decay=0.01, cosine schedule to 0.00001",
        "device": device_name, "mixed_precision": use_cuda,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__},
        "selection": "Maximum validation macro-F1, earliest epoch on a tie",
        "decision_threshold_diseased": 0.5, "best_epoch": best_epoch, "history": history,
        "validation": result,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Restored epoch {best_epoch}: {result}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "resnet18")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive, and workers must be nonnegative")
    main(args)
