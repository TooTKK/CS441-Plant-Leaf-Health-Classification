"""Score either independent test manifest with a validation-selected ResNet18."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models import resnet18

from train_resnet18 import Leaves, ROOT, validate


def evaluate(run, device, split="test_candidates"):
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    size = training["image_size"]
    dataset = Leaves(split, T.Compose([
        T.Resize((size, size)), T.ToTensor(), T.Normalize(training["mean"], training["std"]),
    ]))
    use_cuda = device.type == "cuda"
    loader = DataLoader(dataset, batch_size=training["batch_size"], shuffle=False,
                        num_workers=2 if use_cuda else 0, pin_memory=use_cuda)
    checkpoint = run / "best.pt"
    model = resnet18(weights=None, num_classes=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device=device, memory_format=torch.channels_last)
    labels = np.array([label for _, label, _ in dataset.samples])
    species = np.array([crop for _, _, crop in dataset.samples])
    scores, predicted, probabilities = validate(model, loader, labels, device)

    by_species = {}
    for crop in sorted(set(species)):
        mask = species == crop
        correct = int(np.sum(labels[mask] == predicted[mask]))
        count = int(mask.sum())
        by_species[crop] = {"correct": correct, "count": count, "accuracy": correct / count}
    prefix = "test" if split == "test_candidates" else split
    with (run / f"{prefix}_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "species", "true_label", "predicted_label", "p_diseased"])
        for (path, label, crop), guess, prob in zip(dataset.samples, predicted, probabilities):
            writer.writerow([path, crop, label, int(guess), format(float(prob), ".10g")])
    report = {
        "split": split,
        "label_status": "pending team review" if split == "test_candidates" else "frozen v1",
        "manifest_sha256": hashlib.sha256((ROOT / "metadata" / f"{split}.csv").read_bytes()).hexdigest(),
        "selected_epoch": training["best_epoch"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "decision_threshold_diseased": 0.5,
        "device": str(device), "metrics": scores, "by_species": by_species,
    }
    (run / f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "resnet18")
    parser.add_argument("--split", choices=["test_candidates", "final_evaluation"], default="test_candidates")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run, torch.device(args.device), args.split)
