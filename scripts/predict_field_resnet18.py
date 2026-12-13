"""Predict visible leaf health in whole photographs with the supplied ResNet18."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet18


@torch.inference_mode()
def predict(model_dir, paths):
    config = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    weights = model_dir / config["weights"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != config["weights_sha256"]:
        raise ValueError("Model weights differ from the recorded checkpoint")
    model = resnet18(weights=None, num_classes=2)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(memory_format=torch.channels_last).eval()
    side = config["image_size"]
    prepare = transforms.Compose([transforms.Resize((side, side)), transforms.ToTensor(),
                                  transforms.Normalize(config["mean"], config["std"])])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["image", "p_diseased", "predicted_label"])
    for path in paths:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        inputs = prepare(image).unsqueeze(0).contiguous(memory_format=torch.channels_last)
        logits = model(inputs)[0]
        margin = (logits[1] - logits[0]).double()
        label = int(margin.item() > config["margin_threshold"])
        writer.writerow([str(path), f"{margin.sigmoid().item():.8f}", config["labels"][label]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("."), help="Directory containing model.json and the weights")
    args = parser.parse_args()
    torch.set_num_threads(4)
    predict(args.model_dir, args.images)
