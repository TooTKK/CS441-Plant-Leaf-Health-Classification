"""Score the seven fixed comparison models on external validation images only."""
import argparse
import csv
import json

import joblib
import numpy as np
import torch

from independent_data import PROTOCOL, ROOT, check, check_photos, load_splits
from predict_photo_health import PhotoHealth
from research_field_transfer import binary_net, make_loader, margins
from train_baselines import features


@torch.inference_mode()
def compare(rows, device):
    signature = json.loads(PROTOCOL.read_text())["sha256"]
    for file, digest in signature.items():
        if file.startswith(("scripts/", "runs/spot_review/", "runs/resnet18/", "runs/field_transfer/",
                            "runs/independent/baselines/", "metadata/")):
            check(ROOT / file, digest)
    check(ROOT / "checkpoints/resnet18-f37072fd.pth",
          "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
    base = ROOT / "runs/independent/baselines"
    args = argparse.Namespace(output=base, data_root=ROOT, pixel_size=32, batch_size=64, device=device)
    scores = {}
    for kind, models in [("pixels", ("knn", "pixel_lr")), ("resnet", ("resnet_lr",))]:
        x = features(rows, kind, "independent_validation", args)
        for name in models:
            model = joblib.load(base / name / "model.joblib")
            if list(model.classes_) != [0, 1]:
                raise ValueError("Unexpected class order")
            scores[name] = model.predict_proba(x)[:, 1] - 0.5

    return [dict(image_id=r["image_id"], **{k: float(v[i]) for k, v in scores.items()}, **other)
            for i, (r, other) in enumerate(zip(rows, field_models(rows, device)))]


@torch.inference_mode()
def field_models(rows, device):
    """Run both fine-tuned ResNet18 models and two DINOv2 rules on the same files."""
    scores = {}
    dev = torch.device(device)
    for name, file in [("resnet", "resnet18/best.pt"), ("field_resnet", "field_transfer/selected.pt")]:
        model = binary_net(ROOT / "runs" / file, dev)
        scores[name] = margins(model, make_loader([(r, None) for r in rows], False, dev), dev)
        del model

    screen = PhotoHealth(ROOT / "runs/spot_review", device, fusion=True)
    scores.update(whole=[], peak=[])
    for i in range(0, len(rows), 6):
        x = torch.stack([screen.prepare(ROOT / r["relative_path"]) for r in rows[i:i+6]])
        logits, heat = screen.model(x.to(dev))
        scores["whole"].extend(logits.cpu().tolist())
        scores["peak"].extend(p["margin"] for p in screen.decode(logits, heat[:, 0].cpu()))
    for name, values in scores.items():
        if len(values) != len(rows) or not np.isfinite(values).all():
            raise ValueError("Invalid validation scores for " + name)
    return [{k: float(v[i]) for k, v in scores.items()}
            for i, r in enumerate(rows)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    path = ROOT / "runs/independent/validation_baselines.csv"
    if path.exists():
        raise SystemExit("The archived validation predictions already exist.")
    rows = load_splits()["validation"]
    check_photos(rows)
    output = compare(rows, args.device)
    with path.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(path, len(output))
