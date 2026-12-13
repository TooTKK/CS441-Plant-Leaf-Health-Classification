"""Fit field-adapted ResNet18s and evaluate the development-selected model."""

import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import resnet18

from prepare_field_development import OUT, ROOT, SEED, read_csv, sha256, write_csv
from train_resnet18 import MEAN, SIDE, STD


FIELD = OUT / "field_manifest.csv"
OLD = ROOT / "runs/resnet18/best.pt"
IMAGENET = ROOT / "checkpoints/resnet18-f37072fd.pth"
CELLS = [(s, k) for s in ("Apple", "Grape", "Tomato") for k in (0, 1)]
EPOCHS = 8
TRANSFORM = T.Compose([T.Resize((SIDE, SIDE)), T.ToTensor(), T.Normalize(MEAN, STD)])
AUGMENT = T.Compose([T.Resize((SIDE, SIDE)), T.RandomHorizontalFlip(),
                     T.RandomApply([T.ColorJitter(.18, .18, .12, .025)], p=.6),
                     T.ToTensor(), T.Normalize(MEAN, STD)])


def field_rows(split):
    rows = [r for r in read_csv(FIELD) if r["split"] == split]
    return [dict(r, id=r["source_sha256"], label=int(r["label"]), boxes=json.loads(r["boxes_json"]))
            for r in rows]


def project_rows(split):
    return [dict(r, id=r.get("image_id", r["relative_path"]), label=int(r["label"]), boxes=[])
            for r in read_csv(ROOT / "metadata" / (split + ".csv"))]


class Views(Dataset):
    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row, box = self.entries[index]
        with Image.open(ROOT / row["relative_path"]) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
        if box is not None:
            if row.get("boxes_in_pixels"):
                bounds = box
            else:
                w, h = im.size
                bounds = (math.floor(box[0] * w), math.floor(box[1] * h),
                          math.ceil(box[2] * w), math.ceil(box[3] * h))
            im = im.crop(bounds)
        return self.transform(im), row["label"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def binary_net(weights, device):
    net = resnet18(weights=None, num_classes=2)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net.to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def margins(model, loader, device):
    model.eval()
    parts = []
    for images, _ in loader:
        images = images.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        logits = model(images)
        parts.append((logits[:, 1] - logits[:, 0]).double().cpu().numpy())
    return np.concatenate(parts)


def make_loader(entries, train, device):
    workers = 2 if device.type == "cuda" else 0
    return DataLoader(Views(entries, AUGMENT if train else TRANSFORM), batch_size=32 if train else 64,
                      num_workers=workers, pin_memory=device.type == "cuda")


def stats(rows, scores, threshold):
    labels = np.array([r["label"] for r in rows])
    species = np.array([r["species"] for r in rows])
    preds = scores > threshold
    cells = {}
    for crop, label in CELLS:
        subset = (species == crop) & (labels == label)
        cells[f"{crop}_{label}"] = {"correct": int((preds[subset] == label).sum()), "n": int(subset.sum())}
    cm = [[int(((labels == k) & (preds == j)).sum()) for j in (0, 1)] for k in (0, 1)]
    return {"n": len(rows), "correct": int((preds == labels).sum()), "accuracy": float((preds == labels).mean()),
            "healthy_recall": cm[0][0] / sum(cm[0]), "diseased_recall": cm[1][1] / sum(cm[1]),
            "mean_six_recalls": float(np.mean([c["correct"] / c["n"] for c in cells.values()])),
            "auroc": float(roc_auc_score(labels, scores)), "confusion_healthy_diseased": cm,
            "by_crop_and_label": cells}


def balanced_threshold(rows, scores):
    unique = np.unique(scores)
    bounds = [np.nextafter(unique[0], -np.inf), unique[-1], 0.0]
    candidates = np.unique(np.r_[bounds, (unique[:-1] + unique[1:]) / 2])
    y = np.array([r["label"] for r in rows])
    cell_counts = defaultdict(int)
    for r in rows:
        cell_counts[(r["species"], r["label"])] += 1
    weights = np.array([1.0 / cell_counts[(r["species"], r["label"])] for r in rows])
    values = (weights[:, None] * ((scores[:, None] > candidates) == y[:, None])).sum(0)
    tied = candidates[np.isclose(values, values.max(), atol=1e-12, rtol=0)]
    return float(min(tied, key=lambda t: (abs(t), t)))


def sampling_pools(rows):
    pools = defaultdict(list)
    for r in rows:
        pools[(r["species"], r["label"])].append(r)
    return pools


def epoch_views(field, village, epoch):
    rng = random.Random(SEED + 1000 + epoch)
    entries = []
    for cell in CELLS:
        for _ in range(150):
            row = rng.choice(field[cell])
            box = rng.choice(row["boxes"]) if rng.random() < .4 else None
            entries.append((row, box))
        entries.extend((rng.choice(village[cell]), None) for _ in range(50))
    rng.shuffle(entries)
    return entries


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fit(device):
    protocol = {
        "training_source": "Deduplicated PlantDoc TRAIN and the project's PlantVillage training split",
        "candidate_order": ["original", "threshold_only", "adapt_project", "adapt_imagenet"],
        "selection": "Highest mean of the six crop-by-health recalls on the 136-image selection split; prefer the earlier candidate on ties. Within one training run prefer the earliest epoch.",
        "whole_photo_primary": True, "paired_secondary": "Previously fixed mean of leaf probabilities",
        "audit": "Separate PlantDoc TRAIN images held out from fitting and selection",
        "project_recheck": "One locked primary and one prespecified secondary on the previously seen 48 photos",
        "sampling": "Per epoch, per crop-by-label group: 150 field views, 50 PlantVillage views, sampled with replacement. Each field view has a 40% chance to use one annotated leaf.",
        "optimizer": "AdamW, backbone LR 0.0001, classifier LR 0.0006, weight decay 0.01, cosine schedule to 0.00002, cross-entropy label smoothing 0.05",
        "threshold": "Original and both fine-tunes use logit margin > 0; threshold-only fits a margin on selection data; choose closest to zero on a tie.",
        "epochs": EPOCHS, "seed": SEED, "field_manifest_sha256": sha256(FIELD),
        "original_checkpoint_sha256": sha256(OLD), "imagenet_checkpoint_sha256": sha256(IMAGENET),
    }
    baseline_config = json.loads((ROOT / "runs/resnet18/final_evaluation/metrics.json").read_text())
    if protocol["original_checkpoint_sha256"] != baseline_config["checkpoint_sha256"]:
        raise ValueError("Original checkpoint differs from the one used for the existing baseline")
    save_json(OUT / "protocol.json", protocol)
    select = field_rows("select")
    dev_loader = make_loader([(r, None) for r in select], False, device)
    field, village = sampling_pools(field_rows("fit")), sampling_pools(project_rows("train"))
    base = binary_net(OLD, device)
    raw = margins(base, dev_loader, device)
    del base
    candidates = {}
    for name, threshold in [("original", 0.0), ("threshold_only", balanced_threshold(select, raw))]:
        candidates[name] = {"weights": str(OLD.relative_to(ROOT)), "epoch": None, "margin_threshold": threshold,
                            "selection": stats(select, raw, threshold)}
    history = []
    for name in ["adapt_project", "adapt_imagenet"]:
        seed_everything(SEED)
        if name == "adapt_project":
            model = binary_net(OLD, device)
        else:
            model = resnet18(weights=None)
            model.load_state_dict(torch.load(IMAGENET, map_location="cpu", weights_only=True))
            model.fc = nn.Linear(model.fc.in_features, 2)
            model.to(device=device, memory_format=torch.channels_last)
        groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": .0001},
                  {"params": model.fc.parameters(), "lr": .0006}]
        optimizer = torch.optim.AdamW(groups, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=.00002)
        criterion = nn.CrossEntropyLoss(label_smoothing=.05)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best = -1
        for epoch in range(1, EPOCHS + 1):
            seed_everything(SEED + epoch)
            loader = make_loader(epoch_views(field, village, epoch), True, device)
            model.train()
            for pixels, labels in loader:
                pixels = pixels.to(device=device, memory_format=torch.channels_last, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = criterion(model(pixels), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()
            report = stats(select, margins(model, dev_loader, device), 0)
            metric = report["mean_six_recalls"]
            history.append({"candidate": name, "epoch": epoch, "six_recall": metric,
                            "accuracy": report["accuracy"], "auroc": report["auroc"]})
            print(f"{name} epoch {epoch} | selection six-cell recall {metric:.4f} | AUROC {report['auroc']:.4f}",
                  flush=True)
            if metric > best + 1e-12:
                best = metric
                path = OUT / (name + ".pt")
                torch.save(model.state_dict(), path)
                candidates[name] = {"weights": str(path.relative_to(ROOT)), "epoch": epoch,
                                    "margin_threshold": 0.0, "selection": report}
        del model, optimizer, scaler, scheduler
    selected = max(protocol["candidate_order"], key=lambda name: round(candidates[name]["selection"]["mean_six_recalls"], 12))
    chosen = candidates[selected]
    shutil.copyfile(ROOT / chosen["weights"], OUT / "selected.pt")
    lock = {"selected": selected, "epoch": chosen["epoch"], "margin_threshold": chosen["margin_threshold"],
            "selected_weights_sha256": sha256(OUT / "selected.pt"), "field_manifest_sha256": sha256(FIELD),
            "protocol_sha256": sha256(OUT / "protocol.json"), "candidates": candidates}
    write_csv(OUT / "training_history.csv", history)
    save_json(OUT / "selection_lock.json", lock)
    print(f"Locked {selected} at epoch {chosen['epoch']}, margin threshold {chosen['margin_threshold']:.6g}", flush=True)


def probability(margins):
    return 1.0 / (1.0 + np.exp(-np.clip(margins, -700, 700)))


def score_leaves(model, rows, device):
    entries = [(r, box) for r in rows for box in r["boxes"]]
    if any(not r["boxes"] for r in rows):
        raise ValueError("Missing annotations for leaf mean comparison")
    predictions = probability(margins(model, make_loader(entries, False, device), device))
    offset, means = 0, []
    for r in rows:
        n = len(r["boxes"])
        means.append(predictions[offset:offset+n].mean())
        offset += n
    return np.array(means)


def paired(rows, baseline, proposed):
    correct0 = baseline == np.array([r["label"] for r in rows])
    correct1 = proposed == np.array([r["label"] for r in rows])
    return {"wrong_to_correct": int((~correct0 & correct1).sum()), "correct_to_wrong": int((correct0 & ~correct1).sum()),
            "unchanged": int((baseline == proposed).sum())}


def evaluate(device):
    lock = json.loads((OUT / "selection_lock.json").read_text())
    if (sha256(OUT / "selected.pt") != lock["selected_weights_sha256"] or sha256(FIELD) != lock["field_manifest_sha256"]
            or sha256(OUT / "protocol.json") != lock["protocol_sha256"]):
        raise ValueError("Evaluation inputs differ from the locked selection")
    audit = field_rows("audit")
    audit_loader = make_loader([(r, None) for r in audit], False, device)
    by_weight, audit_results, audit_predictions = {}, {}, {}
    for name, candidate in lock["candidates"].items():
        weights = candidate["weights"]
        if weights not in by_weight:
            by_weight[weights] = margins(binary_net(ROOT / weights, device), audit_loader, device)
        scores = by_weight[weights]
        audit_results[name] = stats(audit, scores, candidate["margin_threshold"])
        audit_predictions[name] = scores > candidate["margin_threshold"]
    model = binary_net(OUT / "selected.pt", device)
    threshold = lock["margin_threshold"]
    p_cut = float(probability(threshold))
    audit_leaf = score_leaves(model, audit, device)
    report = {"locked_candidate": lock["selected"], "checkpoint_sha256": lock["selected_weights_sha256"],
              "selection_lock_sha256": sha256(OUT / "selection_lock.json"),
              "audit": audit_results, "audit_selected_leaf_mean": stats(audit, audit_leaf, p_cut),
              "audit_paired": paired(audit, audit_predictions["original"], audit_predictions[lock["selected"]])}
    audit_rows = []
    for i, r in enumerate(audit):
        row = {"source_sha256": r["id"], "filename": r["filename"], "species": r["species"], "true_label": r["label"]}
        for name, cand in lock["candidates"].items():
            row[name + "_margin"] = float(by_weight[cand["weights"]][i])
            row[name + "_prediction"] = int(audit_predictions[name][i])
        row["selected_leaf_mean_p"] = float(audit_leaf[i])
        audit_rows.append(row)
    write_csv(OUT / "audit_predictions.csv", audit_rows)
    print("Scored the held-out development audit", flush=True)

    project = project_rows("final_evaluation")
    project_by_id = {r["id"]: r for r in project}
    manifest_path = ROOT / "metadata/final_evaluation.csv"
    box_path = ROOT / "metadata/final_evaluation_leaf_boxes.csv"
    crop_record = json.loads((ROOT / "runs/resnet18/leaf_crop_evaluation/metrics.json").read_text())
    if sha256(manifest_path) != crop_record["manifest_sha256"] or sha256(box_path) != crop_record["box_manifest_sha256"]:
        raise ValueError("Project photos or boxes differ from the original paired crop experiment")
    for row in project:
        if sha256(ROOT / row["relative_path"]) != row["sha256"]:
            raise ValueError(f"Changed project photograph {row['id']}")
        row["boxes_in_pixels"] = True
    for box in read_csv(box_path):
        project_by_id[box["image_id"]]["boxes"].append(tuple(
            int(box[k]) for k in ("left", "top", "right", "bottom")))
    whole = margins(model, make_loader([(r, None) for r in project], False, device), device)
    leaf = score_leaves(model, project, device)
    original = {r["image_id"]: r for r in read_csv(ROOT / "runs/resnet18/final_evaluation/predictions.csv")}
    old_preds = np.array([int(original[r["id"]]["predicted_label"]) for r in project])
    report["project48_full"] = stats(project, whole, threshold)
    report["project48_leaf_mean"] = stats(project, leaf, p_cut)
    report["project48_paired_vs_original_full"] = paired(project, old_preds, whole > threshold)
    report["project48_paired_leaf_vs_full"] = paired(project, whole > threshold, leaf > p_cut)
    report["project48_box_sha256"] = sha256(ROOT / "metadata/final_evaluation_leaf_boxes.csv")
    rows = [{"image_id": r["id"], "species": r["species"], "true_label": r["label"],
             "baseline_prediction": int(old_preds[i]), "full_margin": float(whole[i]),
             "full_p_diseased": float(probability(whole[i])), "full_prediction": int(whole[i] > threshold),
             "n_leaf_regions": len(r["boxes"]), "leaf_mean_p_diseased": float(leaf[i]),
             "leaf_mean_prediction": int(leaf[i] > p_cut)} for i, r in enumerate(project)]
    write_csv(OUT / "project48_predictions.csv", rows)
    validation = project_rows("val")
    val = margins(model, make_loader([(r, None) for r in validation], False, device), device)
    report["plantvillage_validation"] = stats(validation, val, threshold)
    save_json(OUT / "results.json", report)
    for key in ("project48_full", "project48_leaf_mean", "plantvillage_validation"):
        r = report[key]
        print(f"{key}: {r['correct']}/{r['n']}, mean six-cell recall {r['mean_six_recalls']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fit", "evaluate"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.step == "fit":
        fit(torch.device(args.device))
    else:
        evaluate(torch.device(args.device))
