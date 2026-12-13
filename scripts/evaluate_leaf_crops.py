"""Score the visually reviewed leaf boxes in the frozen final evaluation."""

import argparse
import csv
import hashlib
import json
import statistics
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import transforms
from torchvision.models import resnet18

from train_resnet18 import ROOT


IMAGE_MANIFEST = ROOT / "metadata/final_evaluation.csv"
BOX_MANIFEST = ROOT / "metadata/final_evaluation_leaf_boxes.csv"
METHODS = """Leaf crops from the CS441 final evaluation

Each image has one vote. The health reference applies to the original photograph's
focal foliage. Individual leaves have no verified health labels.

Images were shuffled for visual review. The reviewer drew rectangular boxes on
individually distinguishable target leaves and reviewed the extracted regions
without displaying health labels or classifier scores. Apple and grape use leaf
blades. Tomato uses individual leaflets. A box must span at least one eighth of
the original photo's longer side along one axis. Indistinct, very small or
heavily obscured blades were omitted. A close-up of one blade can fill a box.
Overlapping leaves can share some background or neighboring pixels.

leaf_boxes.csv gives pixel coordinates after EXIF orientation. Left and top are
inclusive. Right and bottom are exclusive. crops/ contains lossless PNG extracts
of the decoded original photographs. review/ shows the numbered boxes.
source_manifest.csv identifies the photographer, source and license by image ID.
Each crop and numbered preview carries its source photograph's credit and license.

The validation-selected ResNet18 scores each crop with its original full-frame
resize and normalization. Mean P(diseased) is the arithmetic mean of the crop
scores in one photo. A mean strictly greater than 0.5 predicts diseased. The
fraction of crops individually predicted diseased is also reported. This is an
exploratory paired analysis performed after the full-frame result was known.
"""


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_metrics(rows, prediction):
    confusion = [[0, 0], [0, 0]]
    for row in rows:
        confusion[row["true_image_label"]][row[prediction]] += 1
    correct = confusion[0][0] + confusion[1][1]
    return {"correct": correct, "images": len(rows), "accuracy": correct / len(rows),
            "confusion_true_rows_predicted_columns_healthy_then_diseased": confusion}


@torch.inference_mode()
def evaluate(run, stage):
    training = json.loads((run / "metrics.json").read_text())
    baseline = json.loads((run / "final_evaluation/metrics.json").read_text())
    checkpoint = run / "best.pt"
    if (digest(checkpoint) != baseline["checkpoint_sha256"] or
            digest(IMAGE_MANIFEST) != baseline["manifest_sha256"]):
        raise ValueError("Checkpoint or source manifest differs from the frozen full-frame baseline")

    photos = read_rows(IMAGE_MANIFEST)
    original_rows = read_rows(run / "final_evaluation/predictions.csv")
    originals = {r["image_id"]: r for r in original_rows}
    annotations = defaultdict(list)
    for box in read_rows(BOX_MANIFEST):
        annotations[box["image_id"]].append(box)
    photo_ids = {r["image_id"] for r in photos}
    if (len(photo_ids) != len(photos) or len(originals) != len(original_rows) or
            photo_ids != set(originals) or photo_ids != set(annotations)):
        raise ValueError("Each frozen photo needs a full-frame prediction and at least one leaf box")

    size = training["image_size"]
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                    transforms.Normalize(training["mean"], training["std"])])
    threshold = training["decision_threshold_diseased"]
    model = resnet18(weights=None, num_classes=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(memory_format=torch.channels_last).eval()
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    image_rows, leaf_rows = [], []
    with zipfile.ZipFile(stage / "leaf_crops.zip", "w") as bundle:
        for photo in photos:
            image_id = photo["image_id"]
            original = originals[image_id]
            path = ROOT / photo["relative_path"]
            if (digest(path) != photo["sha256"] or photo["label"] != original["true_label"] or
                    photo["relative_path"] != original["relative_path"]):
                raise ValueError(f"Frozen image or reference mismatch for {image_id}")
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = image.size
            preview = image.copy()
            draw = ImageDraw.Draw(preview)
            inputs, new_rows = [], []
            seen_ids, seen_boxes = set(), set()
            for box in annotations[image_id]:
                leaf_id = box["leaf_id"]
                bounds = tuple(int(box[k]) for k in ("left", "top", "right", "bottom"))
                left, top, right, bottom = bounds
                if (image.size != (int(box["image_width"]), int(box["image_height"])) or
                        not (0 <= left < right <= w and 0 <= top < bottom <= h) or
                        8 * max(right - left, bottom - top) < max(w, h) or
                        bounds in seen_boxes or leaf_id in seen_ids):
                    raise ValueError(f"Invalid or duplicate region for {image_id}/{leaf_id}")
                seen_boxes.add(bounds)
                seen_ids.add(leaf_id)
                crop = image.crop(bounds)
                inputs.append(transform(crop))
                crop_path = f"crops/{image_id}/{leaf_id}.png"
                with bundle.open(crop_path, "w") as target:
                    crop.save(target, format="PNG", compress_level=4)
                draw.rectangle((left, top, right - 1, bottom - 1), outline="#ffe058", width=3)
                draw.text((left + 2, top + 1), leaf_id.partition("_")[2], font=font,
                          fill="white", stroke_width=2, stroke_fill="black")
                new_rows.append({"image_id": image_id, "leaf_id": leaf_id, "species": photo["species"],
                                 "unit": "leaflet" if photo["species"] == "Tomato" else "blade",
                                 "left": left, "top": top, "right": right, "bottom": bottom,
                                 "crop_path": crop_path})
            batch = torch.stack(inputs).contiguous(memory_format=torch.channels_last)
            scores = model(batch).softmax(1)[:, 1].tolist()
            for row, score in zip(new_rows, scores):
                row.update(p_diseased=score, predicted_leaf_label=int(score > threshold))
            leaf_rows.extend(new_rows)
            count = sum(row["predicted_leaf_label"] for row in new_rows)
            mean = statistics.mean(scores)
            preview_path = f"review/{image_id}.jpg"
            with bundle.open(preview_path, "w") as target:
                preview.save(target, format="JPEG", quality=90)
            image_rows.append({
                "image_id": image_id, "species": photo["species"], "true_image_label": int(photo["label"]),
                "n_leaves": len(scores), "n_predicted_diseased_leaves": count,
                "fraction_predicted_diseased": count / len(scores), "mean_p_diseased": mean,
                "image_prediction": int(mean > threshold),
                "full_frame_p_diseased": float(original["p_diseased"]),
                "full_frame_prediction": int(original["predicted_label"]),
                "review_image": preview_path, "source_page_url": photo["source_page_url"],
            })

        changed = [r for r in image_rows if r["full_frame_prediction"] != r["image_prediction"]]
        fixed = sum(r["image_prediction"] == r["true_image_label"] for r in changed)
        lost = len(changed) - fixed
        counts = [r["n_leaves"] for r in image_rows]
        report = {
            "analysis": "Exploratory paired image-level evaluation with visually reviewed leaf boxes",
            "checkpoint_sha256": baseline["checkpoint_sha256"], "manifest_sha256": baseline["manifest_sha256"],
            "box_manifest_sha256": digest(BOX_MANIFEST), "selected_epoch": training["best_epoch"],
            "aggregation": "Equal-weight arithmetic mean of P(diseased) within each image",
            "threshold_strictly_greater_than": threshold, "n_photos": len(image_rows),
            "n_distinct_observers": len({r["observer"] for r in photos}), "n_crops": len(leaf_rows),
            "min_median_max_crops_per_image": [min(counts), statistics.median(counts), max(counts)],
            "full_frame": image_metrics(image_rows, "full_frame_prediction"),
            "leaf_mean": image_metrics(image_rows, "image_prediction"),
            "paired_changes": {"wrong_to_correct": fixed, "correct_to_wrong": lost,
                               "unchanged": len(image_rows) - len(changed)},
            "leaf_mean_by_species": {species: image_metrics([r for r in image_rows if r["species"] == species],
                                                             "image_prediction")
                                     for species in sorted({r["species"] for r in image_rows})},
        }
        write_rows(stage / "leaf_predictions.csv", leaf_rows)
        write_rows(stage / "image_predictions.csv", image_rows)
        (stage / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        bundle.writestr("METHODS.txt", METHODS)
        bundle.write(IMAGE_MANIFEST, "source_manifest.csv", compress_type=zipfile.ZIP_DEFLATED)
        bundle.write(BOX_MANIFEST, "leaf_boxes.csv", compress_type=zipfile.ZIP_DEFLATED)
        for name in ("leaf_predictions.csv", "image_predictions.csv", "metrics.json"):
            bundle.write(stage / name, name, compress_type=zipfile.ZIP_DEFLATED)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/resnet18")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "leaf_crop_evaluation"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        summary = evaluate(args.run, stage)
        output.mkdir(parents=True, exist_ok=True)
        for artifact in stage.iterdir():
            artifact.replace(output / artifact.name)
    print(json.dumps(summary, indent=2))
