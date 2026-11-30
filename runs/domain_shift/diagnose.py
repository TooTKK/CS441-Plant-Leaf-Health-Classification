"""Paired inference controls using the saved checkpoint, leaf boxes and keep masks."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import resnet18


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MODEL_RUN = ROOT / "runs" / "resnet18"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def photo(path):
    with Image.open(ROOT / path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def leaf_crop(image, record):
    left, top, right, bottom = [
        float(record[x]) / 100 for x in ("left_pct", "top_pct", "right_pct", "bottom_pct")
    ]
    if (left, top, right, bottom) == (0, 0, 1, 1):
        return image
    cx = (left + right) * image.width / 2
    cy = (top + bottom) * image.height / 2
    span = max((right - left) * image.width, (bottom - top) * image.height) * 1.12
    w, h = min(image.width, round(span)), min(image.height, round(span))
    x = min(max(round(cx - w / 2), 0), image.width - w)
    y = min(max(round(cy - h / 2), 0), image.height - h)
    return image.crop((x, y, x + w, y + h))


def solid_match(image, replace_weight):
    pixels = np.asarray(image).reshape(-1, 3)
    color = np.average(pixels, axis=0, weights=replace_weight.ravel())
    return Image.new("RGB", image.size, tuple(np.rint(color).astype(int)))


def half_size_leaf(image, keep):
    # Scale around the protected region's center so its position is held fixed.
    mask = np.asarray(keep, dtype=float)
    y, x = np.indices(mask.shape)
    cx, cy = np.average(x, weights=mask), np.average(y, weights=mask)
    position = (round(cx / 2), round(cy / 2))
    half = (image.width // 2, image.height // 2)
    leaf = Image.new("RGB", image.size)
    leaf.paste(image.resize(half, Image.Resampling.BILINEAR), position)
    alpha = Image.new("L", image.size, 0)
    alpha.paste(keep.resize(half, Image.Resampling.BILINEAR), position)
    return leaf, alpha


def main():
    torch.set_num_threads(6)
    config = json.loads((MODEL_RUN / "metrics.json").read_text())
    checkpoint = MODEL_RUN / "best.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == json.loads((MODEL_RUN / "test_metrics.json").read_text())["checkpoint_sha256"]
    model = resnet18(weights=None, num_classes=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(memory_format=torch.channels_last).eval()
    size = (config["image_size"],) * 2
    mean = torch.tensor(config["mean"])[None, :, None, None]
    std = torch.tensor(config["std"])[None, :, None, None]
    rows = []
    inputs = []

    def add(cohort, sample, condition, image, field_scene="", repeat=""):
        rows.append(dict(cohort=cohort, relative_path=sample["relative_path"], species=sample["species"],
                         condition=condition, field_scene=field_scene, repeat=repeat))
        inputs.append(np.asarray(image.resize(size, Image.Resampling.BILINEAR)))

    field = read_csv(OUT / "field_boxes.csv")
    validation = read_csv(OUT / "validation_masks.csv")
    by_crop = defaultdict(list)
    scenes = {}
    for row in field:
        image = photo(row["relative_path"])
        by_crop[row["species"]].append(row)
        scenes[row["relative_path"]] = image.resize((256, 256), Image.Resampling.BILINEAR)
        add("independent", row, "original", image)
        add("independent", row, "leaf_crop", leaf_crop(image, row))

    rng = random.Random(11447)
    for row in validation:
        image = photo(row["relative_path"])
        with Image.open(OUT / row["keep_mask"]) as f:
            keep = f.convert("L")
        assert image.size == keep.size == (256, 256)
        weight = 255 - np.asarray(keep)
        add("validation", row, "original", image)
        neutral = solid_match(image, weight)
        add("validation", row, "flat_original_color", Image.composite(image, neutral, keep))
        small_image, small_keep = half_size_leaf(image, keep)
        add("validation", row, "half_flat_original_color", Image.composite(small_image, neutral, small_keep))
        for repeat, context in enumerate(rng.sample(by_crop[row["species"]], 3), 1):
            name = context["relative_path"]
            scene = scenes[name]
            for key, backdrop in [("flat_field_color", solid_match(scene, weight)), ("field_scene", scene)]:
                composite = Image.composite(image, backdrop, keep)
                protected = weight == 0
                assert np.array_equal(np.asarray(image)[protected], np.asarray(composite)[protected])
                add("validation", row, key, composite, name, repeat)
                add("validation", row, "half_" + key, Image.composite(small_image, backdrop, small_keep), name, repeat)

    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = torch.from_numpy(np.stack(inputs[start:start + 32])).permute(0, 3, 1, 2)
            batch = (batch.float() / 255 - mean) / std
            probs = model(batch).softmax(1)[:, 1].tolist()
            for row, prob in zip(rows[start:start + 32], probs):
                row.update(p_diseased=prob, predicted_label=int(prob > config["decision_threshold_diseased"]))

    # Both original-image groups must reproduce the class decisions from the previous GPU run.
    reference = {}
    for filename in ("val_predictions.csv", "test_predictions.csv"):
        reference.update({r["relative_path"]: int(r["predicted_label"]) for r in read_csv(MODEL_RUN / filename)})
    original = [r for r in rows if r["condition"] == "original"]
    assert all(r["predicted_label"] == reference[r["relative_path"]] for r in original)
    with (OUT / "paired_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    def describe(group):
        return {"n": len(group), "predicted_diseased": sum(r["predicted_label"] for r in group),
                "median_p_diseased": float(np.median([r["p_diseased"] for r in group]))}

    groups = defaultdict(list)
    for r in rows:
        groups[(r["cohort"], r["condition"])].append(r)
    field_pairs = {r["relative_path"]: {} for r in field}
    for r in rows:
        if r["cohort"] == "independent":
            field_pairs[r["relative_path"]][r["condition"]] = r["predicted_label"]
    flips = sum(pair["original"] == 1 and pair["leaf_crop"] == 0 for pair in field_pairs.values())
    regressions = sum(pair["original"] == 0 and pair["leaf_crop"] == 1 for pair in field_pairs.values())
    summary = {
        "checkpoint_sha256": digest, "matched_original_decisions": len(original),
        "method": {
            "independent": "All 41 visually supported healthy photos, one manually outlined rectangle per photo, converted to a centered square with 12% margin and clipped to the image. A frame already filled by a leaf is kept intact.",
            "validation": "30 healthy photos per crop randomly selected from the fixed validation manifest, seed 76017. Three different same-crop scenes sampled from the 41 photos, seed 11447.",
            "mask": "Convex hull from the official segmented leaf, expanded to include connected green or dark foreground in the original. Original pixels are kept inside the hull and its 9 px margin. A 9 px outer band blends the backdrop. The saved PNG gives the exact keep weight.",
            "flat_controls": "Constant RGB equals the weighted mean of the area being replaced in the original or the same field scene. Each scene and its flat-color control use the same leaf, framing, and keep mask.",
            "half_size": "The original leaf and its keep mask are resized together to 50% width and height around their common centroid, on the identical solid or textured backdrop used for the full-size leaf.",
            "inference": "CPU float32; EXIF, RGB, bilinear resize to 192x192, ImageNet normalization, frozen epoch 6, threshold 0.5. Diagnostic variants only.",
        },
        "counts": {f"{cohort}/{condition}": describe(group) for (cohort, condition), group in groups.items()},
        "field_crop_changes": {"false_positive_to_healthy": flips, "healthy_to_false_positive": regressions},
        "field_scene_by_repeat": {
            k: describe([r for r in groups[("validation", "field_scene")] if r["repeat"] == k]) for k in (1, 2, 3)
        },
    }
    (OUT / "diagnosis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "method"}, indent=2))

    # Fixed illustrations: the first validation leaf of each crop, first assigned scene.
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    picture = Image.new("RGB", (1024, 790), "white")
    draw = ImageDraw.Draw(picture)
    for col, title in enumerate(("Original", "Matched mean color", "Field scene", "Field scene, half size")):
        draw.text((256 * col + 16, 7), title, font=heading, fill="black")
    for j, species in enumerate(("Apple", "Grape", "Tomato")):
        case = next(r["relative_path"] for r in validation if r["species"] == species)
        for col, key in enumerate(("original", "flat_field_color", "field_scene", "half_field_scene")):
            k = next(i for i, r in enumerate(rows) if r["relative_path"] == case and r["condition"] == key
                     and r["repeat"] in ("", 1))
            x, y = 256 * col + 16, 37 + 250 * j
            picture.paste(Image.fromarray(inputs[k]).resize((212, 212), Image.Resampling.NEAREST), (x, y))
            draw.text((x, y + 215), f"{species}   P(disease) {rows[k]['p_diseased']:.4f}",
                      font=font, fill="black")
    picture.save(OUT / "paired_examples.png")


if __name__ == "__main__":
    main()
