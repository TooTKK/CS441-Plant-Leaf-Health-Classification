"""Build a photo-level development split from the original PlantDoc TRAIN annotations."""

import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/plantdoc_source"
CACHE = ROOT / "data/field_transfer_cache"
OUT = ROOT / "runs/field_transfer"
REVISION = "4730a233a555b30ee98e0879c63ad25d82407455"
SEED = 44172
TARGET = {
    "Apple leaf": ("Apple", 0), "Apple Scab Leaf": ("Apple", 1), "Apple rust leaf": ("Apple", 1),
    "grape leaf": ("Grape", 0), "grape leaf black rot": ("Grape", 1),
    "Tomato leaf": ("Tomato", 0),
    **{s: ("Tomato", 1) for s in ["Tomato Early blight leaf", "Tomato Septoria leaf spot",
       "Tomato leaf bacterial spot", "Tomato leaf late blight", "Tomato leaf mosaic virus",
       "Tomato leaf yellow virus", "Tomato mold leaf"]},
}
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bits(array):
    return int.from_bytes(np.packbits(array).tobytes(), "big")


def fingerprints(image):
    gray = image.convert("L")
    small = np.array(gray.resize((9, 8), Image.Resampling.LANCZOS))
    square = np.array(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = dctn(square, norm="ortho")[:8, :8]
    flip_low = low.copy()
    flip_low[:, 1::2] *= -1
    rev = small[:, ::-1]
    return (bits(small[:, 1:] > small[:, :-1]), bits(low > np.median(low)),
            bits(rev[:, 1:] > rev[:, :-1]), bits(flip_low > np.median(flip_low)))


def protected_hashes(row):
    with Image.open(ROOT / row["relative_path"]) as image:
        return fingerprints(ImageOps.exif_transpose(image))[:2]


def near_matches(column_d, column_p, hashes):
    def distances(column, value):
        octets = np.bitwise_xor(column, np.uint64(value)).view(np.uint8).reshape(-1, 8)
        return POPCOUNT[octets].sum(axis=1, dtype=np.uint16)
    d, p, reflected_d, reflected_p = hashes
    return ((distances(column_d, d) <= 5) | (distances(column_p, p) <= 6) |
            (distances(column_d, reflected_d) <= 5) | (distances(column_p, reflected_p) <= 6))


def filename_group(name):
    stem = unquote(name).split("?")[0].lower()
    stem = re.sub(r"(\.(jpe?g|png|gif|webp))+$", "", stem)
    stem = re.sub(r"[-_ ]\d{2,5}x\d{2,5}$|[-_ ](small|large|scaled|copy)$|\s*\(\d+\)$", "", stem)
    # Conservatively keep similarly named numbered series from the same pool together.
    series = re.sub(r"[-_ ]?\d{1,3}$", "", stem)
    return series if len(series) >= 8 and re.search(r"[a-z]{4,}", series) else stem


def load_photo(name, boxes):
    path = SOURCE / "TRAIN" / name
    if Path(name).name != name or not path.is_file():
        raise ValueError("missing_file")
    with Image.open(path) as source:
        original_size = source.size
        orientation = source.getexif().get(274, 1)
        image = ImageOps.exif_transpose(source).convert("RGB")
    w, h = image.size
    normalized = []
    for box in boxes:
        bw, bh = int(box["width"]), int(box["height"])
        x0, y0 = max(0, int(box["xmin"]) - 1) / bw, max(0, int(box["ymin"]) - 1) / bh
        x1, y1 = min(bw, int(box["xmax"])) / bw, min(bh, int(box["ymax"])) / bh
        if (bw, bh) != (w, h):
            if (bw, bh) != original_size or orientation not in (6, 8):
                raise ValueError("annotation_size_mismatch")
            if orientation == 6:
                x0, y0, x1, y1 = 1 - y1, x0, 1 - y0, x1
            else:
                x0, y0, x1, y1 = y0, 1 - x1, y1, 1 - x0
        if x1 > x0 and y1 > y0 and 8 * max((x1-x0)*w, (y1-y0)*h) >= max(w, h):
            normalized.append(tuple(round(v, 7) for v in (x0, y0, x1, y1)))
    if not normalized:
        raise ValueError("no_eligible_leaf_box")
    image_hash = sha256(path)
    hashes = fingerprints(image)
    cached = CACHE / (image_hash + ".jpg")
    if not cached.is_file():
        image.thumbnail((720, 720), Image.Resampling.LANCZOS)
        image.save(cached, quality=95)
    species, label = TARGET[boxes[0]["class"]]
    return {"filename": name, "species": species, "label": label, "sha256": image_hash,
            "area": w*h, "hashes": hashes, "path": str(cached.relative_to(ROOT)),
            "boxes": sorted(set(normalized))}


def main():
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected PlantDoc revision {REVISION}, found {revision}")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    protected, protected_splits = [], []
    splits = ["train", "val", "test_candidates", "final_evaluation"]
    for split in splits:
        rows = read_csv(ROOT / "metadata" / (split + ".csv"))
        protected.extend(rows)
        protected_splits.extend([split] * len(rows))
    print(f"Fingerprinting {len(protected)} existing project photos", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        protected_values = np.array(list(pool.map(protected_hashes, protected)), dtype=np.uint64)
    ref_d, ref_p = [np.ascontiguousarray(col) for col in protected_values.T]
    ref_sha = defaultdict(set)
    for row, split in zip(protected, protected_splits):
        ref_sha[row["sha256"]].add(split)

    annotations = defaultdict(list)
    for row in read_csv(SOURCE / "train_labels.csv"):
        annotations[row["filename"]].append(row)
    photos, exclusions = [], []
    def exclude(name, reason):
        exclusions.append({"filename": name, "reason": reason})
    for name, boxes in sorted(annotations.items()):
        labels = {TARGET.get(b["class"]) for b in boxes}
        if labels == {None}:
            continue
        if len(labels) != 1:
            exclude(name, "mixed_species_or_binary_reference")
            continue
        try:
            photos.append(load_photo(name, boxes))
        except (OSError, ValueError) as error:
            exclude(name, str(error))

    print(f"Screening {len(photos)} field photos for overlaps and near duplicates", flush=True)
    parents = list(range(len(photos)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    field_d, field_p = [np.ascontiguousarray(c) for c in np.array(
        [r["hashes"][:2] for r in photos], dtype=np.uint64).T]
    seen_names, overlaps = {}, {}
    for i, row in enumerate(photos):
        hits = near_matches(ref_d, ref_p, row["hashes"]).nonzero()[0]
        overlaps[i] = ref_sha[row["sha256"]] | {protected_splits[k] for k in hits}
        similar = near_matches(field_d[:i], field_p[:i], row["hashes"]).nonzero()[0].tolist()
        name_key = filename_group(row["filename"])
        if name_key in seen_names:
            similar.append(seen_names[name_key])
        seen_names[name_key] = i
        for other in similar:
            parents[root(other)] = root(i)
    groups = defaultdict(list)
    for i in range(len(photos)):
        groups[root(i)].append(i)
    strata = defaultdict(list)
    for members in groups.values():
        blocked = sorted(set().union(*(overlaps[i] for i in members)))
        cells = {(photos[i]["species"], photos[i]["label"]) for i in members}
        if blocked or len(cells) != 1:
            reason = "overlap:" + ",".join(blocked) if blocked else "conflicting_group_labels"
            for i in members:
                exclude(photos[i]["filename"], reason)
            continue
        keep = min(members, key=lambda i: (-photos[i]["area"], photos[i]["filename"]))
        chosen = photos[keep]
        for i in members:
            if i != keep:
                exclude(photos[i]["filename"], "duplicate_or_series_of:" + chosen["filename"])
        strata[cells.pop()].append({
            "filename": chosen["filename"], "species": chosen["species"], "label": chosen["label"],
            "relative_path": chosen["path"], "source_sha256": chosen["sha256"],
            "related_photos": len(members), "boxes_json": json.dumps(chosen["boxes"], separators=(",", ":"))
        })

    manifest = []
    if len(strata) != 6:
        raise ValueError("Expected two health labels for each of three crops")
    for j, (cell, rows) in enumerate(sorted(strata.items())):
        rows.sort(key=lambda r: r["filename"])
        np.random.RandomState(SEED + j).shuffle(rows)
        audit, select = round(0.20 * len(rows)), round(0.15 * len(rows))
        for i, row in enumerate(rows):
            row["split"] = "audit" if i < audit else "select" if i < audit + select else "fit"
            manifest.append(row)
    manifest_path = OUT / "field_manifest.csv"
    write_csv(manifest_path, sorted(manifest, key=lambda r: (r["split"], r["filename"])))
    write_csv(OUT / "field_exclusions.csv", exclusions)
    report = {
        "source": "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset",
        "source_revision": revision, "source_partition": "TRAIN only", "seed": SEED,
        "project_reference_counts": dict(Counter(protected_splits)), "manifest_sha256": sha256(manifest_path),
        "retained_by_split": dict(Counter(r["split"] for r in manifest)),
        "counts_by_split_species_label": dict(sorted(Counter(
            f"{r['split']} {r['species']} {r['label']}" for r in manifest).items())),
        "exclusions": dict(Counter(r["reason"].split(":")[0] for r in exclusions)),
        "excluded_protected_groups_by_split": dict(Counter(
            s for group in groups.values() for s in set().union(*(overlaps[i] for i in group)))),
        "screen": "SHA-256, dHash <= 5 or pHash <= 6, including mirror comparisons. One representative per connected near-duplicate or normalized filename series. Original photographer IDs are unavailable.",
    }
    (OUT / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
