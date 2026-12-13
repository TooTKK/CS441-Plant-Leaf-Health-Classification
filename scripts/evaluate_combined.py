"""Report only the simple-background subset of the team's archived release.

The verify and report commands work offline. Full inference uses the private
release under runs/collaborator_108/release and the frozen local models.
"""
import argparse
from collections import Counter
import csv
import io
import json
import math

from independent_data import LOCK, PROTOCOL, ROOT, check, check_photos, read_csv
from independent_eval import APP, BASELINES, align, classify, infer

RUN = ROOT / "runs/collaborator_108"
DATA = RUN / "release"
OUT = ROOT / "reports/final"
ARCHIVE = ROOT / "reports/historical"
SCORES = ARCHIVE / "combined_predictions.csv"
METRICS = ARCHIVE / "combined_metrics.csv"
SUBSET_SCORES = OUT / "supplementary_predictions.csv"
SUBSET_METRICS = OUT / "supplementary_metrics.csv"
FIELD = ("resnet", "field_resnet", "whole", "peak")
OVERLAP = "tomato_1_91eaedb951"  # UGA1234099, also PlantDoc TRAIN/Pest2371.jpg
PANELS = ("original_field", "simple_background")
ALL = BASELINES + (APP,)
RELEASE = {
    "manifest.csv": "699b1b6495d992c4ac72515c1f553ceebe44330c1b7ee86acc53496a7e63b448",
    "predictions.csv": "101cc6a444326d2a5a343ff7fc3a70baaf53193d18d03d3b03a43ec3e6932470",
    "metrics.csv": "b2299d3749f41405698f5fa8a6cc520867a3d35d0fe578992d1a6056434c11cb",
}


def as_csv(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def inputs():
    for name, digest in RELEASE.items():
        check(DATA / name, digest)
    rows = read_csv(DATA / "manifest.csv")
    for row in rows:
        path = (DATA / row["relative_path"]).resolve()
        path.relative_to(DATA)
        row.update(relative_path=str(path.relative_to(ROOT)), label=int(row["label"]))
    check_photos(rows)
    return rows


def capture(mode, rows, device):
    if mode == "android":
        output = [{APP: m} for m in infer(rows)]
    else:
        from independent_baselines import field_models
        for file, digest in json.loads(PROTOCOL.read_text())["sha256"].items():
            if file.startswith(("runs/field_transfer/", "runs/resnet18/", "runs/spot_review/")):
                check(ROOT / file, digest)
        output = field_models(rows, device)
    if len(output) != len(rows):
        raise ValueError("Missing margins")
    with (RUN / (mode + "_margins.csv")).open("x", newline="") as f:
        f.write(as_csv([dict(image_id=r["image_id"], **v) for r, v in zip(rows, output)]))


def merge(rows):
    rows = align(rows, read_csv(RUN / "field_margins.csv"), FIELD)
    rows = align(rows, read_csv(RUN / "android_margins.csv"), (APP,))
    by_id = {r["image_id"]: r for r in rows}
    for ref in read_csv(DATA / "predictions.csv"):
        r = by_id[ref["image_id"]]
        if (r["label"], r["species"], r["panel"]) != (int(ref["label"]), ref["species"], ref["panel"]):
            raise ValueError("Release labels differ")
        if ref["model"] == "finetuned_resnet18_aug":
            if (r["resnet"] > 0) != int(ref["predicted"]):
                raise ValueError("ResNet18 differs from release")
        else:
            r[ref["model"]] = float(ref["p_diseased"]) - 0.5
            if (r[ref["model"]] > 0) != int(ref["predicted"]):
                raise ValueError("Baseline decision differs from release")
    keep = ("image_id", "panel", "species", "label", "label_confidence", "group_id", "sha256") + ALL
    return [dict(((k, r[k]) for k in keep), known_fit_overlap=int(r["image_id"] == OVERLAP)) for r in rows]


def calculate(rows):
    if len(rows) != 108 or any(len({r[k] for r in rows}) != 108 for k in ("sha256", "image_id")):
        raise ValueError("Expected 108 distinct photo files")
    for r in rows:
        r["label"] = int(r["label"])
        if int(r["known_fit_overlap"]) != int(r["image_id"] == OVERLAP):
            raise ValueError("Inconsistent overlap record")
        for key in ALL:
            r[key] = float(r[key])
            if not math.isfinite(r[key]):
                raise ValueError("Invalid margin")
    cells = Counter((r["panel"], r["species"], r["label"]) for r in rows)
    if cells != {(p, s, y): n for p, n in zip(PANELS, (8, 10))
                 for s in ("Apple", "Grape", "Tomato") for y in (0, 1)}:
        raise ValueError("Panel counts changed")
    return summaries(rows, historical=True)


def summaries(rows, historical=False):
    if historical:
        groups = {k: [r for r in rows if r["panel"] == k] for k in PANELS}
        groups["pooled"] = rows
    else:
        groups = {"simple_background": rows}
    groups["without_known_overlap"] = [r for r in rows if r["image_id"] != OVERLAP]
    if len(groups["without_known_overlap"]) != len(rows) - 1:
        raise ValueError("Expected the known overlap in the simple-background photos")
    for species in ("Apple", "Grape", "Tomato"):
        groups[species] = [r for r in rows if r["species"] == species]
    metrics = []
    cutoff = json.loads(LOCK.read_text())["app_retake_below_abs_margin"]
    for scope, subset in groups.items():
        for key in ALL:
            result = classify(subset, key)
            result.pop("wilson95")  # Some cases share a source figure.
            direct = [r for r in subset if abs(r[APP]) >= cutoff] if key == APP else []
            metrics.append(dict(scope=scope, model=key, **result,
                                direct_n=len(direct) if key == APP else "",
                                direct_correct=sum((r[APP] > 0) == r["label"] for r in direct)
                                if key == APP else ""))
    return as_csv(metrics)


def supplementary():
    rows = read_csv(SCORES)
    if METRICS.read_text() != calculate(rows):
        raise ValueError("Archived scores and metrics disagree")
    original = {r["sha256"] for r in read_csv(ROOT / "metadata/final_evaluation.csv")}
    if {r["sha256"] for r in rows if r["panel"] == "original_field"} != original:
        raise ValueError("The excluded photos differ from the earlier iNaturalist panel")
    selected = [r for r in rows if r["panel"] == "simple_background"]
    hashes = {r["sha256"] for r in selected}
    for split in ("validation", "test"):
        independent = read_csv(ROOT / "metadata" / f"independent_{split}.csv")
        if hashes.intersection(r["sha256"] for r in independent):
            raise ValueError(f"Exact overlap with independent {split}")
    return [(SUBSET_SCORES, as_csv(selected)), (SUBSET_METRICS, summaries(selected))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "report", "field", "android", "merge"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.command in ("verify", "report"):
        for file, content in supplementary():
            if args.command == "report" and not file.exists():
                with file.open("x", encoding="utf-8", newline="") as f:
                    f.write(content)
            if file.read_text(encoding="utf-8") != content:
                raise ValueError(f"Supplementary results differ from {file.name}")
        print("Verified 60 simple-background photos and 8 models, including results without the known overlap.")
    elif args.command == "merge":
        rows = merge(inputs())
        metrics = calculate(rows)
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        for file, content in [(SCORES, as_csv(rows)), (METRICS, metrics)]:
            if file.exists() and file.read_text() != content:
                raise ValueError(f"Run differs from archived {file.name}")
            if not file.exists():
                with file.open("x", encoding="utf-8", newline="") as f:
                    f.write(content)
    else:
        capture(args.command, inputs(), args.device)


if __name__ == "__main__":
    main()
