"""Score the locked Android export once per split, or recompute metrics offline."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math

from independent_data import (CROPS, LOCK, PROTOCOL, ROOT, SPLITS, check, check_photos,
                              load_splits, read_csv, sha256)

OUT = ROOT / "reports/independent"
ASSETS = ROOT / "runs/android/assets"
BASELINES = ("knn", "pixel_lr", "resnet_lr", "resnet", "field_resnet", "whole", "peak")
APP = "android_context"


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = p + z*z / (2*n)
    offset = z * math.sqrt((p*(1-p) + z*z / (4*n)) / n)
    return [max(0.0, (center-offset) / (1+z*z/n)), min(1.0, (center+offset) / (1+z*z/n))]


def classify(rows, model):
    tn, fp, fn, tp = (sum(r["label"] == y and (r[model] > 0) == p for r in rows)
                      for y in (0, 1) for p in (0, 1))
    def ratio(num, den):
        return num/den if den else 0.0

    n = len(rows)
    f1 = (ratio(2*tn, 2*tn+fp+fn) + ratio(2*tp, 2*tp+fp+fn)) / 2
    return dict(n=n, correct=tp+tn, accuracy=(tp+tn)/n, wilson95=wilson(tp+tn, n),
                macro_f1=f1, symptom_recall=ratio(tp, tp+fn), healthy_recall=ratio(tn, tn+fp),
                tn=tn, fp=fp, fn=fn, tp=tp)


def paired(rows):
    results = {}
    for key in BASELINES:
        app_only = other_only = 0
        for r in rows:
            app_ok = (r[APP] > 0) == r["label"]
            other_ok = (r[key] > 0) == r["label"]
            app_only += int(app_ok and not other_ok)
            other_only += int(other_ok and not app_ok)
        n = app_only + other_only
        tail = sum(math.comb(n, i) for i in range(min(app_only, other_only)+1))
        results[key] = dict(app_only=app_only, other_only=other_only, exact_p=min(1., 2*tail/2**n))
    adjusted = 0.
    for i, row in enumerate(sorted(results.values(), key=lambda x: x["exact_p"])):
        adjusted = max(adjusted, min(1., (len(results)-i)*row["exact_p"]))
        row["holm_p"] = adjusted
    return results


def align(rows, scores, columns):
    if [r["image_id"] for r in scores] != [r["image_id"] for r in rows]:
        raise ValueError("Photos out of order or missing")
    aligned = []
    for row, values in zip(rows, scores):
        if set(values) != {"image_id", *columns}:
            raise ValueError("Unexpected model columns")
        margins = {k: float(values[k]) for k in columns}
        if not all(math.isfinite(v) for v in margins.values()):
            raise ValueError("Nonfinite score")
        aligned.append({**row, **margins})
    return aligned


def summarize(split, rows):
    columns = BASELINES + (APP,) if split == "validation" else (APP,)
    path = OUT / f"{split}_scores.csv"
    aligned = align(rows, read_csv(path), columns)
    threshold = json.loads(LOCK.read_text())["app_retake_below_abs_margin"]
    direct = [r for r in aligned if abs(r[APP]) >= threshold]
    correct = sum((r[APP] > 0) == r["label"] for r in direct)
    results = dict(split=split, lock_sha256=sha256(LOCK), scores_sha256=sha256(path),
                   models={m: classify(aligned, m) for m in columns},
                   app_by_crop={c: classify([r for r in aligned if r["species"] == c], APP)
                                for c in CROPS},
                   app_direct=dict(threshold=threshold, n=len(direct), correct=correct,
                                   coverage=len(direct)/len(rows), retake=len(rows)-len(direct),
                                   accuracy=correct/len(direct) if direct else None))
    if split == "validation":
        results["paired_against_app"] = paired(aligned)
    else:
        results["validation_sha256"] = sha256(OUT / "validation.json")
    return results


def verify(split, rows):
    saved = json.loads((OUT / f"{split}.json").read_text())
    when = datetime.fromisoformat(saved.pop("scored_utc"))
    if saved != summarize(split, rows):
        raise ValueError("Score file or report changed for " + split)
    print(split, "verified")
    return when


def infer(rows):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    hashes = json.loads(PROTOCOL.read_text())["sha256"]
    for filename in ("leaf.onnx", "leaf.json"):
        check(ASSETS / filename, hashes["runs/android/assets/" + filename])
    config = json.loads((ASSETS / "leaf.json").read_text())
    if config["size"] != 448 or config["threshold"] != json.loads(LOCK.read_text())["app_retake_below_abs_margin"]:
        raise ValueError("Unexpected Android input or threshold")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(ASSETS / "leaf.onnx"), options, providers=["CPUExecutionProvider"])
    for row in rows:
        with Image.open(ROOT / row["relative_path"]) as src:
            im = ImageOps.exif_transpose(src).convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255
        x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        batch = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        raw, heat = session.run(None, {"photo": batch})
        if heat.shape != (1, 1, 32, 32) or not np.isfinite(heat).all() or not np.isfinite(raw.item()):
            raise ValueError("Invalid Android export output")
        yield float(raw.item())


def score(split, splits):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{split}_scores.csv"
    report = OUT / f"{split}.json"
    if path.exists() or report.exists():
        raise SystemExit("Scores already exist. Use verify to recompute without inference.")
    rows = splits[split]
    if split == "test":
        verify("validation", splits["validation"])
        columns = (APP,)
    else:
        rows = align(rows, read_csv(ROOT / "runs/independent/validation_baselines.csv"), BASELINES)
        columns = BASELINES + (APP,)
    check_photos(rows)
    predictions = list(infer(rows))
    if len(predictions) != len(rows):
        raise ValueError("Incomplete run")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", *columns], lineterminator="\n")
        writer.writeheader()
        for row, margin in zip(rows, predictions):
            writer.writerow({k: margin if k == APP else row[k] for k in writer.fieldnames})
    result = summarize(split, rows)
    result["scored_utc"] = datetime.now(timezone.utc).isoformat()
    with report.open("x", encoding="utf-8") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
        dest.write("\n")
    for model, m in result["models"].items():
        print(model, m["correct"], "/", m["n"], "accuracy", round(m["accuracy"], 4),
              "macro F1", round(m["macro_f1"], 4), "FP", m["fp"], "FN", m["fn"])
    print("Direct answers", result["app_direct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", *SPLITS])
    args = parser.parse_args()
    splits = load_splits()
    if args.command == "verify":
        dates = [json.loads(p.read_text())[k] for p, k in
                 [(PROTOCOL, "created_utc"), (LOCK, "locked_utc")]]
        events = list(map(datetime.fromisoformat, dates)) + [verify(s, splits[s]) for s in SPLITS]
        if not all(a < b for a, b in zip(events, events[1:])):
            raise ValueError("Inconsistent lock or scoring order")
    else:
        score(args.command, splits)
