"""Evaluate the frozen first-view and one-retake policies on real observation pairs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "metadata/paired_photos.csv"
LOCK = ROOT / "metadata/paired_photos_lock.json"
RUN = ROOT / "runs/photo_health"
OUTPUT = ROOT / "runs/paired_photos"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if sha(MANIFEST) != lock["manifest_sha256"]:
        raise ValueError("Pair manifest changed")
    with MANIFEST.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != lock["n_photos"] or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Unexpected number of distinct photographs")
    seen = set()
    groups = set()
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        group = (a["cohort"], a["observer"].casefold())
        if (a["view"], b["view"]) != ("1", "2") or group in groups or a["observation_id"] in seen:
            raise ValueError("Observation order or split changed")
        seen.add(a["observation_id"])
        groups.add(group)
        for key in ("cohort", "observer", "label", "observation_id", "species", "reference_taxon"):
            if a[key] != b[key]:
                raise ValueError("Inconsistent pair metadata")
        for r in (a, b):
            if sha(ROOT / r["relative_path"]) != r["sha256"]:
                raise ValueError("Photo changed: " + r["image_id"])
    return rows, lock


def decisions(first, second, cut):
    """The second image can resolve an initial referral only if it clears the same cutoff."""
    if not all(map(math.isfinite, (first, second, cut))) or cut <= 0:
        raise ValueError("Invalid margin or review cutoff")
    requested = abs(first) < cut
    resolved = requested and abs(second) >= cut
    direct = int(first > 0) if not requested else (int(second > 0) if resolved else None)
    return dict(first=int(first > 0), second=int(second > 0), retake=requested,
                resolved=resolved, direct=direct, average=int(first + second > 0),
                conditional=int((first + second if requested else first) > 0))


def total(rows, field):
    valid = [r for r in rows if r[field] is not None]
    correct = sum(r[field] == r["label"] for r in valid)
    return dict(correct=correct, wrong=len(valid)-correct, n=len(valid),
                accuracy=correct/len(valid) if valid else None)


def summary(rows):
    n = len(rows)
    before = [r for r in rows if not r["retake"]]
    extra = [r for r in rows if r["resolved"]]
    result = {key: total(rows, key) for key in ("first", "second", "conditional", "average", "direct")}
    result.update(n=n, initial_direct=total(before, "direct"), additional_direct=total(extra, "direct"),
                  requested=n-len(before), unresolved=n-len(before)-len(extra),
                  initial_coverage=len(before)/n, final_coverage=(len(before)+len(extra))/n,
                  fixed=sum(r["first"] != r["label"] == r["conditional"] for r in rows),
                  worsened=sum(r["first"] == r["label"] != r["conditional"] for r in rows))
    return result


def compare(rows, scores, cutoff):
    pairs = []
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        m1, m2 = scores[i:i+2]
        pairs.append(dict(cohort=a["cohort"], observation_id=a["observation_id"],
                          observer_status=a["observer_status"], species=a["species"],
                          label=int(a["label"]), reference_taxon=a["reference_taxon"],
                          source_page_url=a["source_page_url"], image_1=a["image_id"], image_2=b["image_id"],
                          margin_1=m1, margin_2=m2, **decisions(m1, m2, cutoff)))
    metrics = {}
    for cohort in ("fresh", "historical"):
        part = [p for p in pairs if p["cohort"] == cohort]
        if not part:
            continue
        result = summary(part)
        swapped = [dict(p, **decisions(p["margin_2"], p["margin_1"], cutoff)) for p in part]
        result["reverse_order"] = summary(swapped)
        for key in ["species", "label", "observer_status"]:
            result[key] = {str(v): summary([p for p in part if p[key] == v]) for v in sorted({p[key] for p in part})}
        metrics[cohort] = result
    return pairs, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    rows, lock = validate()
    print("Verified", len(rows), "photographs", flush=True)
    if args.verify_only:
        return
    import torch
    from predict_photo_health import PhotoHealth

    selection = RUN / "selection_lock.json"
    if sha(selection) != lock["protocol"]["selection_lock_sha256"]:
        raise ValueError("Model selection changed")
    if sha(RUN / "model.json") != json.loads(selection.read_text())["model_config_sha256"]:
        raise ValueError("Classifier config changed")
    torch.set_num_threads(4)
    screen = PhotoHealth(RUN, args.device)
    step = 4 if args.device == "cuda" else 2
    scores = []
    for i in range(0, len(rows), step):
        paths = [ROOT / r["relative_path"] for r in rows[i:i+step]]
        scores.extend(p["margin"] for p in screen.predict(paths))
        if len(scores) % 60 == 0:
            print(len(scores), "photos scored", flush=True)
    pairs, metrics = compare(rows, scores, screen.review_below)
    metrics.update(manifest_sha256=lock["manifest_sha256"], review_below=screen.review_below,
                   selection_lock_sha256=sha(selection), device=args.device)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / "predictions.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for name in ("fresh", "historical"):
        print(name, {k: v for k, v in metrics[name].items() if k not in (
            "reverse_order", "label", "observer_status", "species")})


if __name__ == "__main__":
    main()
