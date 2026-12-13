"""Evaluate the locked spot probe on the separate apple and grape genus transfer check."""
import argparse
import json
import math

import numpy as np
import torch

from evaluate_field_confirmation import wilson
from fit_spot_review import OUT, RUN, ROOT, contains, parse, read_csv, save_json, sha256, write_csv
from predict_photo_health import PhotoHealth

MANIFEST = ROOT / "metadata/spot_genus_check.csv"
LOCK = ROOT / "metadata/spot_genus_check_lock.json"


def validated_panel():
    lock = json.loads(LOCK.read_text())
    rule = OUT / "fusion_lock.json"
    frozen = json.loads(rule.read_text())
    if (sha256(MANIFEST) != lock["manifest_sha256"] or sha256(rule) != lock["selection_lock"]
            or frozen["fusion"] != "plus_peak" or sha256(OUT / "model.json") != frozen["selection_files"]["model.json"]
            or sha256(OUT / "photo_health.ts") != lock["model_sha256"]
            or sha256(RUN / "photo_health.ts") != lock["original_model_sha256"]):
        raise ValueError("Check, selected rule, or model changed after freeze")
    rows = [dict(r, label=int(r["label"])) for r in read_csv(MANIFEST)]
    if any(len({r[key].casefold() for r in rows}) != lock["n"]
           for key in ("image_id", "observation_id", "sha256", "observer")):
        raise ValueError("Repeated or missing image, observation, or contributor")
    for r in rows:
        if sha256(ROOT / r["relative_path"]) != r["sha256"]:
            raise ValueError("Image bytes changed for " + r["image_id"])
        boxes = parse(r["boxes_xyxy"])
        if bool(boxes) != bool(r["label"]) or not all(0 <= a < c <= 1 and 0 <= b < d <= 1 for a,b,c,d in boxes):
            raise ValueError("Unexpected target boxes")
    return rows, lock


def paired_p(fixed, broken):
    n = fixed + broken
    return min(1., 2 * sum(math.comb(n, j) for j in range(min(fixed, broken) + 1)) / 2**n)


def summarize(records):
    results = {}
    truth = np.array([r["label"] for r in records])
    yes = truth == 1
    n = len(records)
    for key in ("global_only", "plus_peak"):
        pred = np.array([r[key] > 0 for r in records])
        keep = np.array([not r[key + "_review"] for r in records])
        correct = int((pred == truth).sum())
        results[key] = dict(n=n, correct=correct, accuracy=correct/n, wilson95=wilson(correct, n),
                            missed=int((yes & ~pred).sum()), false_alarm=int((~yes & pred).sum()),
                            direct=int(keep.sum()), direct_correct=int((keep & (pred == truth)).sum()))
    changed = [r for r in records if (r["global_only"] > 0) != (r["plus_peak"] > 0)]
    fixed = sum((r["plus_peak"] > 0) == r["label"] for r in changed)
    broken = len(changed) - fixed
    results.update(fixed=fixed, broken=broken, mcnemar_p=paired_p(fixed, broken))
    pos = [r for r in records if r["label"]]
    results.update(marked_healthy=sum(r["shown"] for r in records if not r["label"]), healthy=n-len(pos))
    for name, subset in [("all", pos), ("compact", [r for r in pos if r["area"] <= .10]),
                         ("larger", [r for r in pos if r["area"] > .10])]:
        if not subset:
            continue
        results[name] = dict(n=len(subset), hit=sum(r["hit"] for r in subset),
                             center=sum(r["center"] for r in subset),
                             uniform=float(np.mean([r["area"] for r in subset])),
                             marked=sum(r["shown"] for r in subset),
                             marked_hit=sum(r["shown"] and r["hit"] for r in subset),
                             global_detected=sum(r["global_only"] > 0 for r in subset),
                             fused_detected=sum(r["plus_peak"] > 0 for r in subset))
    return results


@torch.inference_mode()
def evaluate(rows, lock, device):
    baseline = PhotoHealth(RUN, device)
    fused = PhotoHealth(OUT, device, fusion=True)
    if (fused.review_below != lock["fusion_review_below"] or
            baseline.review_below != lock["global_review_below"]):
        raise ValueError("Unexpected threshold")
    records, heatmaps = [], []
    for start in range(0, len(rows), 4):
        chunk = rows[start:start+4]
        x = torch.stack([baseline.prepare(ROOT / r["relative_path"]) for r in chunk]).to(device)
        original = baseline.model(x)
        mg, maps = fused.model(x)
        torch.testing.assert_close(mg, original, rtol=1e-4, atol=2e-5)
        heat = maps[:, 0].cpu()
        heatmaps.extend(heat.numpy())
        for r, base, cand, z in zip(chunk, baseline.decode(original), fused.decode(mg, heat), heat):
            h, w = z.shape
            j, i = divmod(z.argmax().item(), w)
            p = ((i+.5) / w, (j+.5) / h)
            boxes = parse(r["boxes_xyxy"])
            area = float(np.mean([contains(((a+.5)/w, (b+.5)/h), boxes) for a in range(w) for b in range(h)]))
            records.append(dict(image_id=r["image_id"], species=r["species"], label=r["label"],
                                global_only=base["margin"], plus_peak=cand["margin"],
                                global_only_review=base["suggest_retake"], plus_peak_review=cand["suggest_retake"],
                                peak_x=p[0], peak_y=p[1], peak=z.max().item(),
                                shown=fused.focus(base["margin"], z) is not None,
                                hit=contains(p, boxes) if boxes else "", center=contains((.5, .5), boxes) if boxes else "",
                                area=area, relative_path=r["relative_path"], source=r["source_page_url"]))
    write_csv(OUT / "genus_scores.csv", records)
    np.savez_compressed(OUT / "genus_maps.npz", heat=np.stack(heatmaps))
    result = {"overall": summarize(records), "freeze_sha256": sha256(LOCK)}
    for species in ("Apple", "Grape"):
        result[species] = summarize([r for r in records if r["species"] == species])
    save_json(OUT / "genus_results.json", result)
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    records, config = validated_panel()
    print("Verified", len(records), "observations")
    if not args.verify_only:
        evaluate(records, config, args.device)
