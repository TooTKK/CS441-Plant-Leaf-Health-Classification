"""Score the locked whole-frame model and prior field ResNet on the same photographs."""

import argparse
import json
import math
from collections import Counter

import numpy as np
import torch

from evaluate_field_confirmation import wilson
from predict_photo_health import PhotoHealth
from prepare_field_development import ROOT, OUT as FIELD, read_csv, sha256, write_csv
from prepare_photo_health import RUN
from research_field_transfer import binary_net, make_loader, margins, save_json, stats


def counts(truth, prediction, mask):
    correct = int((truth[mask] == prediction[mask]).sum())
    n = int(mask.sum())
    return {"correct": correct, "n": n, "accuracy": correct / n if n else None}


def comparison(rows, before, after, review_below):
    truth = np.array([r["label"] for r in rows])
    first, second = before > 0, after > 0
    accepted = np.abs(after) >= review_below
    results = {"previous": stats(rows, before, 0.0), "photo_health": stats(rows, after, 0.0)}
    for metric in results.values():
        metric["wilson95"] = wilson(metric["correct"], len(rows))
    improved = int(((first != truth) & (second == truth)).sum())
    harmed = int(((first == truth) & (second != truth)).sum())
    discordant = improved + harmed
    tail = sum(math.comb(discordant, i) for i in range(min(improved, harmed)+1))
    results["paired"] = {"corrected": improved, "new_errors": harmed,
                         "both_wrong": int(((first != truth) & (second != truth)).sum()),
                         "accuracy_difference": (improved - harmed) / len(rows),
                         "mcnemar_exact_two_sided": min(1.0, 2 * tail / 2**discordant)}
    results["retake"] = {"coverage": float(accepted.mean()), "answered": counts(truth, second, accepted),
                         "flagged": counts(truth, second, ~accepted),
                         "answered_healthy": counts(truth, second, accepted & (truth == 0)),
                         "answered_diseased": counts(truth, second, accepted & (truth == 1))}
    for field in ("framing", "species", "reference_taxon", "scene"):
        if field not in rows[0]:
            continue
        values = np.array([r[field] for r in rows])
        results[field] = {name: {"previous": counts(truth, first, values == name),
                                 "photo_health": counts(truth, second, values == name)}
                          for name in sorted(set(values))}
    return results


def evaluate(name, path, previous, screen, device, output_dir=RUN):
    rows = [dict(r, label=int(r["label"])) for r in read_csv(path)]
    if name == "plantdoc_audit":
        rows = [r for r in rows if r["split"] == "audit"]
    if name == "confirmation":
        unique = {r["observer"].casefold() for r in rows}
        seen = {r["observer"].casefold() for r in read_csv(RUN / "development.csv")}
        for older in ("final_evaluation", "field_confirmation_v1"):
            seen.update(r["observer"].casefold() for r in read_csv(ROOT / "metadata" / (older + ".csv")))
        if len(unique) != len(rows) or unique & seen:
            raise ValueError("Photographer identities overlap")
        cells = Counter((r["species"], r["label"]) for r in rows)
        if len(cells) != 6 or any(cells[k, 0] != cells[k, 1] for k in ("Apple", "Grape", "Tomato")):
            raise ValueError("Expected balanced classes within crop")
    paths = [ROOT / r["relative_path"] for r in rows]
    if any(sha256(p) != r["sha256"] for p, r in zip(paths, rows)):
        raise ValueError("Image bytes differ from manifest")
    before = margins(previous, make_loader([(r, None) for r in rows], False, device), device)
    predictions = []
    batch = 4 if device.type == "cuda" else 2
    for i in range(0, len(paths), batch):
        predictions.extend(screen.predict(paths[i:i+batch]))
    after = np.array([p["margin"] for p in predictions])
    scores = comparison(rows, before, after, screen.review_below)
    scores["input_sha256"] = sha256(path)
    scores["selection_lock_sha256"] = sha256(RUN / "selection_lock.json")
    scores["device"] = str(device)
    output = []
    for row, base, result in zip(rows, before, predictions):
        output.append(dict(image_id=row.get("image_id", row["sha256"]), species=row["species"],
                           label=row["label"], taxon=row.get("reference_taxon", row.get("community_taxon", "")),
                           framing=row.get("framing", ""), previous_pred=int(base > 0),
                           photo_health_pred=int(result["margin"] > 0), suggest_retake=result["suggest_retake"],
                           previous_margin=float(base), photo_health_margin=result["margin"],
                           source_url=row.get("source_page_url", ""), relative_path=row["relative_path"]))
    if "scene" in rows[0]:
        for record, row in zip(output, rows):
            record.update(scene=row["scene"], visible_evidence=row["visible_evidence"])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / (name + "_predictions.csv"), output)
    save_json(output_dir / (name + "_results.json"), scores)
    print(name, "n", len(rows), "old", scores["previous"]["correct"], "new",
          scores["photo_health"]["correct"], "confusion", scores["photo_health"]["confusion_healthy_diseased"],
          "answered", scores["retake"]["answered"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--include-history", action="store_true")
    args = parser.parse_args()
    panel = ROOT / "metadata/photo_health_confirmation.csv"
    lock = json.loads((RUN / "selection_lock.json").read_text())
    protocol = json.loads((RUN / "protocol.json").read_text())
    frozen = json.loads((RUN / "collection/manifest_lock.json").read_text())
    checks = [(RUN / "selection_lock.json", frozen["selection_lock_sha256"]),
              (RUN / "collection/protocol.json", frozen["protocol_sha256"]),
              (panel, frozen["manifest_sha256"]), (RUN / "model.json", lock["model_config_sha256"]),
              (RUN / "protocol.json", lock["protocol_sha256"]),
              (RUN / "development.csv", protocol["manifest_sha256"]),
              (FIELD / "selected.pt", protocol["previous_sha256"])]
    for filename, digest in checks:
        if sha256(filename) != digest:
            raise ValueError(f"Frozen file changed: {filename}")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    screen = PhotoHealth(RUN, args.device)
    previous = binary_net(FIELD / "selected.pt", device)
    evaluate("confirmation", panel, previous, screen, device)
    if args.include_history:
        evaluate("historical48", ROOT / "metadata/final_evaluation.csv", previous, screen, device)
        evaluate("historical36", ROOT / "metadata/field_confirmation_v1.csv", previous, screen, device)
        evaluate("plantdoc_audit", RUN / "development.csv", previous, screen, device)


if __name__ == "__main__":
    main()
