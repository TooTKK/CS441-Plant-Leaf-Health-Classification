"""Run the locked whole-photo comparison on the separately frozen confirmation panel."""

import json
import math

import numpy as np
import torch

from prepare_field_development import ROOT, OUT, read_csv, sha256, write_csv
from research_field_transfer import CELLS, OLD, binary_net, make_loader, margins, paired, probability, stats


def wilson(correct, n):
    z = 1.95996398454
    p = correct / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / scale
    width = z * math.sqrt(p*(1-p)/n + z**2/(4*n*n)) / scale
    return [center - width, center + width]


def main():
    folder = OUT / "confirmation"
    selection = json.loads((OUT / "selection_lock.json").read_text())
    panel = json.loads((folder / "manifest_lock.json").read_text())
    path = ROOT / "metadata/field_confirmation_v1.csv"
    if (panel["selection_lock_sha256"] != sha256(OUT / "selection_lock.json") or
            panel["protocol_sha256"] != sha256(folder / "protocol.json") or
            panel["manifest_sha256"] != sha256(path) or
            selection["selected_weights_sha256"] != sha256(OUT / "selected.pt")):
        raise ValueError("Model, protocol or panel differs from its freeze record")
    if sha256(OLD) != json.loads((OUT / "protocol.json").read_text())["original_checkpoint_sha256"]:
        raise ValueError("Original full-frame model differs from the specified comparator")
    rows = [dict(r, label=int(r["label"])) for r in read_csv(path)]
    if len(rows) != len({r["observer"].casefold() for r in rows}) or any(
            sha256(ROOT / r["relative_path"]) != r["sha256"] for r in rows):
        raise ValueError("Photo bytes or unique observers differ from the panel specification")
    torch.set_num_threads(4)
    device = torch.device("cpu")
    loader = make_loader([(r, None) for r in rows], False, device)
    old = margins(binary_net(OLD, device), loader, device)
    new = margins(binary_net(OUT / "selected.pt", device), loader, device)
    cut = selection["margin_threshold"]
    summary = {"manifest_sha256": panel["manifest_sha256"], "selected_model": selection["selected"],
               "checkpoint_sha256": selection["selected_weights_sha256"],
               "original_full": stats(rows, old, 0.0), "locked_full": stats(rows, new, cut),
               "paired": paired(rows, old > 0, new > cut)}
    for k in ("original_full", "locked_full"):
        result = summary[k]
        result["wilson_95_reference_interval"] = wilson(result["correct"], result["n"])
    # Keep the six prespecified strata and paired predictions together when resampling.
    rng = np.random.RandomState(44173)
    truth = np.array([r["label"] for r in rows])
    difference = ((new > cut) == truth).astype(int) - ((old > 0) == truth).astype(int)
    reps = np.zeros(20000)
    for species, label in CELLS:
        ds = difference[[r["species"] == species and r["label"] == label for r in rows]]
        reps += rng.choice(ds, size=(len(reps), len(ds)), replace=True).mean(1) / len(CELLS)
    summary["paired_accuracy_gain"] = float(difference.mean())
    summary["paired_stratified_bootstrap_95"] = np.percentile(reps, [2.5, 97.5]).tolist()
    summary["uncertainty_note"] = "Intervals describe sampling variability within this small, deliberately balanced panel. Source and visual-label biases are outside their scope."
    preds = [{"image_id":r["image_id"], "species":r["species"], "true_label":r["label"],
              "source_page_url":r["source_page_url"], "baseline_p_diseased":float(probability(a)),
              "baseline_prediction":int(a > 0), "locked_p_diseased":float(probability(b)),
              "locked_prediction":int(b > cut)} for r,a,b in zip(rows,old,new)]
    write_csv(folder / "confirmation_predictions.csv", preds)
    (folder / "confirmation_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
