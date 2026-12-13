"""Compare frozen pipelines on the same observations with exact paired tests."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from evaluate_field_confirmation import wilson
from predict_photo_health import PhotoHealth
from prepare_field_development import ROOT, read_csv, sha256, write_csv
from research_field_transfer import binary_net, make_loader, margins, save_json

RUN = ROOT / "runs"
OUT = RUN / "detail_review"
MODELS = ("resnet", "field_resnet", "whole", "spot", "detail")


def inventory(all_cases):
    v1 = read_csv(ROOT / "metadata/final_evaluation.csv")
    if sha256(ROOT / "metadata/final_evaluation.csv") != json.loads(
            (RUN / "resnet18/final_evaluation/metrics.json").read_text())["manifest_sha256"]:
        raise ValueError("Original v1 manifest changed")
    if all_cases:
        rows = [r for r in read_csv(OUT / "photos.csv") if r["panel"] not in ("audit", "second")]
        if sha256(OUT / "photos.csv") != json.loads((OUT / "recheck.json").read_text())["photos"]:
            raise ValueError("Unexpected archived scores")
    else:
        rows = [dict(r, panel="final_evaluation") for r in v1]
    if len(rows) != (368 if all_cases else 48) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct first pictures")
    frozen = {r["image_id"]: (r["label"], r["sha256"]) for r in v1}
    if frozen != {r["image_id"]: (r["label"], r["sha256"]) for r in rows if r["panel"] == "final_evaluation"}:
        raise ValueError("v1 changed")
    for r in rows:
        if sha256(ROOT / r["relative_path"]) != r["sha256"]:
            raise ValueError("Image changed " + r["image_id"])
    return [dict(r, label=int(r["label"])) for r in rows]


@torch.inference_mode()
def infer(rows, device):
    scores = {}
    for name, file, config, key in [
        ("resnet", "resnet18/best.pt", "resnet18/final_evaluation/metrics.json", "checkpoint_sha256"),
        ("field_resnet", "field_transfer/selected.pt", "field_transfer/selection_lock.json", "selected_weights_sha256")]:
        if sha256(RUN / file) != json.loads((RUN / config).read_text())[key]:
            raise ValueError("Checkpoint changed " + name)
        dev = torch.device(device)
        model = binary_net(RUN / file, dev)
        scores[name] = margins(model, make_loader([(r, None) for r in rows], False, dev), dev)
        del model
    for name, folder in (("spot", RUN / "spot_review"), ("detail", OUT)):
        screen = PhotoHealth(folder, device, fusion=name == "spot")
        values, whole = [], []
        for i in range(0, len(rows), 6):
            x = torch.stack([screen.prepare(ROOT / r["relative_path"]) for r in rows[i:i+6]])
            logits, heat = screen.model(x.to(device))
            whole.extend(logits.cpu().tolist())
            values.extend(p["margin"] for p in screen.decode(logits, heat[:, 0].cpu()))
        if name == "spot":
            scores["whole"] = whole
        scores[name] = values
        print(name, len(values), "scored", flush=True)
        del screen
    result = []
    for i, r in enumerate(rows):
        if "after" in r:
            for k, previous in [("detail", "after"), ("spot", "before")]:
                if (scores[k][i] > 0) != (float(r[previous]) > 0):
                    raise ValueError("Prediction drift for " + r["image_id"])
        result.append(dict(panel=r["panel"], image_id=r["image_id"], species=r["species"], label=r["label"],
                           **{name: float(scores[name][i]) for name in MODELS}))
    return result


def compare(rows):
    y = np.array([int(r["label"]) for r in rows])
    table, correct = {}, {}
    for m in MODELS:
        margins_ = np.array([float(r[m]) for r in rows])
        if not np.isfinite(margins_).all():
            raise ValueError("Nonfinite prediction")
        pred = margins_ > 0
        correct[m] = pred == y
        n = int(correct[m].sum())
        table[m] = dict(correct=n, accuracy=n / len(y), wilson95=wilson(n, len(y)),
                        macro_f1=float(f1_score(y, pred, average="macro")),
                        missed=int(((y == 1) & ~pred).sum()), false_alarms=int(((y == 0) & pred).sum()))
    pairs = []
    for a, b in itertools.combinations(MODELS, 2):
        wins = int((~correct[a] & correct[b]).sum())
        losses = int((correct[a] & ~correct[b]).sum())
        p = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
        pairs.append(dict(a=a, b=b, b_fixes=wins, b_loses=losses, p=float(p)))
    # Holm adjustment across all ten comparisons within each named group.
    adj = 0.
    for i, row in enumerate(sorted(pairs, key=lambda v: v["p"])):
        adj = max(adj, min(1., row["p"] * (len(pairs)-i)))
        row["holm_p"] = adj
    return dict(n=len(y), models=table, paired_exact_mcnemar=pairs)


def main(args):
    torch.set_num_threads(4)
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    if args.from_scores:
        results = read_csv(args.from_scores)
        if len(results) not in (48, 368) or len({r["image_id"] for r in results}) != len(results):
            raise ValueError("Unexpected score file")
    else:
        results = infer(inventory(args.all_cases), args.device)
        write_csv(dest / ("all_scores.csv" if args.all_cases else "v1_scores.csv"), results)
    groups = {"v1": [r for r in results if r["panel"] == "final_evaluation"]}
    if len(results) == 368:
        groups["prior332"] = [r for r in results if r["panel"] != "tomato_crosscheck"]
        groups["article_check"] = [r for r in results if r["panel"] == "tomato_crosscheck"]
        groups["retrospective368"] = results
    tests = {}
    for key, rows in groups.items():
        test = compare(rows)
        print(key, {k:r["correct"] for k,r in test["models"].items()})
        tests[key] = test
    save_json(dest / ("comparisons.json" if len(results) == 368 else "v1_comparisons.json"), tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=OUT / "comparison")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-cases", action="store_true", help="Requires all local recheck photos")
    mode.add_argument("--from-scores", type=Path, help="Repeat the statistics on saved signed margins")
    main(parser.parse_args())
