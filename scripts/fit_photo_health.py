"""Compare supervised heads on frozen DINOv2 features and lock one photo-level model."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn

from prepare_field_development import OUT as FIELD, read_csv, sha256, write_csv
from prepare_photo_health import RUN
from extract_photo_features import ENCODER, SIDE, WEIGHTS_SHA
from research_field_transfer import binary_net, make_loader, margins, save_json


# Each recipe assigns the same total training weight to healthy and diseased photos.
# Within each line's groups, weight crops equally. Auxiliary hosts are training cues.
RECIPES = {
    "original_sources": ({"PlantDoc": 0.75, "PlantVillage": 0.25},
                         {"PlantDoc": 0.75, "PlantVillage": 0.25}),
    "add_wild": ({"PlantDoc": 0.75, "PlantVillage": 0.25},
                 {"PlantDoc": 0.35, "PlantVillage": 0.15, "PlantWild": 0.35, "aux_powdery": 0.15}),
    "all_sources": ({"PlantDoc": 0.42, "PlantVillage": 0.18, "iNaturalist": 0.40},
                    {"PlantDoc": 0.28, "PlantVillage": 0.12, "PlantWild": 0.28,
                     "aux_powdery": 0.12, "iNaturalist": 0.20}),
}
POOLING = {"global": [3], "global_patch": [3, 4, 5], "two_depths": [0, 1, 2, 3, 4, 5]}
CUTOFFS = [0.0, -0.5, 0.5]


def group(r):
    if r["source"] == "PlantWild" and r["species"] == "Other":
        return "aux_powdery"
    return r["source"]


def fit_weights(rows, recipe):
    cells = defaultdict(list)
    for i, r in enumerate(rows):
        # The auxiliary observations may lack exact host ID. They share one
        # disease-positive pool with the other community observations.
        key = "all" if r["source"] == "iNaturalist" and r["label"] else r["species"]
        cells[r["label"], group(r), key].append(i)
    counts = Counter((label, source) for label, source, _ in cells)
    weights = np.zeros(len(rows))
    for (label, source, _), indices in cells.items():
        mass = RECIPES[recipe][label].get(source, 0)
        weights[indices] = 600 * mass / counts[label, source] / len(indices)
    for label in (0, 1):
        assert np.isclose(weights[[r["label"] == label for r in rows]].sum(), 600)
    return weights


def features(rows):
    return np.stack([np.load(RUN / "features" / (r["sha256"] + ".npy")) for r in rows])


def linear_head(x, labels, weights, blocks):
    keep = weights > 0
    active = x[keep][:, blocks].astype(np.float64)
    w = weights[keep]
    center = np.average(active, axis=0, weights=w)
    active -= center
    scale = np.sqrt(np.average(np.sum(active ** 2, axis=2), axis=0, weights=w) * len(blocks))
    active /= scale[:, None]
    model = LogisticRegression(C=3.0, max_iter=400, tol=1e-6)
    model.fit(active.reshape(len(w), -1), labels[keep], sample_weight=w)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError("The classifier did not converge")
    # Fold centering and per-block scaling into an ordinary affine layer.
    coef = np.zeros(x.shape[1:])
    coef[blocks] = model.coef_.reshape(len(blocks), -1) / scale[:, None]
    bias = model.intercept_[0] - (coef[blocks] * center).sum()
    return coef, float(bias)


def selection_metrics(rows, scores, threshold):
    # The PlantDoc split is highly imbalanced. The added natural-photo split
    # includes supplemental hosts, so compute binary recall there.
    results = {}
    for source in ("PlantDoc", "iNaturalist"):
        cells = defaultdict(list)
        truth, values = [], []
        for r, score in zip(rows, scores):
            if r["source"] != source:
                continue
            key = r["species"] if source == "PlantDoc" else "all"
            cells[key, r["label"]].append(int(score > threshold) == r["label"])
            truth.append(r["label"])
            values.append(score)
        assert len(cells) == (6 if source == "PlantDoc" else 2)
        healthy, diseased = [np.mean([np.mean(v) for (_, k), v in cells.items() if k == label])
                             for label in (0, 1)]
        results[source] = dict(healthy=float(healthy), diseased=float(diseased),
                               auroc=float(roc_auc_score(truth, values)),
                               correct=sum(int(sum(v)) for v in cells.values()), n=len(truth))
    recall = [float(np.mean([d[k] for d in results.values()])) for k in ("healthy", "diseased")]
    objective = 0.75 * np.mean(recall) + 0.25 * min(recall)
    return dict(objective=float(objective), mean_auroc=float(np.mean([d["auroc"] for d in results.values()])),
                mean_healthy=recall[0], mean_diseased=recall[1], **results)


class PhotoScreen(nn.Module):
    def __init__(self, encoder, coef, bias):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32))

    def forward(self, x):
        return (self.encoder(x) * self.coef).sum((1, 2)) + self.bias


def main():
    torch.set_num_threads(4)
    manifest = RUN / "development.csv"
    previous = FIELD / "selected.pt"
    if sha256(previous) != json.loads((FIELD / "selection_lock.json").read_text())["selected_weights_sha256"]:
        raise ValueError("Prior ResNet18 differs from its lock")
    protocol = {
        "manifest_sha256": sha256(manifest), "encoder_sha256": sha256(ENCODER),
        "dino_pretrain_sha256": WEIGHTS_SHA, "previous_sha256": sha256(previous),
        "recipes": RECIPES, "pooling": POOLING, "thresholds": CUTOFFS,
        "head": "LogisticRegression C=3 on block-scaled centered features. Weight 600 per binary class.",
        "selection": "Equal weight to PlantDoc mean over six crop-health cells and supplementary field binary balanced accuracy. Score = 75% average of the two class recalls plus 25% of the lower class recall. Ties favor higher mean AUROC, then smaller absolute cutoff and earlier recipe.",
        "advisory": "Flag the 20th percentile of absolute distance from the selected cutoff on all selection photos. Always report all-image performance.",
        "evaluation": "Separate project-designed photos after both model and assessment manifest are locked. Earlier panels are exploratory rechecks only.",
    }
    save_json(RUN / "protocol.json", protocol)
    all_rows = [dict(r, label=int(r["label"])) for r in read_csv(manifest)]
    train = [r for r in all_rows if r["split"] == "fit"]
    select = [r for r in all_rows if r["split"] == "select"]
    data, val = features(train), features(select)
    y = np.array([r["label"] for r in train])
    device = torch.device("cpu")
    old = margins(binary_net(previous, device), make_loader([(r, None) for r in select], False, device), device)
    baseline = selection_metrics(select, old, 0.0)
    board, heads = [], {}
    print("Previous ResNet", round(baseline["objective"], 4), flush=True)
    with threadpool_limits(limits=4):
        for recipe in RECIPES:
            w = fit_weights(train, recipe)
            for name, blocks in POOLING.items():
                key = recipe + "/" + name
                coef, bias = linear_head(data, y, w, blocks)
                scores = (val * coef).sum((1, 2)) + bias
                heads[key] = (coef, bias, scores)
                for cut in CUTOFFS:
                    metrics = selection_metrics(select, scores, cut)
                    board.append(dict(key=key, fit_images=int((w > 0).sum()), threshold=cut, **metrics))
                print(key, [round(b["objective"], 4) for b in board[-len(CUTOFFS):]], flush=True)
    best = max(board, key=lambda r: (r["objective"], r["mean_auroc"], -abs(r["threshold"])))
    coef, bias, scores = heads[best["key"]]
    cutoff = best["threshold"]
    threshold = float(np.quantile(np.abs(scores - cutoff), 0.20))
    encoder = torch.jit.load(str(ENCODER), map_location="cpu").eval()
    candidate = PhotoScreen(encoder, coef, bias-cutoff).eval().requires_grad_(False)
    example = torch.zeros((1, 3, SIDE, SIDE))
    with torch.no_grad():
        model = torch.jit.trace(candidate, example, check_trace=False)
        torch.testing.assert_close(candidate(example), model(example))
        model.save(str(RUN / "photo_health.ts"))
    write_csv(RUN / "selection_predictions.csv", [
        dict(relative_path=r["relative_path"], source=r["source"], label=r["label"],
             resnet_margin=float(a), selected_margin=float(b-cutoff))
        for r, a, b in zip(select, old, scores)])
    save_json(RUN / "comparison.json", {"resnet18": baseline, "dino_heads": board})
    config = {"model_sha256": sha256(RUN / "photo_health.ts"), "image_size": SIDE,
              "supported_crops": ["Apple", "Grape", "Tomato"], "review_below": threshold,
              "decision": "Positive centered margin means visible disease. Low absolute margins trigger a retake suggestion."}
    save_json(RUN / "model.json", config)
    lock = {"selected": best, "protocol_sha256": sha256(RUN / "protocol.json"),
            "comparison_sha256": sha256(RUN / "comparison.json"),
            "model_config_sha256": sha256(RUN / "model.json"), **config}
    save_json(RUN / "selection_lock.json", lock)
    print(json.dumps(lock, indent=2), flush=True)


if __name__ == "__main__":
    main()
