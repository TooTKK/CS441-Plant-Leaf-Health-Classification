"""Select and freeze a single-pass leaf classifier without accessing any evaluation panels."""
import argparse
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from detail_features import DetailFeatures, OUT, SPOT, SPOT_LOCK, VIEWS, prior
from fit_photo_health import fit_weights, linear_head, selection_metrics
from fit_spot_review import ROOT, development, read_csv, save_json, sha256, write_csv

# The first three descriptors match the original whole-frame classifier.
HEADS = {"augmentation": [0, 1, 2], "focus": [0, 1, 2, 3], "tight": [0, 1, 2, 4],
         "context": [0, 1, 2, 3, 5], "tight_context": [0, 1, 2, 4, 6]}
VIEWS_WEIGHT = np.array([.5, .125, .125, .125, .125])
PROTOCOL = dict(
    prior=SPOT_LOCK, views=VIEWS, view_weights=VIEWS_WEIGHT.tolist(), heads=HEADS,
    training="One original and one augmented view per fit photo, same total source and class weights. "
             "Use the existing regularized linear fit and a +0.5 global intercept shift.",
    compare="First compare all trained heads and 50/50 blends with the original at the old peak weight 0.5. "
            "After inspecting only development results, also check 0.25 and 0 for attention heads "
            "to avoid counting the same location twice. Preserve the prior binary intercept. "
            "We explored +/-0.25 offsets on development but did not use them.",
    select="Require at least the previous clean correct count, no more clean misses and no more "
           "clean wrong direct answers than the old model. Maximize weighted development objective over five conditions, "
           "breaking ties by weighted mean AUROC. The original is eligible.",
    retake="Retain the 20th percentile of absolute clean selection margins. A second clear view "
           "can resolve the first. Also test agreement when both are below the cutoff, both point "
           "the same way and their absolute margins sum to >= 1.5 times the cutoff.",
    verify="Compare frozen models on 180 PlantDoc audit photos, 332 earlier cases, 36 separate article "
           "controls and cases, and 147 real paired observations. No refit on these results.")


def cache(split, view, rows):
    path = OUT / f"{split}_{view}.npz"
    with np.load(path, allow_pickle=False) as f:
        if (f["code"].item() != sha256(ROOT / "scripts/detail_features.py")
                or f["lock"].item() != SPOT_LOCK
                or list(f["keys"]) != [r["sha256"] for r in rows]):
            raise ValueError("Stale cache " + path.name)
        return f["features"], f["whole"], f["peak"]


def measure(rows, scores):
    y = np.array([r["label"] for r in rows])
    cut = float(np.quantile(np.abs(scores[0]), .2))
    detail = {}
    for view, s in zip(VIEWS, scores):
        m = selection_metrics(rows, s, 0)
        wrong = (s > 0) != y
        direct = abs(s) >= cut
        detail[view] = dict(correct=int((~wrong).sum()), missed=int((wrong & (y == 1)).sum()),
                            false_alarms=int((wrong & (y == 0)).sum()), direct=int(direct.sum()),
                            direct_wrong=int((wrong & direct).sum()),
                            flips=int(((scores[0] > 0) != (s > 0)).sum()),
                            objective=m["objective"], auc=m["mean_auroc"])
    avg = {k: float(VIEWS_WEIGHT @ [d[k] for d in detail.values()]) for k in ("objective", "auc")}
    return dict(views=detail, review_below=cut, **avg)


def select():
    if (OUT / "selection_lock.json").exists():
        raise FileExistsError("A model is already frozen. Preserve this run and fit in a fresh directory.")
    config = prior()
    save_json(OUT / "protocol.json", PROTOCOL)
    rows = development()
    train = [r for r in rows if r["split"] == "fit"]
    select = [r for r in rows if r["split"] == "select"]
    x = np.concatenate([cache("fit", v, train)[0] for v in ("original", "augment")])
    y = np.tile([r["label"] for r in train], 2)
    weights = np.tile(fit_weights(train, "all_sources") / 2, 2)
    val, whole, peak = [np.stack(t) for t in zip(*(cache("select", v, select) for v in VIEWS))]
    correction = .5 * (peak - config["spot_probe"]["midpoint"])
    old = whole + correction
    saved = {r["image_id"]: float(r["plus_peak"]) for r in read_csv(SPOT / "select_scores.csv")}
    reference = np.array([saved[r["sha256"]] for r in select])
    # The original TorchScript run used batches of six. Require matching calls and
    # review flags as well as small score deltas on the eager feature cache.
    np.testing.assert_allclose(old[0], reference, atol=.01, rtol=0.)
    np.testing.assert_array_equal(old[0] > 0, reference > 0)
    prior_cut = json.loads((SPOT / "fusion.json").read_text())["review_below"]
    np.testing.assert_array_equal(abs(old[0]) < prior_cut, abs(reference) < prior_cut)
    board = {"original": measure(select, old)}
    scores = {"original": old}
    midpoint = config["spot_probe"]["midpoint"]
    params = {"original": (np.zeros(x.shape[1:]), 0., 0., .5)}
    with threadpool_limits(limits=4):
        for name, blocks in HEADS.items():
            coef, intercept = linear_head(x, y, weights, blocks)
            for weight in (.5, 1.):
                stem = name + ("_blend" if weight == .5 else "")
                branch = (val * coef).sum((2, 3)) + intercept + .5
                for scale in ([.5] if name == "augmentation" else [.5, .25, 0.]):
                    key = stem + {0.: "_no_peak", .25: "_half_peak", .5: ""}[scale]
                    scores[key] = (1-weight) * whole + weight * branch + scale * (peak - midpoint)
                    params[key] = (coef, intercept + .5, weight, scale)
                    board[key] = measure(select, scores[key])
    base = board["original"]["views"]["original"]
    for name, result in board.items():
        clean = result["views"]["original"]
        result["eligible"] = (clean["correct"] >= base["correct"] and clean["missed"] <= base["missed"]
                              and clean["direct_wrong"] <= base["direct_wrong"])
        print(name, "clean", clean["correct"], "missed", clean["missed"], "by view",
              [v["correct"] for v in result["views"].values()], "objective", round(result["objective"], 6),
              "AUROC", round(result["auc"], 6), result["eligible"], flush=True)
    choice = max((k for k in board if board[k]["eligible"]),
                 key=lambda k: (board[k]["objective"], board[k]["auc"]))
    save_json(OUT / "selection.json", board)
    write_csv(OUT / "selection_scores.csv", [
        dict(key=r["sha256"], source=r["source"], label=r["label"], view=v,
             **{name: float(value[j, i]) for name, value in scores.items()})
        for j, v in enumerate(VIEWS) for i, r in enumerate(select)])
    coef, bias, weight, scale = params[choice]
    np.savez(OUT / "head.npz", coef=coef, bias=bias, weight=weight, scale=scale, midpoint=midpoint)
    print("Selected", choice, flush=True)
    return choice


class Screen(nn.Module):
    def __init__(self, features, coef, bias, weight, scale, midpoint):
        super().__init__()
        self.features = features
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32))
        self.weight = float(weight)
        self.scale = float(scale)
        self.midpoint = float(midpoint)

    def forward(self, x):
        descriptors, whole, heat = self.features(x)
        context = (descriptors * self.coef).sum((1, 2)) + self.bias
        score = (1 - self.weight) * whole + self.weight * context
        if self.scale:
            score = score + self.scale * (heat.flatten(1).max(1).values - self.midpoint)
        return score, heat


def export(choice):
    with np.load(OUT / "head.npz") as params:
        model = Screen(DetailFeatures(), **dict(params)).eval().requires_grad_(False)
    config = prior()
    torch.manual_seed(441)
    x = torch.randn(1, 3, config["image_size"], config["image_size"])
    with torch.no_grad():
        traced = torch.jit.trace(model, x, check_trace=False)
        pair = torch.cat((x, x.flip(-1)))
        torch.testing.assert_close(traced(pair), model(pair))
        traced.save(str(OUT / "photo_health.ts"))
    result = json.loads((OUT / "selection.json").read_text())[choice]
    config.update(parent_sha256=config["model_sha256"], model_sha256=sha256(OUT / "photo_health.ts"),
                  detail_head=choice, review_below=result["review_below"], peak_weight=model.scale,
                  decision="The model outputs the final signed margin. Positive means visible disease.")
    save_json(OUT / "model.json", config)
    locked = [OUT / name for name in ("protocol.json", "head.npz", "selection.json", "selection_scores.csv",
                                      "model.json", "photo_health.ts")]
    locked.extend(ROOT / "scripts" / (stem + ".py") for stem in
                  ("fit_detail_review", "detail_features", "predict_photo_health", "joint_retake"))
    save_json(OUT / "selection_lock.json", dict(choice=choice, prior=SPOT_LOCK,
              files={str(f.relative_to(ROOT)): sha256(f) for f in locked}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    selected = select()
    if not args.select_only:
        export(selected)
