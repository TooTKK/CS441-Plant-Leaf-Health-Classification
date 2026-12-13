"""Lock a local fusion rule on the selection split, then recheck archived photo panels."""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluate_field_confirmation import wilson
from fit_photo_health import selection_metrics
from fit_spot_review import (OUT, POINTS, TARGETS, ROOT, RUN, contains, development,
                             inputs, localization, read_csv, save_json, sha256,
                             targets_for, write_csv)
from predict_photo_health import PhotoHealth

LOCK = OUT / "fusion_lock.json"
PANELS = {
    "commons": ("web_photo_check", ROOT / "runs/web_photo_check/web_predictions.csv"),
    "confirmation": ("photo_health_confirmation", RUN / "confirmation_predictions.csv"),
    "first_views": ("paired_photos", ROOT / "runs/paired_photos/predictions.csv"),
    "older48": ("final_evaluation", RUN / "historical48_predictions.csv"),
    "older36": ("field_confirmation_v1", RUN / "historical36_predictions.csv"),
}


def crop(point):
    # The returned window always has exactly half the width and height before rounding.
    x, y = [min(.5, max(0., a - .25)) for a in point]
    return (x, y, x + .5, y + .5)


def stats(labels, scores, baseline):
    pred = scores > 0
    correct = pred == labels
    was_correct = (baseline > 0) == labels
    total = len(labels)
    count = int(correct.sum())
    return dict(correct=count, n=total, accuracy=count / total, wilson95=wilson(count, total),
                auroc=float(roc_auc_score(labels, scores)), missed=int(((labels == 1) & ~pred).sum()),
                false_alarm=int(((labels == 0) & pred).sum()),
                fixed=int((correct & ~was_correct).sum()), broken=int((was_correct & ~correct).sum()))


@torch.inference_mode()
def evaluate(panel, rows, model, reference):
    print("Processing", panel, len(rows), flush=True)
    truth = np.array([r["label"] for r in rows])
    scores, tokens = [], []
    for images, _ in inputs([(r, None) for r in rows], model.device):
        s, heat = model.model(images.to(model.device))
        scores.append(s.cpu())
        tokens.append(heat[:, 0].cpu())
    heat = torch.cat(tokens)
    full = torch.cat(scores).numpy()
    if not np.isfinite(full).all() or not torch.isfinite(heat).all():
        raise ValueError("Non-finite scores")
    if panel != "select":
        # Recompute the global branch, then check all old decisions and retake flags.
        np.testing.assert_array_equal(full > 0, reference > 0)
        np.testing.assert_array_equal(abs(full) < model.review_below, abs(reference) < model.review_below)
        np.testing.assert_allclose(full, reference, atol=0.001)
    h, w = heat.shape[1:]
    xy = [((i % w + .5) / w, (i // w + .5) / h) for i in heat.flatten(1).argmax(1).tolist()]
    peak = heat.flatten(1).max(1).values.numpy()
    displayed = np.array([model.focus(m, z) is not None for m, z in zip(full, heat)])
    # Crop the original file, preserving detail absent in the 448px global resize.
    crop_scores = {}
    for mode in ("roi", "center"):
        windows = [(r, crop(p if mode == "roi" else (.5, .5))) for r, p in zip(rows, xy)]
        crop_scores[mode] = torch.cat([model.model(x.to(model.device))[0].cpu()
                                      for x, _ in inputs(windows, model.device)]).numpy()
    local = peak - model.spot_probe["midpoint"]
    methods = dict(global_only=full, peak_only=local, **crop_scores,
                   plus_peak=full + .5 * local, plus_roi=full + .5 * crop_scores["roi"],
                   plus_center=full + .5 * crop_scores["center"])
    metrics = {key: stats(truth, s, full) for key, s in methods.items()}
    if panel == "select":
        for key, s in methods.items():
            metrics[key]["development"] = selection_metrics(rows, s, 0.)
    boxes = targets_for(panel)
    recs = []
    for j, (r, p) in enumerate(zip(rows, xy)):
        b = boxes.get(r["sha256"])
        recs.append(dict(image_id=r.get("image_id", r["sha256"]), species=r["species"],
                         label=r["label"], relative_path=r["relative_path"],
                         **{key: float(s[j]) for key, s in methods.items()},
                         review=abs(full[j]) < model.review_below, peak=float(peak[j]),
                         peak_x=p[0], peak_y=p[1], shown=bool(displayed[j]),
                         hit=contains(p, b) if b else "", source=r.get("source_page_url", "")))
    write_csv(OUT / (panel + "_scores.csv"), recs)
    np.savez_compressed(OUT / (panel + "_maps.npz"), heat=heat.numpy())
    result = dict(methods=metrics, healthy=int((truth == 0).sum()), diseased=int(truth.sum()),
                  marked_healthy=int(displayed[truth == 0].sum()),
                  marked_diseased=int(displayed[truth == 1].sum()),
                  max_global_delta=float(np.abs(full - reference).max()))
    if boxes:
        pointing = localization(rows, heat.numpy(), panel)
        shown = [r for r in recs if r["shown"] and r["hit"] != ""]
        pointing.update(shown_n=len(shown), shown_hits=sum(r["hit"] for r in shown))
        result["pointing"] = pointing
        print(pointing)
    for key, m in metrics.items():
        print(key, m["correct"], "missed", m["missed"], "false alarm", m["false_alarm"],
              "fixed/broken", m["fixed"], m["broken"], round(m.get("development", {}).get("objective", 0), 5))
    save_json(OUT / (panel + "_results.json"), result)
    return result


def hashes():
    return {f.name: sha256(f) for f in (POINTS, TARGETS, OUT / "model.json", OUT / "protocol.json",
            OUT / "probe_selection.json", OUT / "select_results.json", OUT / "select_scores.csv")}


def select(model):
    rows = [r for r in development() if r["split"] == "select"]
    reference = {r["relative_path"]: float(r["selected_margin"]) for r in read_csv(RUN / "selection_predictions.csv")}
    results = evaluate("select", rows, model, np.array([reference[r["relative_path"]] for r in rows]))
    metrics = results["methods"]

    def criterion(k):
        s = metrics[k]["development"]
        return s["objective"], s["mean_auroc"]

    choice = max(("plus_roi", "plus_peak"), key=criterion)
    lock = dict(fusion=choice, global_criterion=criterion("global_only"), local_criterion=criterion(choice),
                selection_files=hashes(), comparisons=list(PANELS), unit="one whole image per observation")
    save_json(LOCK, lock)
    if choice == "plus_peak":
        cutoff = np.quantile([abs(float(r[choice])) for r in read_csv(OUT / "select_scores.csv")], .20)
        save_json(OUT / "fusion.json", dict(model_sha256=sha256(OUT / "photo_health.ts"),
                                           fusion=choice, review_below=float(cutoff)))
    print("Frozen for retrospective checks", choice)


def recheck(model):
    lock = json.loads(LOCK.read_text())
    if hashes() != lock["selection_files"]:
        raise ValueError("Selection artifacts have changed")
    rows_seen = {r["sha256"] for r in development()}
    observations = set()
    board = {}
    for panel, (name, baseline) in PANELS.items():
        manifest = ROOT / "metadata" / (name + ".csv")
        records = read_csv(manifest)
        if panel == "first_views":
            records = [r for r in records if r["cohort"] == "fresh" and r["view"] == "1"]
            old = {r["image_1"]: float(r["margin_1"]) for r in read_csv(baseline) if r["cohort"] == "fresh"}
        else:
            old = {r["image_id"]: float(r["photo_health_margin"]) for r in read_csv(baseline)}
        if len(records) != len(old):
            raise ValueError("Different photo count on " + panel)
        rows = [dict(r, label=int(r["label"])) for r in records]
        for r in rows:
            obs = r.get("observation_id") or r["image_id"]
            if r["sha256"] in rows_seen or obs in observations:
                raise ValueError("Repeated photo or observation: " + obs)
            observations.add(obs)
            rows_seen.add(r["sha256"])
        result = evaluate(panel, rows, model, np.array([old[r["image_id"]] for r in rows]))
        board[panel] = dict(manifest=sha256(manifest), **result)
    save_json(OUT / "retrospective.json", dict(lock=sha256(LOCK), fusion=lock["fusion"], panels=board))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "recheck"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads((OUT / "protocol.json").read_text())
    if sha256(POINTS) != config["clicks"] or sha256(TARGETS) != config["boxes"]:
        raise ValueError("Annotation files changed after fitting")
    screen = PhotoHealth(OUT, args.device)
    (select if args.phase == "select" else recheck)(screen)
