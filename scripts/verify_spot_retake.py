"""Backtest the optional second view with the fixed fusion cutoff on 52 historical pairs."""
import argparse
import json

import torch

from fit_spot_review import ROOT, OUT, read_csv, sha256, write_csv, save_json
from predict_photo_health import PhotoHealth


def main(device):
    file = ROOT / "metadata/paired_photos.csv"
    selected = [r for r in read_csv(file) if r["cohort"] == "fresh"]
    assert len(selected) == 104
    by_id = {}
    for r in selected:
        assert sha256(ROOT / r["relative_path"]) == r["sha256"]
        by_id.setdefault(r["observation_id"], {})[r["view"]] = r
    assert len(by_id) == 52
    models = [PhotoHealth(OUT, device, fusion=fusion) for fusion in [False, True]]
    all_results = {}
    for name, model in zip(["global_only", "plus_peak"], models):
        predictions = []
        for i in range(0, len(selected), 4):
            predictions.extend(model.predict([ROOT / r["relative_path"] for r in selected[i:i+4]]))
        preds = dict(zip((r["image_id"] for r in selected), predictions))
        out = []
        for obs, pair in by_id.items():
            assert pair["1"]["label"] == pair["2"]["label"]
            a, b = (preds[pair[key]["image_id"]] for key in ["1", "2"])
            label = int(pair["1"]["label"])
            use = b if a["suggest_retake"] else a
            direct = not use["suggest_retake"]
            out.append(dict(observation_id=obs, label=label, first=pair["1"]["image_id"], second=pair["2"]["image_id"],
                            first_margin=a["margin"], second_margin=b["margin"],
                            first_point=bool(a["focus"]), second_point=bool(b["focus"]),
                            first_correct=(a["margin"] > 0) == label, retake=a["suggest_retake"],
                            direct=direct, direct_correct=direct and (use["margin"] > 0) == label))
        write_csv(OUT / ("retake_" + name + ".csv"), out)
        result = {k: sum(r[k] for r in out) for k in ["retake", "first_correct", "direct", "direct_correct"]}
        result.update(n=len(out), review_below=model.review_below)
        all_results[name] = result
        print(name, result, flush=True)
    save_json(OUT / "paired_recheck.json", dict(panel_sha256=sha256(file), **all_results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    torch.set_num_threads(4)
    main(parser.parse_args().device)
