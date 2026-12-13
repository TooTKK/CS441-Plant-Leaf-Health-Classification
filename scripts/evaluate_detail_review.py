"""Run the frozen detail and previous classifiers on archived cases and real second views."""
import argparse
import json
from collections import Counter

import numpy as np
import torch
from scipy.stats import binomtest

from detail_features import OUT, SPOT, SPOT_LOCK, batches, prior
from evaluate_field_confirmation import wilson
from evaluate_paired_photos import validate
from fit_spot_review import ROOT, RUN, development, read_csv, save_json, sha256, write_csv
from joint_retake import decide_view, fingerprints, repeated
from predict_photo_health import PhotoHealth

CHECK = ROOT / "runs/tomato_crosscheck"


def verify():
    prior()
    lock = json.loads((OUT / "selection_lock.json").read_text())
    if lock["prior"] != SPOT_LOCK:
        raise ValueError("Prior changed")
    for file, digest in lock["files"].items():
        if sha256(ROOT / file) != digest:
            raise ValueError("Frozen file changed " + file)
    tomato = json.loads((CHECK / "lock.json").read_text())
    for file, digest in tomato["hashes"].items():
        if sha256(ROOT / file) != digest:
            raise ValueError("Cross-check file changed " + file)


def inventory():
    cases = read_csv(CHECK / "evaluation_inventory.csv")
    if len(cases) != 332 or len({r["case_id"] for r in cases}) != len(cases):
        raise ValueError("Unexpected observation count")
    articles = [dict(r, panel="tomato_crosscheck", case_id="article_" + r["key"],
                     first_image=r["key"]) for r in read_csv(CHECK / "check_only.csv")]
    audit = [dict(r, panel="audit", case_id=r["sha256"], first_image=r["sha256"])
             for r in read_csv(RUN / "development.csv") if r["split"] == "audit"]
    pairs, _ = validate()
    paired = {r["first_image"]: r for r in cases if r["second_image"]}
    others = []
    for a, b in zip(pairs[::2], pairs[1::2]):
        r = paired[a["image_id"]]
        if (a["sha256"], b["sha256"], b["image_id"], b["label"]) != (
                r["sha256"], r["second_sha256"], r["second_image"], r["label"]):
            raise ValueError("Pair linkage changed")
        others.append(dict(b, panel="second", case_id=r["case_id"], first_image=b["image_id"]))
    if (len(articles), len(audit), len(others), len(paired)) != (36, 180, 147, 147):
        raise ValueError("Missing input photos")
    rows = cases + articles + audit + others
    digests = {r["sha256"] for r in rows}
    if len(digests) != len(rows) or digests.intersection(r["sha256"] for r in development()):
        raise ValueError("Unexpected duplicate within rechecks or overlap with fit/select")
    return [dict(r, label=int(r["label"])) for r in rows], pairs


@torch.inference_mode()
def predictions(screen, rows):
    out = []
    for images in batches(rows, "original", screen.device, 6 if screen.device == "cuda" else 2):
        whole, heat = screen.model(images.to(screen.device))
        records = screen.decode(whole, heat[:, 0].cpu())
        out.extend(records)
        if len(out) % 120 == 0 or len(out) == len(rows):
            print(len(out), "/", len(rows), flush=True)
    return out


def summary(rows):
    n = len(rows)
    out = {"n": n}
    y = np.array([r["label"] for r in rows])
    mistakes = []
    for key in ("before", "after"):
        m = np.array([r[key] for r in rows])
        wrong = (m > 0) != y
        direct = np.array([not r[key + "_retake"] for r in rows])
        ok = int((~wrong).sum())
        out[key] = dict(correct=ok, accuracy=ok / n, wilson95=wilson(ok, n),
                        missed=int((wrong & (y == 1)).sum()), false_alarms=int((wrong & (y == 0)).sum()),
                        direct=int(direct.sum()), direct_wrong=int((direct & wrong).sum()))
        mistakes.append(wrong)
    old, new = mistakes
    a = int((old & ~new).sum())
    b = int((~old & new).sum())
    out.update(fixed=a, lost=b, exact_p=float(binomtest(a, a+b).pvalue) if a+b else 1.)
    return out


def paired_metrics(rows, reverse=False):
    out = {"n": len(rows)}
    for column in ("old_policy", "new_head", "joint", "old_joint"):
        key = ("reverse_" if reverse else "") + column
        c = Counter(r[key] for r in rows)
        out[column] = dict(direct=len(rows)-c["unresolved"], unresolved=c["unresolved"],
                           wrong=sum(r[key] != "unresolved" and r[key + "_call"] != r["label"] for r in rows),
                           first=c["first"], second=c["second"], agreement=c["agreement"])
    return out


def pair_results(pairs, photos, cuts):
    by_id = {r["image_id"]: r for r in photos}
    result = []
    for a, b in zip(pairs[::2], pairs[1::2]):
        f1, f2 = [fingerprints(ROOT / r["relative_path"]) for r in (a, b)]
        if repeated(f1[0], f2) or repeated(f2[0], f1):
            raise ValueError("Repeated pair should not be used as two views")
        first, second = by_id[a["image_id"]], by_id[b["image_id"]]
        r = dict(observation_id=a["observation_id"], cohort=a["cohort"], label=int(a["label"]),
                 first=a["image_id"], second=b["image_id"])
        for key, cut in cuts.items():
            r[key+"_first"], r[key+"_second"] = first[key], second[key]
            for prefix, x, y in [("", first[key], second[key]), ("reverse_", second[key], first[key])]:
                call, basis = decide_view(x, y, cut)
                simple, joint = ("old_policy", "old_joint") if key == "before" else ("new_head", "joint")
                r[prefix+joint], r[prefix+joint+"_call"] = basis, call
                r[prefix+simple] = "unresolved" if basis == "agreement" else basis
                r[prefix+simple+"_call"] = None if basis == "agreement" else call
        result.append(r)
    write_csv(OUT / "pairs.csv", result)
    board = {}
    for cohort in ["fresh", "historical", "combined"]:
        part = [r for r in result if cohort == "combined" or r["cohort"] == cohort]
        board[cohort] = dict(forward=paired_metrics(part), reverse=paired_metrics(part, True))
    return board


def main(device):
    verify()
    selected = [r for r in development() if r["split"] == "select"]
    choice = json.loads((OUT / "selection_lock.json").read_text())["choice"]
    reference = {r["key"]: float(r[choice]) for r in read_csv(OUT / "selection_scores.csv")
                 if r["view"] == "original"}
    print("Verifying exported classifier", flush=True)
    screen = PhotoHealth(OUT, device)
    baseline = np.array([reference[r["sha256"]] for r in selected])
    actual = np.array([r["margin"] for r in predictions(screen, selected)])
    np.testing.assert_allclose(actual, baseline, atol=.01, rtol=0.)
    np.testing.assert_array_equal(actual > 0, baseline > 0)
    np.testing.assert_array_equal(abs(actual) < screen.review_below, abs(baseline) < screen.review_below)
    max_change = float(np.max(abs(baseline-actual)))
    del screen
    rows, pairs = inventory()
    photos = [dict(panel=r["panel"], case_id=r["case_id"], image_id=r["first_image"],
                   sha256=r["sha256"], species=r["species"], label=r["label"],
                   relative_path=r["relative_path"]) for r in rows]
    cuts = {}
    for key, folder in [("before", SPOT), ("after", OUT)]:
        print(key, flush=True)
        screen = PhotoHealth(folder, device, fusion=key == "before")
        cuts[key] = screen.review_below
        results = predictions(screen, rows)
        del screen
        if len(results) != len(photos):
            raise ValueError("Incomplete scoring")
        for r, s in zip(photos, results):
            r[key] = s["margin"]
            r[key+"_retake"] = s["suggest_retake"]
            for axis in ["x", "y"]:
                r[key+"_focus_"+axis] = (s["focus"] or {}).get(axis, "")
    by_panel = {p: summary([r for r in photos if r["panel"] == p])
                for p in sorted(set(r["panel"] for r in photos) - {"second"})}
    first = [r for r in photos if r["panel"] not in ("second", "audit")]
    by_panel["prior332"] = summary([r for r in first if r["panel"] != "tomato_crosscheck"])
    by_panel["last102"] = summary([r for r in first if r["panel"] in ("spot_genus_check", "tomato_crosscheck")])
    by_panel["pooled368"] = summary(first)
    species = {s: summary([r for r in first if r["species"] == s]) for s in sorted({r["species"] for r in first})}
    for panel, stats in by_panel.items():
        print(panel, stats["n"], *[(m["correct"], m["missed"], m["false_alarms"], m["direct"], m["direct_wrong"])
                                  for m in (stats["before"], stats["after"])], flush=True)
    write_csv(OUT / "photos.csv", photos)
    paired = pair_results(pairs, photos, cuts)
    print("Paired", paired["combined"]["forward"])
    save_json(OUT / "recheck.json", dict(cutoffs=cuts, panels=by_panel, crops=species, pairs=paired,
              max_selection_margin_change=max_change, exported_decisions_verified=len(actual),
              selection_lock=sha256(OUT / "selection_lock.json"), cases_lock=sha256(CHECK / "lock.json"),
              photos=sha256(OUT / "photos.csv"), pair_results=sha256(OUT / "pairs.csv"),
              joint_rule=sha256(ROOT / "scripts/joint_retake.py")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    main(args.device)
