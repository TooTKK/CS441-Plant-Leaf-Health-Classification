"""Collect local technical review materials with the 48 licensed v1 pictures."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/detail_review"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def change_log():
    rows = read(D / "photos.csv")
    links = {r["first_image"]: r["source"] for r in read(ROOT / "runs/tomato_crosscheck/evaluation_inventory.csv")}
    links.update({r["key"]: r["article"] for r in read(ROOT / "runs/tomato_crosscheck/check_only.csv")})
    changes = []
    for r in rows:
        if r["panel"] in ("second", "audit"):
            continue
        a, b = (int(float(r[v]) > 0) for v in ("before", "after"))
        if a != b:
            changes.append(dict(image_id=r["image_id"], panel=r["panel"], species=r["species"],
                                reference=r["label"], previous=a, context=b,
                                effect="fixed" if b == int(r["label"]) else "lost",
                                context_retake=r["after_retake"], source=links[r["image_id"]]))
    expected = json.loads((D / "recheck.json").read_text())["panels"]["pooled368"]
    for effect in ("fixed", "lost"):
        if sum(c["effect"] == effect for c in changes) != expected[effect]:
            raise ValueError("Changed photo count differs from the recheck")
    with (D / "changes.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(changes[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(changes)


def main():
    change_log()
    files = ["README.md", "DETAIL_REVIEW.md", "SPOT_REVIEW.md", "requirements.txt",
             "data/README.md", "data/final_evaluation/README.md",
             "data/photo_health_confirmation/inat_83259514.jpg",
             "data/paired_photos/inat_313391865.jpg", "data/dinov2_source/LICENSE",
             "runs/resnet18/best.pt", "runs/resnet18/metrics.json",
             "runs/resnet18/final_evaluation/metrics.json", "runs/resnet18/final_evaluation/predictions.csv",
             "runs/field_transfer/selected.pt", "runs/field_transfer/selection_lock.json",
             "runs/field_transfer/field_manifest.csv", "runs/field_transfer/protocol.json",
             "runs/photo_health/development.csv", "runs/photo_health/selection_lock.json",
             "runs/photo_health/protocol.json", "runs/photo_health/comparison.json",
             "runs/spot_review/photo_health.ts", "runs/spot_review/model.json",
             "runs/detail_review/photo_health.ts", "runs/detail_review/head.npz",
             "runs/tomato_crosscheck/check_only.csv", "runs/tomato_crosscheck/evaluation_inventory.csv",
             "runs/tomato_crosscheck/lock.json", "runs/tomato_crosscheck/decisions.txt",
             "runs/tomato_crosscheck/audit.csv"]
    for name in ("fusion.json", "fusion_lock.json", "protocol.json", "probe_selection.json",
                 "select_results.json", "select_scores.csv"):
        files.append("runs/spot_review/" + name)
    for pattern in ["scripts/*.py", "scripts/*.html", "metadata/*.csv", "metadata/*.json",
                    "android/*.py", "android/README.md", "android/app/src/main/**/*.java",
                    "android/app/src/main/**/*.xml",
                    "runs/detail_review/*.csv", "runs/detail_review/*.json", "runs/detail_review/comparison/*.csv",
                    "runs/detail_review/comparison/*.json"]:
        files += [str(p.relative_to(ROOT)) for p in sorted(ROOT.glob(pattern))]
    files += [r["relative_path"] for r in read(ROOT / "metadata/final_evaluation.csv")]
    if len(files) != len(set(files)):
        raise ValueError("Duplicate file")
    dest = D / "cs441_local_review.zip"
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for file in files:
            kind = ZIP_STORED if file.endswith((".jpg", ".ts", ".pt")) else ZIP_DEFLATED
            archive.write(ROOT / file, file, compress_type=kind)
        archive.write(ROOT / "data/dinov2_source/LICENSE", "DINOv2-LICENSE.txt")
        archive.writestr("START_HERE.txt", """Technical review archive
Read DETAIL_REVIEW.md for the main commands, limitations and comparison results.
The first 48 project photos have individual licenses and attribution in metadata/final_evaluation.csv.
Preserve these records with the pictures. Use this collection only for noncommercial coursework.
The camera example by alinatsybaeva is CC BY-NC 4.0, https://www.inaturalist.org/photos/83259514
https://creativecommons.org/licenses/by-nc/4.0/
See DINOv2-LICENSE.txt for the encoder license. Model heads and inference rules are project additions.
The additional Android retake sample by Igor Balashov is CC BY 4.0.
https://www.inaturalist.org/photos/313391865
https://creativecommons.org/licenses/by/4.0/
See android/README.md for the mobile build. The APK is distributed separately.
Other photo panels have source manifests and saved predictions. Remaining original images are separate.
The archive does not include the full training corpora, private repository access, a final report or a video.
""")
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt archive")
        print(len(archive.namelist()), "files verified", dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
