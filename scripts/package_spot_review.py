"""Bundle an offline photo checker and a separate reproducible panel with original credits."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/spot_review"
META = ROOT / "metadata"
HERE = ROOT / "scripts"
INSTRUCTIONS = """LeafCheck | Whole-image and local scores

Extract the package, open a terminal in this folder and run

python -m pip install -r requirements.txt
python leaf_camera.py --fusion --port 8442 --report index.html

Open http://127.0.0.1:8442/ in a browser. Press Ctrl+C to stop the server.
Open index.html directly to review all 66 photos, predictions, reference boxes and credits.
Omit --fusion to use only the original whole-image classification with location hints.

For phone access on a trusted local network, run

python leaf_camera.py --fusion --port 8442 --host 0.0.0.0

Connect the phone to the same network and visit the computer's LAN address on port 8442.
The service has no authentication or transport encryption. Keep it off the public internet.

Use natural light to photograph apple, grape or tomato leaves. Let one leaf fill half the frame.
JPEG, PNG and WebP are supported up to 20 MB and 50 megapixels. Photos are processed in memory.
A yellow ring marks a candidate location. A healthy photo can also show a ring.
Tap Zoom in for detail. If prompted, take a closer view of the same area from a different angle.
Inspect the leaf yourself if both results are uncertain. Clear the photos before changing plants.

Batch inference

python predict_photo_health.py --fusion example.jpg

Add more file paths for batch processing. Positive margins indicate possible symptoms.
The score is not a probability. A true suggest_retake value requests another view.
The optional focus_x and focus_y coordinates are fractions of the oriented photo dimensions,
measured from the upper left. Blank values indicate a hidden marker.

Evaluation scope

The whole-image model got 58 of 66 selected apple and grape photos right. Fusion got 62 right
with two misses and two false alarms. It answered 39 directly and requested 27 retakes.
These photos include wild species among cases and cultivated species among controls.
There are no tomatoes in this panel. Labels use community records and AI-assisted visual review.
The model cannot establish the cause of symptoms or confirm overall plant health.

Credits
The package contains a frozen DINOv2 ViT-B/14 encoder with project classification and localization heads.
DINOv2 is from Meta under Apache 2.0. See DINOv2-LICENSE.txt and https://github.com/facebookresearch/dinov2
Development sources include PlantDoc, PlantVillage, PlantWild v2, and selected iNaturalist photos.
https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
https://github.com/spMohanty/PlantVillage-Dataset
https://tqwei05.github.io/PlantWild/
The unmodified example is by alinatsybaeva, CC BY-NC 4.0.
https://www.inaturalist.org/photos/83259514
https://creativecommons.org/licenses/by-nc/4.0/
The viewer retains the individual attribution, link, and license of each original iNaturalist rendition.
AI-assisted reference boxes and model markers are distinct overlays drawn by the viewer.
"""


def main():
    model = json.loads((OUT / "model.json").read_text())
    lock = json.loads((META / "spot_genus_check_lock.json").read_text())
    assert model["model_sha256"] == lock["model_sha256"]
    kit = OUT / "leaf_spot_kit.zip"
    panel = OUT / "spot_genus_check.zip"
    with ZipFile(kit, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for file in ["photo_health.ts", "model.json", "fusion.json", "index.html"]:
            z.write(OUT / file, file)
        for file in ["leaf_camera.py", "leaf_camera.html", "predict_photo_health.py"]:
            z.write(HERE / file, file)
        z.write(ROOT / "data/dinov2_source/LICENSE", "DINOv2-LICENSE.txt")
        z.write(ROOT / "data/photo_health_confirmation/inat_83259514.jpg", "example.jpg")
        z.writestr("requirements.txt", "torch>=2.4\nPillow>=10\nnumpy\n")
        z.writestr("START_HERE.txt", INSTRUCTIONS)
    with ZipFile(kit) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("photo_health.ts")).hexdigest() == lock["model_sha256"]
        assert z.read("index.html") == (OUT / "index.html").read_bytes()
    with (META / "spot_genus_check.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == lock["n"]
    with ZipFile(panel, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for r in rows:
            assert hashlib.sha256((ROOT / r["relative_path"]).read_bytes()).hexdigest() == r["sha256"]
            z.write(ROOT / r["relative_path"], r["relative_path"], compress_type=ZIP_STORED)
        for name in ["spot_genus_check.csv", "spot_genus_check_lock.json", "spot_points.csv", "spot_targets.csv"]:
            z.write(META / name, "metadata/" + name)
        for name in ["model.json", "fusion.json", "protocol.json", "probe_selection.json", "select_scores.csv",
                     "select_results.json", "fusion_lock.json", "genus_scores.csv", "genus_results.json",
                     "genus_maps.npz", "retrospective.json", "paired_recheck.json"]:
            z.write(OUT / name, "runs/spot_review/" + name)
        for name in ["spot_report.html", "render_spot_report.py"]:
            z.write(HERE / name, "scripts/" + name)
        z.writestr("README.txt", "Run python scripts/render_spot_report.py after extraction to generate "
                   "runs/spot_review/index.html. Original image credits and reuse licenses are in "
                   "metadata/spot_genus_check.csv. The model is distributed separately. "
                   "See the project README for scoring instructions.\n")
    with ZipFile(panel) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("metadata/spot_genus_check.csv")).hexdigest() == lock["manifest_sha256"]
    for f in [kit, panel]:
        print(f.name, f.stat().st_size, "bytes verified")


if __name__ == "__main__":
    main()
