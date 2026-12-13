"""Build a local portable camera kit. Keep the evaluation photos separate."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/detail_review"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = json.loads((OUT / "recheck.json").read_text())
    lock = OUT / "selection_lock.json"
    if digest(lock) != checks["selection_lock"]:
        raise ValueError("This check used different files")
    for file, sha in json.loads(lock.read_text())["files"].items():
        if digest(ROOT / file) != sha:
            raise ValueError("Frozen file changed " + file)
    stats = checks["panels"]["pooled368"]
    new = stats["after"]
    paired = checks["pairs"]["combined"]["forward"]["joint"]
    instructions = f"""LeafCheck | Two-view screening

Extract the package, open a terminal in this folder and run

python -m pip install -r requirements.txt
python leaf_camera.py --joint-retake --port 8443

Open http://127.0.0.1:8443/ in a browser. Press Ctrl+C to stop.
The model already uses local evidence. Omit --fusion. To disable the agreement rule, omit --joint-retake.
Add --device cuda if a CUDA-enabled installation of PyTorch is available.

Photograph apple, grape or tomato foliage in daylight. Let a suspect leaf fill about half the photo.
Choose a JPEG, PNG or WebP image of up to 20 MB and 50 megapixels. Inspect the area around the ring.
If prompted, use a new angle of the same leaf. The app can withhold an answer after two uncertain views.
Clear previous photos before checking a different plant.

Batch inference

python predict_photo_health.py example.jpg

Additional paths are scored independently. Positive margins indicate possible symptoms.
The score is not a probability. A true suggest_retake value requests another view.
Use the browser to assess agreement between the first photo and a retake.

Retrospective evaluation

Of {stats['n']} earlier cases, {new['correct']} received the correct binary label and {new['direct']} cleared the first-view threshold.
Among {paired['direct'] + paired['unresolved']} paired cases, {paired['direct']} received answers and {paired['unresolved']} remained unresolved.
A healthy label means that the photo showed no obvious symptoms. The model cannot confirm a diagnosis.

Credits
Frozen DINOv2 ViT-B/14 from Meta with project heads. See DINOv2-LICENSE.txt.
https://github.com/facebookresearch/dinov2
Development used PlantDoc, PlantVillage, PlantWild v2 and selected iNaturalist images.
The example is an unmodified photo by alinatsybaeva, CC BY-NC 4.0.
https://www.inaturalist.org/photos/83259514
https://creativecommons.org/licenses/by-nc/4.0/
"""
    files = {name: OUT / name for name in ("photo_health.ts", "model.json", "recheck.json",
                                          "selection_lock.json", "protocol.json")}
    files.update({name: ROOT / "scripts" / name for name in (
        "leaf_camera.py", "leaf_camera.html", "joint_retake.py", "predict_photo_health.py", "test_joint_retake.py")})
    files["DINOv2-LICENSE.txt"] = ROOT / "data/dinov2_source/LICENSE"
    files["example.jpg"] = ROOT / "data/photo_health_confirmation/inat_83259514.jpg"
    kit = OUT / "leaf_detail_kit.zip"
    with ZipFile(kit, "w", compression=ZIP_STORED) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr("START_HERE.txt", instructions)
        z.writestr("requirements.txt", "torch>=2.4\nPillow>=10\nnumpy\n")
    with ZipFile(kit) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt package")
        for name, path in files.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest(path):
                raise ValueError("Packaged file changed " + name)
    print(kit, kit.stat().st_size, "bytes", digest(kit))


if __name__ == "__main__":
    main()
