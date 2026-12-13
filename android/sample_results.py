"""Build an offline browser demo from the five original Android samples."""
import base64
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/android"
ASSETS = OUT / "assets"


def main():
    meta = json.loads((ASSETS / "leaf.json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(ASSETS / "leaf.onnx"), options, providers=["CPUExecutionProvider"])
    photos = []
    for name in ("apple", "grape", "tomato", "pair1", "pair2"):
        path = ASSETS / (name + ".jpg")
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            rgb = image.resize((meta["size"],) * 2, Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb, dtype=np.float32) / 255
        pixels = (pixels - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        output, heat = session.run(None, {"photo": batch})
        score = float(output.item())
        assert heat.shape == (1, 1, 32, 32) and np.isfinite(heat).all() and np.isfinite(score)
        marker = score > -meta["threshold"] and float(heat.max()) >= meta["show"]
        photos.append(dict(sample=name, positive=score > 0, weak=abs(score) < meta["threshold"],
                           marker=marker, show=meta["show"], heat=heat.ravel().tolist() if marker else [],
                           image=base64.b64encode(path.read_bytes()).decode("ascii")))
    report = dict(mode="samples", photos=photos, credits=(ASSETS / "credits.txt").read_text(encoding="utf-8"))
    template = (ROOT / "scripts/leaf_results.html").read_text(encoding="utf-8")
    html = template.replace("__SCAN_DATA__", json.dumps(report).replace("<", "\\u003c"))
    dest = OUT / "LeafCheck-results.html"
    dest.write_text(html, encoding="utf-8")
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
