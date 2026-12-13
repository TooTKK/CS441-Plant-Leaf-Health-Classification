"""Compare the exported network with saved TorchScript decisions on v1."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "runs/android"
info = json.loads((D / "assets/leaf.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prepare", action="store_true", help="Cache exact tensors in the training environment")
parser.add_argument("--same-inputs", action="store_true", help="Use the cached training-environment tensors")
args = parser.parse_args()
if args.prepare:
    import sys
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from predict_photo_health import PhotoHealth
    torch.set_num_threads(4)
    screen = PhotoHealth(ROOT / "runs/detail_review")
    with (ROOT / "runs/detail_review/photos.csv").open() as f:
        photos = [ROOT / r["relative_path"] for r in csv.DictReader(f) if r["panel"] == "final_evaluation"]
    np.save(D / "v1_inputs.npy", torch.stack([screen.prepare(p) for p in photos]).numpy())
    sys.exit(0)
import onnxruntime as ort
cache = np.load(D / "v1_inputs.npy", mmap_mode="r") if args.same_inputs else None
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
session = ort.InferenceSession(str(D / "assets/leaf.onnx"), opts, providers=["CPUExecutionProvider"])
with (ROOT / "runs/detail_review/photos.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["panel"] == "final_evaluation"]
assert len(rows) == 48
results = []
for r in rows:
    path = ROOT / r["relative_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    with Image.open(path) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB").resize((448,448), Image.Resampling.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32)/255
    x = (x - np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    batch = np.ascontiguousarray(x.transpose(2,0,1)[None]) if cache is None else cache[len(results):len(results)+1]
    out, heat = session.run(None, {"photo": batch})
    score = float(out.item())
    assert heat.shape == (1,1,32,32) and np.isfinite(heat).all() and np.isfinite(score)
    show = score > -info["threshold"] and heat.max() >= info["show"]
    y, u = divmod(int(heat.argmax()), 32)
    ref = float(r["after"])
    results.append(dict(id=r["image_id"], margin=score, delta=abs(ref-score),
        flipped=(score>0)!=(ref>0), wrong=(score>0)!=bool(int(r["label"])),
        retake_changed=(abs(score)<info["threshold"])!=(r["after_retake"]=="True"),
        marker_changed=bool(show)!=bool(r["after_focus_x"]) or
           bool(show and r["after_focus_x"] and ((u+.5)/32 != float(r["after_focus_x"]) or (y+.5)/32 != float(r["after_focus_y"])))))
    if len(results)%12==0: print(len(results), flush=True)
summary = {k:sum(r[k] for r in results) for k in ("flipped","wrong","retake_changed","marker_changed")}
summary.update(max_delta=max(r["delta"] for r in results), n=len(rows), version=ort.__version__)
print(summary)
filename = "matched_inputs.json" if args.same_inputs else "verification.json"
(D / filename).write_text(json.dumps(dict(summary=summary,rows=results),indent=2)+"\n")
