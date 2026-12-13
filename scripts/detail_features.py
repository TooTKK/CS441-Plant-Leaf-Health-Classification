"""Extract context and symptom-weighted summaries from the locked DINOv2 spot model."""
import argparse
import io
import json
import time

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from extract_photo_features import TRANSFORM
from fit_spot_review import OUT as SPOT, GRID, ROOT, LocalScreen, development, sha256

OUT = ROOT / "runs/detail_review"
SPOT_LOCK = "8d1fe4411d323908f759550d6997800dd3e674381f7b80d00b16fd0aaa669d3c"
VIEWS = ("original", "mirror", "dim", "bright", "compressed")


def prior():
    path = SPOT / "fusion_lock.json"
    if sha256(path) != SPOT_LOCK:
        raise ValueError("Expected the original locked spot model")
    lock = json.loads(path.read_text())
    if sha256(SPOT / "model.json") != lock["selection_files"]["model.json"]:
        raise ValueError("Spot model config mismatch")
    config = json.loads((SPOT / "model.json").read_text())
    if sha256(SPOT / "photo_health.ts") != config["model_sha256"]:
        raise ValueError("Spot model mismatch")
    return config


class DetailFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        prior()
        self.net = LocalScreen().net
        old = torch.jit.load(str(SPOT / "photo_health.ts"), map_location="cpu").eval()
        if torch.count_nonzero(old.local[:, :-1]):
            raise ValueError("This model requires a final-block spot classifier")
        self.register_buffer("spot", old.local[:, -1].clone())
        self.register_buffer("offset", old.offset.clone())
        self.register_buffer("coef", old.coef.clone())
        self.register_buffer("bias", old.bias.clone())

    def forward(self, x):
        tokens, cls = self.net.get_intermediate_layers(x, n=1, return_class_token=True)[0]
        tokens, cls = tokens.float(), cls.float()
        raw = nn.functional.linear(tokens, self.spot, self.offset).view(-1, 1, GRID, GRID)
        heat = .5 * (raw + nn.functional.avg_pool2d(raw, 3, 1, 1, count_include_pad=False))
        # Soft attention and its complement aggregate whole patch vectors, not just the peak.
        # Suppress isolated peaks via the same 3x3 neighborhood as the original locator.
        logits = heat.flatten(1)
        weights = torch.stack((logits * 2, logits * 5, -logits), 1).softmax(-1)
        focus, tight, context = torch.bmm(weights, tokens).unbind(1)
        summary = torch.stack((cls, tokens.mean(1), tokens.std(1), focus, tight,
                               focus - context, tight - context), 1)
        whole = (summary[:, :3] * self.coef).sum((1, 2)) + self.bias
        return summary, whole, heat


def perturb(im, view, key):
    if view == "augment":
        im = ImageOps.mirror(im)
        factor = (.7, .85, 1.15, 1.3)[int(key[:8], 16) % 4]
        im = ImageEnhance.Brightness(im).enhance(factor)
        if int(key[8:10], 16) % 2:
            view = "compressed"
        else:
            return im
    if view == "mirror":
        return ImageOps.mirror(im)
    if view in ("dim", "bright"):
        return ImageEnhance.Brightness(im).enhance(.60 if view == "dim" else 1.35)
    if view == "compressed":
        im.thumbnail((640, 640), Image.Resampling.LANCZOS)
        with io.BytesIO() as buf:
            im.save(buf, format="JPEG", quality=65)
            buf.seek(0)
            with Image.open(buf) as decoded:
                return decoded.convert("RGB")
    if view != "original":
        raise ValueError(view)
    return im


class Photos(Dataset):
    def __init__(self, rows, view):
        self.rows = rows
        self.view = view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = ROOT / r["relative_path"]
        if sha256(path) != r["sha256"]:
            raise ValueError("Image changed at " + str(path))
        with Image.open(path) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        return TRANSFORM(perturb(im, self.view, r["sha256"]))


def batches(rows, view, device, batch):
    return DataLoader(Photos(rows, view), batch_size=batch, num_workers=2,
                      pin_memory=device == "cuda")


@torch.inference_mode()
def encode(net, rows, view, device, batch, amp=False):
    parts = []
    start = time.monotonic()
    for j, x in enumerate(batches(rows, view, device, batch)):
        with torch.autocast(device_type=device, enabled=amp, dtype=torch.float16):
            result = net(x.to(device, non_blocking=True))
        parts.append(tuple(t.float().cpu() for t in result))
        if (j + 1) * batch % 400 == 0 or j == 0:
            print(view, min((j+1)*batch, len(rows)), "/", len(rows),
                  round(time.monotonic() - start, 1), "s", flush=True)
    outputs = [torch.cat(xs).numpy() for xs in zip(*parts)]
    if not all(np.isfinite(x).all() for x in outputs):
        raise ValueError("Nonfinite features")
    return outputs


def main(device):
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = development()
    net = DetailFeatures().eval().requires_grad_(False).to(device)
    for split, views in [("fit", ["original", "augment"]), ("select", VIEWS)]:
        subset = [r for r in rows if r["split"] == split]
        for view in views:
            path = OUT / (split + "_" + view + ".npz")
            if path.exists():
                continue
            features, whole, heat = encode(net, subset, view, device, 8 if device == "cuda" else 2,
                                           amp=split == "fit" and device == "cuda")
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, features=features, whole=whole, peak=heat.max((1, 2, 3)),
                     keys=[r["sha256"] for r in subset], code=sha256(ROOT / "scripts/detail_features.py"), lock=SPOT_LOCK)
            temp.replace(path)
            print(path.name, len(whole), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    main(parser.parse_args().device)
