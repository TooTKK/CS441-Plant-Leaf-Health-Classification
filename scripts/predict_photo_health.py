"""Check a whole apple, grape or tomato foliage photo for signs of visible disease."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def default_model_dir():
    here = Path(__file__).resolve().parent
    return here if (here / "photo_health.ts").is_file() else here.parent / "runs/photo_health"


class PhotoHealth:
    def __init__(self, directory=None, device="cpu", fusion=False):
        directory = Path(directory) if directory else default_model_dir()
        config = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        path = directory / "photo_health.ts"
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != config["model_sha256"]:
            raise ValueError("The model file does not match model.json")
        self.model = torch.jit.load(str(path), map_location=device).eval()
        self.device = device
        self.side = config["image_size"]
        self.review_below = config["review_below"]
        self.spot_probe = config.get("spot_probe")
        self.fusion = fusion
        self.global_review = self.review_below
        if fusion:
            if not self.spot_probe:
                raise ValueError("Fusion requires the spot review model")
            rule = json.loads((directory / "fusion.json").read_text(encoding="utf-8"))
            if rule["model_sha256"] != config["model_sha256"] or rule["fusion"] != "plus_peak":
                raise ValueError("Incompatible local fusion rule")
            self.review_below = rule["review_below"]
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def prepare(self, source):
        with Image.open(source) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        image = image.resize((self.side, self.side), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()
        return (tensor.float().div(255) - self.mean) / self.std

    def focus(self, margin, heat):
        """A review point in EXIF-corrected image fractions. Never changes the decision."""
        if margin <= -self.global_review or heat.max().item() < self.spot_probe["display_minimum"]:
            return None
        h, w = heat.shape
        y, x = divmod(heat.argmax().item(), w)
        return {"x": (x + .5) / w, "y": (y + .5) / h}

    def decode(self, scores, heat=None):
        if not torch.isfinite(scores).all() or (heat is not None and not torch.isfinite(heat).all()):
            raise ValueError("Invalid prediction")
        predictions = []
        for i, margin in enumerate(scores.cpu().tolist()):
            value = margin
            if self.fusion:
                value += .5 * (heat[i].max().item() - self.spot_probe["midpoint"])
            record = {"prediction": "visible_disease" if value > 0 else "apparently_healthy",
                      "suggest_retake": abs(value) < self.review_below, "margin": value}
            if self.spot_probe:
                record["focus"] = self.focus(margin, heat[i]) if value > -self.review_below else None
            predictions.append(record)
        return predictions

    @torch.inference_mode()
    def predict(self, sources):
        images = torch.stack([self.prepare(source) for source in sources])
        result = self.model(images.to(self.device))
        if self.spot_probe:
            return self.decode(result[0], result[1][:, 0].cpu())
        return self.decode(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    parser.add_argument("--fusion", action="store_true", help="Use experimental local plus whole-image scoring")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    screen = PhotoHealth(args.model_dir, args.device, fusion=args.fusion)
    fields = ["image", "prediction", "suggest_retake", "margin"]
    if screen.spot_probe:
        fields.extend(["focus_x", "focus_y"])
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for path in args.images:
        record = screen.predict([path])[0]
        focus = record.pop("focus", None)
        if focus:
            record.update(focus_x=focus["x"], focus_y=focus["y"])
        writer.writerow(dict(image=str(path), **record))


if __name__ == "__main__":
    main()
