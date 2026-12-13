"""Export the frozen DINOv2 encoder and cache full-frame development features."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

from prepare_field_development import ROOT, read_csv, sha256
from prepare_photo_health import RUN
from research_field_transfer import Views, MEAN, STD

SIDE = 448
ENCODER = RUN / "backbone.ts"
WEIGHTS = ROOT / "checkpoints/dinov2_vitb14_pretrain.pth"
WEIGHTS_SHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
TRANSFORM = T.Compose([T.Resize((SIDE, SIDE)), T.ToTensor(), T.Normalize(MEAN, STD)])


class SummaryFeatures(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images):
        # Each 14x14 patch contributes to spatial statistics. Pool at two depths.
        features = []
        for patches, cls in self.net.get_intermediate_layers(images, n=[8, 11], return_class_token=True):
            features.extend([cls.float(), patches.float().mean(1), patches.float().std(1)])
        return torch.stack(features, dim=1)


def export():
    sys.path.insert(0, str(ROOT / "data/dinov2_compat"))
    from dinov2.hub.backbones import dinov2_vitb14
    if sha256(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Unexpected DINOv2 pretraining checkpoint")
    net = dinov2_vitb14(pretrained=False)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model = SummaryFeatures(net).eval().requires_grad_(False)
    example = torch.randn(1, 3, SIDE, SIDE)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
        two = torch.cat([example, example.flip(-1)])
        torch.testing.assert_close(traced(two), model(two))
    torch.jit.save(traced, str(ENCODER))
    print("Export verified", ENCODER, flush=True)


@torch.inference_mode()
def extract(rows, device, batch, cache):
    dest = RUN / cache
    dest.mkdir(exist_ok=True)
    remaining = [(dict(r, label=int(r["label"])), None) for r in rows
                 if not (dest / (r["sha256"] + ".npy")).exists()]
    if not remaining:
        return
    net = torch.jit.load(str(ENCODER), map_location=device).eval()
    loader = DataLoader(Views(remaining, TRANSFORM), batch_size=batch, num_workers=3,
                        pin_memory=device.type == "cuda")
    offset = 0
    for x, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            features = net(x.to(device, non_blocking=True)).float().cpu().numpy()
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")
        for item in features:
            r = remaining[offset][0]
            path = dest / (r["sha256"] + ".npy")
            partial = path.with_suffix(".partial.npy")
            np.save(partial, item)
            partial.replace(path)
            offset += 1
        if offset % (25*batch) == 0 or offset == len(remaining):
            print(f"Encoded {offset}/{len(remaining)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not ENCODER.exists():
        export()
    rows = [r for r in read_csv(RUN / "development.csv") if r["split"] in ("fit", "select")]
    extract(rows, torch.device(args.device), args.batch, "features")
