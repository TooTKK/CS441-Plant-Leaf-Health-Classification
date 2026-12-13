"""Fit a local symptom probe on sparse fit-only clicks and choose it on development data."""
import argparse
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader

from extract_photo_features import TRANSFORM, WEIGHTS, WEIGHTS_SHA, SIDE
from prepare_field_development import ROOT, read_csv, sha256, write_csv
from prepare_photo_health import RUN
from research_field_transfer import Views, save_json

OUT = ROOT / "runs/spot_review"
POINTS = ROOT / "metadata/spot_points.csv"
TARGETS = ROOT / "metadata/spot_targets.csv"
DEPTHS = (4, 8, 11)
GRID = SIDE // 14
BASE_LOCK = "c36529686c2bd0edac8f5c2380058039148c3c9dcd06ba806440433f3b5b9ba7"


def parse(text):
    return [[int(v) / 100 for v in p.split()] for p in text.split("|")] if text else []


def development():
    lock = RUN / "selection_lock.json"
    if sha256(lock) != BASE_LOCK:
        raise ValueError("Unexpected baseline lock")
    protocol = RUN / "protocol.json"
    if sha256(protocol) != json.loads(lock.read_text())["protocol_sha256"]:
        raise ValueError("Baseline protocol mismatch")
    path = RUN / "development.csv"
    if sha256(path) != json.loads(protocol.read_text())["manifest_sha256"]:
        raise ValueError("Development split changed")
    return [dict(r, label=int(r["label"])) for r in read_csv(path) if r["split"] in ("fit", "select")]


def examples(rows):
    # Each annotated photo supplies both symptom and within-photo controls.
    # Healthy full-frame images provide additional leaf, soil and background negatives.
    points = {r["sha256"]: r for r in read_csv(POINTS)}
    fit = [r for r in rows if r["split"] == "fit"]
    if not set(points) <= {r["sha256"] for r in fit if r["label"] == 1}:
        raise ValueError("Training clicks must belong to positive fit images")
    rng = np.random.default_rng(441932)
    result = []
    for r in fit:
        h = r["sha256"]
        if not r["label"]:
            neg = rng.choice(GRID ** 2, 16, replace=False)
            result.append((r, [(int(i), 0, 1 / len(neg), "healthy") for i in neg]))
        elif h in points:
            samples = []
            for label, key in enumerate(("control_xy", "symptom_xy")):
                clicks = parse(points[h][key])
                for x, y in clicks:
                    if not 0 <= x < 1 or not 0 <= y < 1:
                        raise ValueError("Invalid point")
                    # Bilinear splat at token centers reduces rounding error on small spots.
                    u, v = x * GRID - .5, y * GRID - .5
                    for i in {int(np.floor(u)), int(np.ceil(u))}:
                        for j in {int(np.floor(v)), int(np.ceil(v))}:
                            if 0 <= i < GRID and 0 <= j < GRID:
                                w = (1 - abs(i-u)) * (1 - abs(j-v)) / len(clicks)
                                samples.append((j * GRID + i, label, w, key))
            result.append((r, samples))
    return result


def inputs(records, device):
    for r, _ in records:
        if sha256(ROOT / r["relative_path"]) != r["sha256"]:
            raise ValueError("Unexpected image bytes at " + r["relative_path"])
    return DataLoader(Views(records, TRANSFORM), batch_size=6 if device == "cuda" else 2,
                      num_workers=2, pin_memory=device == "cuda")


class LocalScreen(nn.Module):
    """Use the same frozen encoder for both the existing decision and a local map."""

    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(ROOT / "data/dinov2_compat"))
        from dinov2.hub.backbones import dinov2_vitb14
        lock = json.loads((RUN / "selection_lock.json").read_text())
        if sha256(WEIGHTS) != WEIGHTS_SHA or sha256(RUN / "photo_health.ts") != lock["model_sha256"]:
            raise ValueError("Model weights do not match lock")
        self.net = dinov2_vitb14(pretrained=False)
        self.net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        base = torch.jit.load(str(RUN / "photo_health.ts"), map_location="cpu").eval()
        if torch.count_nonzero(base.coef[:3]):
            raise ValueError("Expected last-block global classifier")
        self.register_buffer("coef", base.coef[3:].clone())
        self.register_buffer("bias", base.bias.clone())
        self.register_buffer("local", torch.zeros(1, len(DEPTHS), 768))
        self.register_buffer("offset", torch.zeros(1))

    def features(self, x):
        layers = self.net.get_intermediate_layers(x, n=list(DEPTHS), return_class_token=True)
        last, cls = layers[-1]
        summary = torch.stack([cls, last.mean(1), last.std(1)], 1)
        score = (summary * self.coef).sum((1, 2)) + self.bias
        return score, torch.stack([p for p, _ in layers], 2)

    def forward(self, x):
        score, tokens = self.features(x)
        raw = torch.nn.functional.linear(tokens.flatten(2), self.local.flatten(1), self.offset)
        maps = raw.transpose(1, 2).reshape(-1, self.local.size(0), GRID, GRID)
        # A small amount of neighborhood support suppresses isolated single-token peaks.
        smooth = nn.functional.avg_pool2d(maps, 3, 1, 1, count_include_pad=False)
        return score, .5 * (maps + smooth)


@torch.no_grad()
def fit_data(model, items, device):
    features, labels, weights, groups = [], [], [], []
    offset = 0
    for x, _ in inputs([(r, None) for r, _ in items], device):
        _, tokens = model.features(x.to(device))
        which, idx = [], []
        for j, (_, samples) in enumerate(items[offset:offset+len(x)]):
            for i, label, w, group in samples:
                which.append(j)
                idx.append(i)
                labels.append(label)
                weights.append(w)
                groups.append(group)
        features.append(tokens[which, idx].cpu().numpy())
        offset += len(x)
        if offset % 120 == 0 or offset == len(items):
            print("Encoded training images", offset, "/", len(items), flush=True)
    weights = np.array(weights)
    for key, mass in (("healthy", 600), ("control_xy", 400), ("symptom_xy", 1000)):
        sel = np.array(groups) == key
        weights[sel] *= mass / weights[sel].sum()
    return np.concatenate(features), np.array(labels), weights


def fit_probe(data, layers):
    x, y, w = data
    x = x[:, layers, :].astype(np.float64)
    mu = np.average(x, axis=0, weights=w)
    x -= mu
    scale = np.sqrt(np.average((x**2).sum(2), axis=0, weights=w) * len(layers))
    x /= scale[:, None]
    clf = LogisticRegression(C=3., max_iter=500, tol=1e-6)
    clf.fit(x.reshape(len(x), -1), y, sample_weight=w)
    if clf.n_iter_[0] >= clf.max_iter:
        raise RuntimeError("Probe did not converge")
    head = np.zeros((len(DEPTHS), x.shape[-1]))
    head[layers] = clf.coef_.reshape(len(layers), -1) / scale[:, None]
    bias = clf.intercept_[0] - (mu * head[layers]).sum()
    return head, bias


def targets_for(split):
    return {r["sha256"]: parse(r["boxes_xyxy"]) for r in read_csv(TARGETS)
            if r["split"] == split and r["boxes_xyxy"]}


def contains(point, boxes):
    x, y = point
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in boxes)


def localization(rows, maps, split):
    targets = targets_for(split)
    if not set(targets) <= {r["sha256"] for r in rows if r["label"]}:
        raise ValueError("Pointing targets do not match panel")
    hits, chance, center = [], [], []
    grid = (np.arange(GRID) + .5) / GRID
    for row, heat in zip(rows, maps):
        boxes = targets.get(row["sha256"])
        if not boxes:
            continue
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        hits.append(contains((grid[x], grid[y]), boxes))
        center.append(contains((.5, .5), boxes))
        chance.append(np.mean([contains((u, v), boxes) for u in grid for v in grid]))
    return dict(hits=sum(hits), n=len(hits), center_hits=sum(center), uniform=float(np.mean(chance)))


def export(model, config):
    model = model.cpu().eval().requires_grad_(False)
    example = torch.randn(1, 3, SIDE, SIDE)
    base = torch.jit.load(str(RUN / "photo_health.ts"), map_location="cpu").eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
        pair = torch.cat([example, example.flip(-1)])
        torch.testing.assert_close(model(pair), traced(pair))
        torch.testing.assert_close(traced(pair)[0], base(pair), rtol=1e-4, atol=2e-5)
        traced.save(str(OUT / "photo_health.ts"))
    config["model_sha256"] = sha256(OUT / "photo_health.ts")
    save_json(OUT / "model.json", config)


def main(device):
    torch.manual_seed(441)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = development()
    train = examples(rows)
    select = [r for r in rows if r["split"] == "select"]
    candidates = [[0], [1], [2], [0, 1, 2]]
    protocol = dict(baseline_lock=BASE_LOCK, clicks=sha256(POINTS), boxes=sha256(TARGETS),
                    fit_images=len(train), clicked_images=len(read_csv(POINTS)), depths=DEPTHS,
                    local_selection="0.5 * pointing hit rate + 0.5 * photo AUROC for the peak.",
                    display="90th percentile of healthy development peaks, withheld on confident healthy predictions.",
                    classification="Compare the original full image, a half-width and half-height crop around the peak, a center control, and the local peak. Add one half of the crop margin or the centered peak to the original margin. Select the best local fusion using the original development objective then mean AUROC.")
    save_json(OUT / "protocol.json", protocol)
    model = LocalScreen().eval().requires_grad_(False).to(device)
    data = fit_data(model, train, device)
    with threadpool_limits(limits=4):
        coefs, biases = zip(*(fit_probe(data, c) for c in candidates))
    model.local = torch.tensor(np.stack(coefs), device=device, dtype=torch.float32)
    model.offset = torch.tensor(biases, device=device, dtype=torch.float32)
    heat = []
    for x, _ in inputs([(r, None) for r in select], device):
        heat.append(model(x.to(device))[1].cpu().numpy())
    heat = np.concatenate(heat)
    y = np.array([r["label"] for r in select])
    board = []
    for j, candidate in enumerate(candidates):
        maps = heat[:, j]
        match = localization(select, maps, "select")
        peaks = maps.max((1, 2))
        auc = roc_auc_score(y, peaks)
        score = .5 * (match["hits"] / match["n"] + auc)
        threshold = np.quantile(peaks[y == 0], .9)
        mid = .5 * (np.median(peaks[y == 0]) + np.median(peaks[y == 1]))
        entry = dict(blocks=[DEPTHS[c] for c in candidate], pointing=match, peak_auc=float(auc),
                     objective=float(score), display_minimum=float(threshold), midpoint=float(mid))
        print(entry, flush=True)
        board.append(entry)
    best = max(range(len(board)), key=lambda j: board[j]["objective"])
    save_json(OUT / "probe_selection.json", board)
    model.local = model.local[best:best+1].clone()
    model.offset = model.offset[best:best+1].clone()
    config = json.loads((RUN / "model.json").read_text())
    config.update(spot_probe=board[best], baseline_sha256=config["model_sha256"])
    export(model, config)
    print("Exported", OUT / "photo_health.ts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    main(parser.parse_args().device)
