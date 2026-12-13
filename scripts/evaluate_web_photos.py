"""Verify and score the frozen Wikimedia Commons photographs without fitting a model."""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_field_development import ROOT, OUT as FIELD, read_csv, sha256

PANEL = ROOT / "metadata/web_photo_check.csv"
LOCK = ROOT / "metadata/web_photo_check_lock.json"
RUN = ROOT / "runs/photo_health"
OUTPUT = ROOT / "runs/web_photo_check"


def verify_files():
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    if sha256(PANEL) != frozen["manifest_sha256"]:
        raise ValueError("Manifest changed after selection")
    rows = read_csv(PANEL)
    if len(rows) != frozen["n"]:
        raise ValueError("Wrong number of photographs")
    for field in ("image_id", "sha256", "original_sha1", "source_page_url"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    counts = Counter((row["species"], int(row["label"])) for row in rows)
    for crop, expected in frozen["counts"].items():
        if not (counts[crop, 0] == counts[crop, 1] == expected["apparently_healthy"] == expected["visible_disease"]):
            raise ValueError(f"Wrong label counts for {crop}")
    for row in rows:
        name = row["image_id"]
        expected = Path("data/web_photo_check") / f"{name}.jpg"
        if Path(row["relative_path"]) != expected or sha256(ROOT / expected) != row["sha256"]:
            raise ValueError(f"Photo changed: {name}")
    print(f"Verified {len(rows)} photographs and their frozen references", flush=True)
    return frozen["protocol"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify metadata and images without checkpoints")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    protocol = verify_files()
    if args.verify_only:
        return
    import torch
    from evaluate_photo_health import evaluate
    from predict_photo_health import PhotoHealth
    from research_field_transfer import binary_net

    selection = RUN / "selection_lock.json"
    if sha256(selection) != protocol["model_lock_sha256"]:
        raise ValueError("Model selection changed")
    config_digest = json.loads(selection.read_text(encoding="utf-8"))["model_config_sha256"]
    baseline = FIELD / "selected.pt"
    for path, digest in ((RUN / "model.json", config_digest),
                         (RUN / "photo_health.ts", protocol["model_sha256"]),
                         (baseline, protocol["baseline_sha256"])):
        if sha256(path) != digest:
            raise ValueError(f"Frozen checkpoint or configuration changed: {path}")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    screen = PhotoHealth(RUN, args.device)
    previous = binary_net(baseline, device)
    evaluate("web", PANEL, previous, screen, device, output_dir=OUTPUT)


if __name__ == "__main__":
    main()
