"""Check locked iNaturalist manifests and optionally restore the unchanged JPEGs."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"
LOCK = META / "independent_lock.json"
PROTOCOL = META / "independent_protocol.json"
SPLITS = ("validation", "test")
CROPS = ("Apple", "Grape", "Tomato")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_assignment(lock, splits):
    """Replay the label-blind split assignment from the pre-inference review notes."""
    path = META / "independent_shortlist.txt"
    check(path, lock["shortlist_sha256"])
    shortlist = {}
    for line in sorted(path.read_text(encoding="utf-8").splitlines()):
        key, label, framing, note = line.split(" ", 3)
        shortlist[key] = (int(label), {"c": "close", "w": "wide"}[framing], note)
    if len(shortlist) != lock["shortlist"] or lock["shortlist_duplicates_excluded"]:
        raise ValueError("Unexpected shortlist")
    rng = random.Random(lock["seed"])
    expected = {s: set() for s in SPLITS}
    for crop in CROPS:
        keys = [k for k in shortlist if k.startswith(crop[0])]
        controls = [k for k in keys if shortlist[k][0] == 0]
        pairs = []
        for k in [k for k in keys if shortlist[k][0] == 1][:20]:
            match = next(c for c in controls if shortlist[c][1] == shortlist[k][1])
            controls.remove(match)
            pairs.append((k, match))
        rng.shuffle(pairs)
        for i, pair in enumerate(pairs):
            expected[SPLITS[i // 10]].update(pair)
    for split, rows in splits.items():
        if expected[split] != {r["review_key"] for r in rows}:
            raise ValueError("Split assignment mismatch")
        for r in rows:
            if shortlist[r["review_key"]] != (r["label"], r["framing"], r["visual_evidence"]):
                raise ValueError("Review changed")


def check_prior(splits):
    """Repeat exact comparisons against earlier manifests in a full checkout."""
    names = ("train", "val", "test_candidates", "final_evaluation", "field_confirmation_v1",
             "photo_health_development", "photo_health_confirmation", "paired_photos",
             "web_photo_check", "spot_genus_check")
    rows = splits["validation"] + splits["test"]
    fields = ("observer", "observation_id", "photo_id", "image_id", "sha256")
    blocked = {key: {r[key].casefold() for r in rows} for key in fields}
    for name in names:
        for r in read_csv(META / (name + ".csv")):
            for key in fields:
                if r.get(key, "").casefold() in blocked[key]:
                    raise ValueError(f"Repeated {key} in {name}")
    print("No matching identifiers or SHA-256 digests in the ten earlier CSV manifests.")


def load_splits():
    lock = json.loads(LOCK.read_text())
    check(PROTOCOL, lock["protocol_sha256"])
    splits = {}
    for split in SPLITS:
        path = META / f"independent_{split}.csv"
        check(path, lock["manifest_sha256"][split])
        rows = read_csv(path)
        counts = Counter((r["species"], r["label"]) for r in rows)
        if counts != {(s, y): 10 for s in CROPS for y in ("0", "1")}:
            raise ValueError(f"Unexpected crop or label counts in {split}")
        for r in rows:
            pid = r["photo_id"]
            name = "inat_" + pid
            if not pid.isdecimal() or r["image_id"] != name or r["relative_path"] != (
                    f"data/independent/{split}/{name}.jpg"):
                raise ValueError(f"Invalid photo identity for {name}")
            if not re.fullmatch(r"https://(inaturalist-open-data\.s3\.amazonaws\.com|static\.inaturalist\.org)"
                                rf"/photos/{pid}/large\.(?i:jpe?g)", r["image_url"]):
                raise ValueError(f"Invalid source URL for {name}")
            if not all(r[k] for k in ("visual_evidence", "attribution", "license_url", "observer")):
                raise ValueError(f"Incomplete reference for {name}")
            if int(r["supporting_identifiers"]) < 2:
                raise ValueError(f"Insufficient host support for {name}")
            r["label"] = int(r["label"])
        splits[split] = rows
    all_rows = splits["validation"] + splits["test"]
    for key in ("observer", "observation_id", "photo_id", "sha256"):
        if len({r[key].casefold() for r in all_rows}) != len(all_rows):
            raise ValueError("Repeated " + key)
    check_assignment(lock, splits)
    return splits


def check_photos(rows, download=False):
    for r in rows:
        path = ROOT / r["relative_path"]
        if download and not path.exists():
            request = Request(r["image_url"], headers={"User-Agent": "LeafCheck-CS441/1.0"})
            with urlopen(request, timeout=40) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("Source changed, use the archived copy of " + r["image_id"])
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as dest:
                dest.write(data)
            time.sleep(0.3)
        check(path, r["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch only missing files")
    parser.add_argument("--images", action="store_true", help="Verify existing files offline")
    parser.add_argument("--prior", action="store_true", help="Check earlier repository manifests")
    args = parser.parse_args()
    splits = load_splits()
    if args.prior:
        check_prior(splits)
    for split, rows in splits.items():
        if args.images or args.download:
            check_photos(rows, args.download)
        print(split, len(rows), "verified", Counter((r["species"], r["label"]) for r in rows))
