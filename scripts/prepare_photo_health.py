"""Build the development manifest for the whole-photo disease screen."""
import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from prepare_field_development import (ROOT, OUT as FIELD, fingerprints, near_matches,
                                       protected_hashes, read_csv, sha256, write_csv)

RUN = ROOT / "runs/photo_health"
WILD = ROOT / "data/plantwild_v2.zip"
WILD_SHA = "5c3fd0c6ecf9a346c9d2dd03ff47769c71e581eb1170a68477d718ab43cfee5b"
CROPS = ("Apple", "Grape", "Tomato")
SEED = "cs441-photo-health-3"


def stable_key(value):
    return hashlib.sha256((SEED + value).encode()).hexdigest()


def reference_hashes():
    """Reuse the prior screen, or rebuild it from the original files."""
    path = FIELD / "confirmation/reference_hashes.npz"
    if path.exists():
        with np.load(path) as original:
            prior = original["fingerprints"].tolist()
    else:
        prior = [protected_hashes(r) for name in ["train", "val", "test_candidates", "final_evaluation"]
                 for r in read_csv(ROOT / "metadata" / (name + ".csv"))]
        for r in read_csv(FIELD / "field_manifest.csv"):
            prior.append(protected_hashes({"relative_path": "data/plantdoc_source/TRAIN/" + r["filename"]}))
    prior.extend(protected_hashes(r) for r in read_csv(ROOT / "metadata/field_confirmation_v1.csv"))
    return np.array(prior, dtype=np.uint64)


def make_row(source, crop, label, subtype, split, path, sha, observer=""):
    return dict(source=source, species=crop, label=int(label), subtype=subtype,
                split=split, relative_path=path, sha256=sha, observer=observer)


def prepare_wild():
    with WILD.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != WILD_SHA:
        raise ValueError("Unexpected PlantWild v2 archive")
    cache = ROOT / "data/photo_health/wild"
    cache.mkdir(exist_ok=True, parents=True)
    wild, dropped = [], Counter()
    ref = reference_hashes()
    with zipfile.ZipFile(WILD) as archive:
        known = np.empty((2, len(ref) + len(archive.namelist())), dtype=np.uint64)
        known[:, :len(ref)] = ref.T
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            folder = Path(name).parent.name
            crop = next((c for c in CROPS if folder.startswith(c.lower())), None)
            if not crop and not folder.endswith(" powdery mildew"):
                continue
            # The selected PlantWild folders contain named diseases only.
            if "healthy" in folder:
                raise ValueError("Unexpected health class")
            raw = archive.read(name)
            try:
                with Image.open(io.BytesIO(raw)) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
            except OSError:
                dropped["unreadable"] += 1
                continue
            if min(im.size) < 128:
                dropped["min_side_below_128"] += 1
                continue
            fp = fingerprints(im)
            n = len(ref) + len(wild)
            hits = near_matches(known[0, :n], known[1, :n], fp).nonzero()[0]
            if len(hits):
                dropped["reference_overlap" if hits.min() < len(ref) else "near_duplicate"] += 1
                continue
            known[:, n] = fp[:2]
            sha = hashlib.sha256(raw).hexdigest()
            path = cache / (sha + ".jpg")
            if not path.exists():
                path.write_bytes(raw)
            wild.append(dict(make_row("PlantWild", crop or "Other", 1, folder, "fit",
                                      str(path.relative_to(ROOT)), sha), archive_member=name))
            if len(wild) % 500 == 0:
                print("Kept", len(wild), flush=True)
    write_csv(RUN / "wild.csv", wild)
    np.save(RUN / "protected_with_wild.npy", known[:, :len(ref) + len(wild)])
    audit = {"source": "https://huggingface.co/datasets/uqtwei2/PlantWild/blob/main/plantwild_v2.zip",
             "archive_sha256": WILD_SHA, "protected": len(ref), "fit_only": len(wild),
             "by_subtype": dict(Counter(r["subtype"] for r in wild)), "excluded": dict(dropped)}
    (RUN / "wild_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


def prepare_manifest():
    rows = []
    for r in read_csv(FIELD / "field_manifest.csv"):
        path = r["relative_path"]
        rows.append(make_row("PlantDoc", r["species"], r["label"], "field", r["split"],
                             path, sha256(ROOT / path)))
    pools = defaultdict(list)
    for r in read_csv(ROOT / "metadata/train.csv"):
        pools[r["species"], r["label"]].append(r)
    for key, cell in sorted(pools.items()):
        seen = set()
        for r in sorted(cell, key=lambda v: stable_key(v["sha256"])):
            if r["leaf_id"] in seen:
                continue
            seen.add(r["leaf_id"])
            rows.append(make_row("PlantVillage", *key, r["disease_type"], "fit", r["relative_path"], r["sha256"]))
            if len(seen) == 100:
                break
    for r in read_csv(RUN / "wild.csv"):
        del r["archive_member"]
        rows.append(r)
    # The optional natural-photo supplement was reviewed without model scores.
    natural = ROOT / "metadata/photo_health_development.csv"
    if natural.exists():
        people = set()
        hashes = np.load(RUN / "protected_with_wild.npy")
        for r in read_csv(natural):
            if r["observer"].casefold() in people:
                raise ValueError("Duplicate contributor in the field supplement")
            people.add(r["observer"].casefold())
            path = ROOT / r["relative_path"]
            if sha256(path) != r["sha256"] or r["split"] not in ("fit", "select"):
                raise ValueError("Unexpected field supplement")
            with Image.open(path) as im:
                fp = fingerprints(ImageOps.exif_transpose(im))
            if near_matches(*hashes, fp).any():
                raise ValueError("Potential image overlap at " + r["relative_path"])
            hashes = np.column_stack([hashes, np.array(fp[:2], dtype=np.uint64)])
            rows.append(make_row("iNaturalist", r["species"], r["label"], r["reference_taxon"],
                                 r["split"], r["relative_path"], r["sha256"], r["observer"]))
        np.save(RUN / "protected_with_development.npy", hashes)
    if len(set(r["sha256"] for r in rows)) != len(rows):
        raise ValueError("Repeated image in the development manifest")
    write_csv(RUN / "development.csv", rows)
    print(Counter((r["source"], r["split"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["wild", "manifest"])
    RUN.mkdir(exist_ok=True, parents=True)
    if parser.parse_args().stage == "wild":
        prepare_wild()
    else:
        prepare_manifest()
