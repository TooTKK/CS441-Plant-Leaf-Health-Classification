"""Build the offline review from the frozen photos and the unfiltered predictions."""
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/spot_review"


def read(file):
    with file.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = ROOT / "metadata/spot_genus_check.csv"
    lock = json.loads(manifest.with_name("spot_genus_check_lock.json").read_text())
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != lock["manifest_sha256"]:
        raise ValueError("Unexpected panel")
    scores = {r["image_id"]: r for r in read(OUT / "genus_scores.csv")}
    rows = []
    for r in read(manifest):
        pred = scores[r["image_id"]]
        data = (ROOT / r["relative_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Image bytes changed")
        rows.append(dict(id=r["photo_id"], crop="Apple group" if r["species"] == "Apple" else "Grape group",
                         label=int(r["label"]), taxon=r["reference_taxon"], note=r["visible_evidence"],
                         boxes=[[int(v) for v in box.split()] for box in r["boxes_xyxy"].split("|") if box],
                         src="data:image/jpeg;base64," + base64.b64encode(data).decode(),
                         author=r["attribution"], license=r["license_url"], link=r["source_page_url"],
                         globalOnly=float(pred["global_only"]), fusion=float(pred["plus_peak"]),
                         review=pred["plus_peak_review"] == "True", shown=pred["shown"] == "True",
                         hit=pred["hit"] == "True", compact=0 < float(pred["area"]) <= .1,
                         x=float(pred["peak_x"]), y=float(pred["peak_y"])))
    if len(rows) != len(scores) or len(rows) != lock["n"]:
        raise ValueError("Inconsistent panel sizes")
    rows.sort(key=lambda r: (r["id"] != "409401906", r["id"]))
    stats = json.loads((OUT / "genus_results.json").read_text())
    report = Path(__file__).with_name("spot_report.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(stats=stats, photos=rows), ensure_ascii=False).replace("<", "\\u003c")
    (OUT / "index.html").write_text(report.replace("/*DATA*/", payload), encoding="utf-8")
    print("Wrote", len(rows), "original photo files with credits to", OUT / "index.html")


if __name__ == "__main__":
    main()
