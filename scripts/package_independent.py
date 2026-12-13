"""Build an offline photo review page and a portable copy of the independent study."""
import csv
from html import escape
import io
import json
from zipfile import ZipFile

from independent_data import LOCK, META, PROTOCOL, ROOT, check_photos, load_splits, read_csv
from independent_eval import APP, OUT, verify

DEST = ROOT / "runs/independent"
LABELS = ["Apparently healthy", "Visible symptoms"]
HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LeafCheck · Independent photo review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5ee;color:#142f25;font:16px/1.5 system-ui,sans-serif}
header,main{max-width:1360px;margin:auto;padding:1.25rem}h1{line-height:1.15;margin:.6rem 0;font-size:clamp(1.9rem,4vw,3.3rem);letter-spacing:-.04em}
header p{max-width:76ch;margin:.65rem 0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,335px),1fr));gap:1rem;align-items:start}
article{overflow:hidden;background:white;border-radius:14px;border:1px solid #d7dfd8}img{display:block;width:100%;height:360px;object-fit:contain;background:#14241e}
section{padding:1rem}b{font-size:1.08rem}small{display:block;margin:.4rem 0;color:#486155;overflow-wrap:anywhere}
a{color:#006342}summary{cursor:pointer;color:#204f3b;font-weight:650;padding:.55rem 0}
details{border-top:1px solid #dde4df;margin-top:.8rem}details p{margin:.25rem 0}
</style>
<header><b>LeafCheck &nbsp; / &nbsp; 120 photos</b><h1>Review the leaves</h1>
<p>Look for distinct lesions, repeated spots or powdery patches. Open the image for a larger view.
Treat unclear foliage or ambiguous damage as uncertain. The community identification concerns the plant species.</p>
<p>For a second opinion, record your own judgments in a copy of <a href="review.csv">review.csv</a>
before opening any reference or model result. The references were created with AI assistance.
No expert diagnoses are available. A separate review leaves the original results intact.</p></header>
<main>"""


def gallery(records, prefix):
    cards = [HEADER]
    for row, split, margin, retake in records:
        src = prefix + row["relative_path"]
        photo = escape(row["image_id"])
        cards.append(f"""<article><a href="{src}" target="_blank" rel="noopener">
<img loading="lazy" src="{src}" alt="{row['species']} photograph {photo}"></a>
<section><b>{row['species']}</b> &nbsp; {photo}
<small>{escape(row['attribution'])} · <a href="{escape(row['license_url'])}">License</a>
· <a href="{escape(row['source_page_url'])}">Observation</a></small>
<details><summary>Reference and visible evidence</summary>
<p><strong>{LABELS[row['label']]}</strong></p><p>{escape(row['visual_evidence'])}</p></details>
<details><summary>Android result</summary><p>{split.title()} · {LABELS[int(margin > 0)]}</p>
<p>{'Retake suggested' if retake else 'Direct answer'} · Score {margin:+.3f}</p></details>
</section></article>""")
    return "\n".join(cards + ["</main></html>"])


def main():
    threshold = json.loads(LOCK.read_text())["app_retake_below_abs_margin"]
    records = []
    files = [LOCK, PROTOCOL, META / "independent_shortlist.txt", OUT / "README.md",
             ROOT / "scripts/independent_data.py", ROOT / "scripts/independent_eval.py"]
    for split, rows in load_splits().items():
        verify(split, rows)
        check_photos(rows)
        scores = OUT / f"{split}_scores.csv"
        files.extend([META / f"independent_{split}.csv", scores, OUT / f"{split}.json"])
        for row, score in zip(rows, read_csv(scores)):
            margin = float(score[APP])
            files.append(ROOT / row["relative_path"])
            records.append((row, split, margin, abs(margin) < threshold))
    records.sort(key=lambda item: item[0]["image_id"])
    blank = io.StringIO()
    writer = csv.writer(blank, lineterminator="\n")
    writer.writerow(["image_id", "species", "reviewer_label_0_1_or_uncertain", "reviewer_note"])
    for row, *_ in records:
        writer.writerow([row["image_id"], row["species"], "", ""])
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "LeafCheck-independent-data.zip"
    with ZipFile(path, "x") as archive:
        for f in files:
            archive.write(f, str(f.relative_to(ROOT)))
        archive.writestr("review.html", gallery(records, ""))
        archive.writestr("review.csv", blank.getvalue())
        archive.writestr("START_HERE.txt", """LeafCheck | Independent validation and test

Extract the archive before opening review.html in a browser.
The review sheet is optional. Keep second opinions separate from the locked records.
See reports/independent/README.md for methods, findings and limitations.
Photo licenses and original author credits are in metadata/independent_validation.csv
and metadata/independent_test.csv. Respect each license when using these photos.

From this directory, Python 3.9 or newer can verify images and recalculate metrics.
python3 scripts/independent_data.py --images
python3 scripts/independent_eval.py verify

This archive contains the independent photos and score records only.
Training assets and historical sources are separate in the project repository.
https://github.com/TooTKK/CS441-Plant-Leaf-Health-Classification
""")
    (DEST / "review.html").write_text(gallery(records, "../../"), encoding="utf-8")
    with (DEST / "review.csv").open("x", encoding="utf-8", newline="") as review:
        review.write(blank.getvalue())
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
