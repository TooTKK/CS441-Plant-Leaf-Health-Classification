"""Verify downloaded LeafCheck ZIPs and restore their files at the repository root."""
import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = ROOT / "metadata/drive_sha256.txt"


def sha256(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.digest()


def restore(downloads, verify_only):
    expected = {}
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        expected[name] = bytes.fromhex(digest)
    archives = [downloads / name for name in expected if (downloads / name).is_file()]
    if not archives:
        raise ValueError("No matching ZIPs. Check the directory and keep the original filenames.")

    # Verify the complete selection before writing anything.
    for path in archives:
        with path.open("rb") as source:
            if sha256(source) != expected[path.name]:
                raise ValueError(f"Checksum mismatch for {path.name}. Download that archive again.")
        print(f"Verified {path.name}")
    if verify_only:
        return

    created = 0
    for path in archives:
        with ZipFile(path) as archive:
            for name in archive.namelist():
                output = ROOT / name
                if output.resolve() != output or ROOT not in output.parents:
                    raise ValueError(f"Unexpected destination for {name}")
                with archive.open(name) as source:
                    if output.exists():
                        with output.open("rb") as existing:
                            if sha256(source) != sha256(existing):
                                raise ValueError(f"Local file differs: {name}. Use a clean checkout.")
                        continue
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with output.open("xb") as dest:
                        shutil.copyfileobj(source, dest)
                    created += 1
    print(f"Restored {created} files from {len(archives)} archives. Identical files were kept.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path, help="Directory containing the individual ZIP files")
    parser.add_argument("--verify-only", action="store_true", help="Check hashes without extracting")
    args = parser.parse_args()
    try:
        restore(args.downloads, args.verify_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
