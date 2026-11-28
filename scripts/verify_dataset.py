"""Audit prepared image files using the committed manifests (no training)."""
import argparse
import csv
import hashlib
from pathlib import Path


def audit(data_root, manifest_root, decode=False):
    splits = {}
    for split, filename in [('train', 'train.csv'), ('validation', 'val.csv'),
                            ('test_candidates', 'test_candidates.csv')]:
        with (manifest_root / filename).open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            image_path = data_root / row['relative_path']
            label = row['label']
            if label not in ('0', '1'):
                raise ValueError(f'Invalid label: {image_path}')
            expected_folder = '0_healthy' if label == '0' else '1_diseased'
            if image_path.parent.name != expected_folder:
                raise ValueError(f'Folder/label mismatch: {image_path}')
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest != row['sha256']:
                raise ValueError(f'File hash mismatch: {image_path}')
            if decode:
                from PIL import Image
                with Image.open(image_path) as image:
                    image.verify()
        splits[split] = rows
        print(f'{split}: {len(rows)} files verified')
    names = list(splits)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            shared = ({r['sha256'] for r in splits[left]} &
                      {r['sha256'] for r in splits[right]})
            if shared:
                raise ValueError(f'{left}/{right}: {len(shared)} exact overlaps')
    shared_leaves = ({r['leaf_id'] for r in splits['train']} &
                     {r['leaf_id'] for r in splits['validation']})
    if shared_leaves:
        raise ValueError(f'{len(shared_leaves)} training/validation leaf overlaps')
    print('PASS: no exact cross-split image overlap or shared train/validation leaf IDs.')
    print('Test labels still require team review; this audit does not approve them.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--manifest-root', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'metadata')
    parser.add_argument('--decode', action='store_true')
    args = parser.parse_args()
    audit(args.data_root, args.manifest_root, args.decode)
