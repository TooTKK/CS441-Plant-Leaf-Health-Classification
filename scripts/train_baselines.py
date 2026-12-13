"""Person A: raw-pixel KNN/LR and frozen ImageNet ResNet18 features + LR.

Default: fit on train and select settings on validation only. Images and manifests
are read-only. Final evaluation is a separate, explicit --evaluate-only command.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import sklearn
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODELS = ('knn', 'pixel_lr', 'resnet_lr')


def manifest_path(root, split):
    if split == 'simple_background_test_v2':
        return root / 'data' / split / 'candidates.csv'
    return root / 'metadata' / f'{split}.csv'


def manifest(root, split, smoke=False):
    path = manifest_path(root, split)
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if split == 'simple_background_test_v2':
        folder = path.parent.relative_to(root)
        for row in rows:
            row['relative_path'] = str(folder / row['relative_path'])
    if any(r['label'] not in ('0', '1') for r in rows):
        raise ValueError('Labels must be Healthy=0 or Diseased=1')
    if smoke:
        groups = {}
        for row in rows:
            groups.setdefault((row['species'], row['label']), []).append(row)
        rng = random.Random(SEED)
        chosen = set()
        for group in groups.values():
            chosen.update(r['relative_path'] for r in rng.sample(group, min(len(group), 24 if split == 'train' else 8)))
        rows = [r for r in rows if r['relative_path'] in chosen]
    for row in rows:
        if not (root / row['relative_path']).is_file():
            raise FileNotFoundError(f"Missing {row['relative_path']}. Extract the data ZIP at {root} first.")
    return rows


def features(rows, kind, split, args):
    spec = {'kind': kind, 'pixels': args.pixel_size, 'side': 192,
            'weights': 'IMAGENET1K_V1', 'rows': [(r['relative_path'], r['sha256']) for r in rows]}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.output / 'cache' / f'{kind}_{split}_{key}.npy'
    if cache.exists():
        result = np.load(cache, allow_pickle=False)
        if result.shape != (len(rows), 3 * args.pixel_size ** 2 if kind == 'pixels' else 512):
            raise ValueError(f'Invalid feature cache: {cache}')
        print(f'{kind}/{split}: cached {result.shape}', flush=True)
        return result
    started = time.monotonic()
    if kind == 'pixels':
        def read(row):
            with Image.open(args.data_root / row['relative_path']) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                return np.asarray(im.resize((args.pixel_size, args.pixel_size), Image.Resampling.BILINEAR),
                                  dtype=np.float32).reshape(-1) / 255.0
        with ThreadPoolExecutor(max_workers=4) as pool:
            result = np.stack(list(pool.map(read, rows)))
    else:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms as T
        from torchvision.models import ResNet18_Weights, resnet18

        torch.manual_seed(SEED)
        torch.set_num_threads(4)
        torch.hub.set_dir(str(args.data_root))
        device = torch.device(args.device)
        transform = T.Compose([T.Resize((192, 192)), T.ToTensor(),
                               T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

        class Photos(Dataset):
            def __len__(self):
                return len(rows)

            def __getitem__(self, index):
                with Image.open(args.data_root / rows[index]['relative_path']) as im:
                    return transform(ImageOps.exif_transpose(im).convert('RGB'))

        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        network.fc = nn.Identity()
        network.requires_grad_(False)
        network.eval().to(device)
        batches = []
        loader = DataLoader(Photos(), batch_size=args.batch_size, shuffle=False, num_workers=0)
        with torch.inference_mode():
            for index, images in enumerate(loader, 1):
                batches.append(network(images.to(device)).cpu().numpy())
                if index == 1 or index % 25 == 0 or index == len(loader):
                    print(f'resnet/{split}: {min(index * args.batch_size, len(rows))}/{len(rows)} images', flush=True)
        result = np.concatenate(batches).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, result)
    print(f'{kind}/{split}: {result.shape}, {time.monotonic() - started:.1f}s', flush=True)
    return result


def metrics(rows, probabilities):
    truth = np.array([int(r['label']) for r in rows])
    predicted = (probabilities > 0.5).astype(int)
    report = classification_report(truth, predicted, labels=[0, 1],
                                   target_names=['healthy', 'diseased'], output_dict=True, zero_division=0)
    return {'count': len(rows), 'correct': int((truth == predicted).sum()),
            'accuracy': float((truth == predicted).mean()),
            'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
            'macro_f1': report['macro avg']['f1-score'],
            'class_metrics': {name: report[name] for name in ('healthy', 'diseased')},
            'confusion_true_rows_predicted_columns_0_then_1': confusion_matrix(truth, predicted, labels=[0, 1]).tolist()}, predicted


def save_predictions(path, rows, predicted, probabilities):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['relative_path', 'species', 'true_label', 'predicted_label', 'p_diseased'])
        writer.writerows((r['relative_path'], r['species'], r['label'], int(pred), float(prob))
                         for r, pred, prob in zip(rows, predicted, probabilities))


def fit(name, train_x, val_x, train_rows, val_rows, args):
    y = np.array([int(r['label']) for r in train_rows])
    candidates = []
    best = None
    started = time.monotonic()
    if name == 'knn':
        # Find neighbors only once; all k settings use exactly the same features.
        options = [k for k in (3, 5, 11) if k <= len(y)]
        neighbor_model = KNeighborsClassifier(n_neighbors=max(options), algorithm='brute',
                                             metric='euclidean', weights='uniform', n_jobs=4).fit(train_x, y)
        neighbors = neighbor_model.kneighbors(val_x, return_distance=False)
    else:
        options = [0.1, 1.0, 10.0]
    for option in options:
        fit_status = {}
        if name == 'knn':
            probabilities = y[neighbors[:, :option]].mean(axis=1)
            setting = {'n_neighbors': option, 'metric': 'euclidean', 'weights': 'uniform'}
            model = None
        else:
            print(f'{name}: fitting C={option}', flush=True)
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=option, class_weight='balanced', max_iter=1000, random_state=SEED, solver='lbfgs'))
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(train_x, y)
            fit_status = {'converged': not any(issubclass(w.category, ConvergenceWarning) for w in captured),
                          'iterations': model[-1].n_iter_.tolist(),
                          'warnings': [str(w.message) for w in captured]}
            if not fit_status['converged']:
                print(f'{name}: C={option} reached the iteration limit; recording this in metrics.json', flush=True)
            probabilities = model.predict_proba(val_x)[:, 1]
            setting = {'C': option, 'class_weight': 'balanced', 'standard_scaler_fit_on': 'train_only'}
        scores, predicted = metrics(val_rows, probabilities)
        candidates.append({'parameters': setting, 'validation': scores, **fit_status})
        print(f'{name}: {setting} val accuracy={scores["accuracy"]:.4f}, macro-F1={scores["macro_f1"]:.4f}', flush=True)
        if best is None or scores['macro_f1'] > best['validation']['macro_f1']:
            best = {'model': model, 'parameters': setting, 'validation': scores,
                    'probabilities': probabilities.copy(), 'predicted': predicted.copy()}
    if name == 'knn':
        best['model'] = KNeighborsClassifier(**best['parameters'], algorithm='brute', n_jobs=4).fit(train_x, y)
    dest = args.output / name
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump(best['model'], dest / 'model.joblib', compress=3)
    save_predictions(dest / 'val_predictions.csv', val_rows, best['predicted'], best['probabilities'])
    result = {'model': name, 'seed': SEED, 'pixel_size': args.pixel_size,
              'smoke': args.smoke, 'train_count': len(train_rows),
              'validation_count': len(val_rows), 'parameters': best['parameters'],
              'selection': 'Maximum validation macro-F1; first candidate wins ties; no final-test selection',
              'candidates': candidates, 'validation': best['validation'],
              'preprocessing': {'raw_pixels': f'RGB, bilinear {args.pixel_size}x{args.pixel_size}, divide by 255',
                                'resnet_features': 'Frozen ImageNet ResNet18 in eval mode; RGB resize 192x192; ImageNet normalization; 512 average-pool features; no augmentation'},
              'threshold_diseased': 0.5, 'seconds': round(time.monotonic() - started, 2),
              'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                           'scikit-learn': sklearn.__version__},
              'manifest_sha256': {s: hashlib.sha256((args.data_root / 'metadata' / f'{s}.csv').read_bytes()).hexdigest()
                                  for s in ('train', 'val')}}
    if name != 'knn':
        result['selected_model_iterations'] = best['model'][-1].n_iter_.tolist()
    (dest / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main(args):
    args.output = args.output or ROOT / 'runs' / ('smoke_baselines' if args.smoke else 'baselines')
    args.output.mkdir(parents=True, exist_ok=True)
    names = MODELS if args.model == 'all' else (args.model,)
    if args.evaluate_only:
        if args.smoke:
            raise ValueError('Do not score the final set with smoke-test models')
        rows = manifest(args.data_root, args.evaluate_only)
        for name in names:
            dest = args.output / name
            saved = json.loads((dest / 'metrics.json').read_text())
            if saved['smoke']:
                raise ValueError('This checkpoint is only a smoke-test model')
            args.pixel_size = saved['pixel_size']
            model = joblib.load(dest / 'model.joblib')  # Only load your own trusted model files.
            x = features(rows, 'resnet' if name == 'resnet_lr' else 'pixels', args.evaluate_only, args)
            probabilities = model.predict_proba(x)[:, 1]
            scores, predicted = metrics(rows, probabilities)
            save_predictions(dest / f'{args.evaluate_only}_predictions.csv', rows, predicted, probabilities)
            report = {'split': args.evaluate_only, 'model': name, 'metrics': scores,
                      'decision_threshold_diseased': 0.5,
                      'manifest_sha256': hashlib.sha256(manifest_path(args.data_root, args.evaluate_only).read_bytes()).hexdigest()}
            (dest / f'{args.evaluate_only}_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2), flush=True)
        return
    train = manifest(args.data_root, 'train', args.smoke)
    val = manifest(args.data_root, 'val', args.smoke)
    if {r['sha256'] for r in train} & {r['sha256'] for r in val}:
        raise ValueError('Exact train/validation image overlap')
    if {r['leaf_id'] for r in train} & {r['leaf_id'] for r in val}:
        raise ValueError('Train/validation leaf overlap')
    results = []
    for kind in ('pixels', 'resnet'):
        group = [n for n in names if (n == 'resnet_lr') == (kind == 'resnet')]
        if not group:
            continue
        train_x = features(train, kind, 'train', args)
        val_x = features(val, kind, 'val', args)
        for name in group:
            results.append(fit(name, train_x, val_x, train, val, args))
    # Preserve results from separate --model invocations in one summary table.
    summary = []
    for name in MODELS:
        path = args.output / name / 'metrics.json'
        if path.exists():
            result = json.loads(path.read_text())
            scores = result['validation']
            summary.append({'model': name, 'split': 'validation', 'smoke': result['smoke'],
                            'count': scores['count'], 'accuracy': scores['accuracy'],
                            'balanced_accuracy': scores['balanced_accuracy'], 'macro_f1': scores['macro_f1']})
    with (args.output / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f'Results saved to {args.output}. Final test was not evaluated.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=(*MODELS, 'all'), default='all')
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pixel-size', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--smoke', action='store_true', help='Small stratified train/val sample to check the pipeline only')
    parser.add_argument('--evaluate-only', choices=['final_evaluation', 'test_candidates', 'simple_background_test_v2'],
                        help='Load saved models and evaluate without refitting or selecting settings')
    args = parser.parse_args()
    if args.pixel_size < 1 or args.batch_size < 1:
        parser.error('pixel size and batch size must be positive')
    with threadpool_limits(limits=4):
        main(args)
