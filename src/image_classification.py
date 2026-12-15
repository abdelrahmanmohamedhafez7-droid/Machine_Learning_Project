"""Oxford-IIIT Pet species classification. Run `python -m src.image_classification --help`.

Only load artifacts you trust: joblib and Keras model files are executable formats.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import os
import shutil
import tempfile
import time
import importlib.metadata
import platform
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/images'
MODELS = ROOT / 'models/images'
REPORTS = ROOT / 'reports/images'
LABELS = ['Cat', 'Dog']
SEED = 42
SIZE = (128, 128)
URL = 'https://www.robots.ox.ac.uk/~vgg/data/pets/data/'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(temp, path)


def archive_members(archive, dest):
    members = archive.getmembers()
    for member in members:
        p = Path(member.name)
        # Backslashes and drive letters must also be rejected on POSIX.
        if (p.is_absolute() or '..' in p.parts or '\\' in member.name or ':' in member.name
                or not (member.isfile() or member.isdir())
                or not (dest / p).resolve().is_relative_to(dest.resolve())):
            raise ValueError(f'Unsafe archive member: {member.name}')
    return members


def extracted_valid(dest, manifest, archives):
    try:
        recorded = json.loads(manifest.read_text(encoding='utf-8'))
        if recorded['archives'] != archives:
            return False
        for name, expected in recorded['files'].items():
            path = (dest / name).resolve()
            if not path.is_relative_to(dest.resolve()) or not path.is_file() or digest(path) != expected:
                return False
        return bool(recorded['files'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def download(archive_dir=None, retries=3):
    """Download or use manually provided archives; verify before publishing extraction."""
    raw = Path(archive_dir) if archive_dir else DATA / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    dest, manifest = DATA / 'extracted', DATA / 'extraction_manifest.json'
    archives = {}
    for name in ('images.tar.gz', 'annotations.tar.gz'):
        target = raw / name
        if not target.exists():
            for attempt in range(1, retries + 1):
                temp = target.with_name(target.name + '.partial')
                try:
                    print(f'Downloading {name}, attempt {attempt}/{retries}...', flush=True)
                    def progress(blocks, block_size, total):
                        if blocks % 256 == 0:
                            print(f'  {blocks * block_size // (1024 * 1024)} MiB received' + (f' / {total // (1024 * 1024)} MiB' if total > 0 else ''), flush=True)
                    urllib.request.urlretrieve(URL + name, temp, reporthook=progress)
                    os.replace(temp, target)
                    break
                except (OSError, ValueError) as exc:
                    temp.unlink(missing_ok=True)
                    if attempt == retries:
                        raise RuntimeError(f'Failed to download {name}; place official archives in {raw}') from exc
                    time.sleep(attempt)
        if not tarfile.is_tarfile(target):
            raise ValueError(f'Invalid gzip tar archive: {target}')
        # Validate member paths before attempting any later download.
        with tarfile.open(target, 'r:gz') as archive:
            archive_members(archive, DATA / 'extracted')
        archives[name] = digest(target)
        print(f'{name} SHA-256 {archives[name]}', flush=True)
    if extracted_valid(dest, manifest, archives):
        print('Reusing verified extracted files.', flush=True)
        return
    # Extract into a fresh directory, never through previously created symlinks.
    with tempfile.TemporaryDirectory(prefix='pet-extract-', dir=DATA) as staging_name:
        staging = Path(staging_name)
        for name in archives:
            print(f'Validating and extracting {name}...', flush=True)
            with tarfile.open(raw / name, 'r:gz') as archive:
                members = archive_members(archive, staging)
                # Python 3.11 on Windows may lack tarfile's newer filter API.
                # Copy only previously checked regular files into a private staging tree.
                for member in members:
                    target = staging / member.name
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        source = archive.extractfile(member)
                        if source is None:
                            raise ValueError(f'Cannot read archive member: {member.name}')
                        with source, target.open('xb') as output:
                            shutil.copyfileobj(source, output)
        for required in ('annotations/trainval.txt', 'annotations/test.txt', 'images'):
            if not (staging / required).exists():
                raise ValueError(f'Archive missing expected member: {required}')
        files = {str(p.relative_to(staging).as_posix()): digest(p)
                 for p in sorted(staging.rglob('*')) if p.is_file()}
        # An interrupted replacement cannot validate against the old manifest.
        manifest.unlink(missing_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(staging, dest)
        write_json(manifest, {'archives': archives, 'files': files})
    print('Extraction complete; archive and extracted-file hashes recorded.', flush=True)

def read_annotation(path):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f'Malformed annotation in {path}: {line}')
        name, breed_id, species, breed_index = fields
        if species not in ('1', '2') or Path(name).name != name:
            raise ValueError(f'Invalid official annotation: {line}')
        result.append({'name': name, 'breed_id': int(breed_id), 'breed_index': int(breed_index),
                       'label': 'Cat' if species == '1' else 'Dog'})
    if len({r['name'] for r in result}) != len(result):
        raise ValueError(f'Duplicate names in {path}')
    return result


def dataset():
    """Verify files; test has precedence on exact pixel duplicates; split remaining trainval."""
    from sklearn.model_selection import train_test_split
    base = DATA / 'extracted'
    partitions = {p: read_annotation(base / 'annotations' / (p + '.txt')) for p in ('trainval', 'test')}
    if {r['name'] for r in partitions['trainval']} & {r['name'] for r in partitions['test']}:
        raise ValueError('Official partitions overlap by image name')
    exclusions, seen, cleaned = [], {}, {}
    # Decode and hash RGB pixels + dimensions, detecting duplicates despite re-encoding.
    for part in ('test', 'trainval'):
        cleaned[part] = []
        for row in sorted(partitions[part], key=lambda r: r['name']):
            path = base / 'images' / (row['name'] + '.jpg')
            try:
                with Image.open(path) as im:
                    fmt = im.format
                    im.load()
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    w, h = im.size
                    key = hashlib.sha256(f'{w}x{h}:'.encode() + im.tobytes()).hexdigest()
                if fmt != 'JPEG':
                    raise ValueError(f'Unexpected format {fmt}')
            except (OSError, ValueError, UnidentifiedImageError) as e:
                exclusions.append({'name': row['name'], 'partition': part, 'reason': 'invalid image', 'detail': str(e)})
                continue
            if key in seen:
                first = seen[key]
                if first['label'] != row['label']:
                    raise ValueError(f'Conflicting labels for duplicate pixels: {first["name"]}, {row["name"]}')
                exclusions.append({'name': row['name'], 'partition': part, 'reason': 'duplicate pixels',
                                   'duplicate_of': first['name'], 'duplicate_partition': first['partition']})
                continue
            row = dict(row, partition=part, path=str(path.relative_to(ROOT)), width=w, height=h, format=fmt,
                       pixel_sha256=key, file_sha256=digest(path))
            seen[key] = row
            cleaned[part].append(row)
    train, val = train_test_split(cleaned['trainval'], test_size=.2, random_state=SEED,
                                  stratify=[r['label'] for r in cleaned['trainval']])
    splits = {'train': train, 'validation': val, 'test': cleaned['test']}
    return splits, exclusions, {k: len(v) for k, v in partitions.items()}


def rgb(image):
    if not isinstance(image, Image.Image):
        raise TypeError('image must be a PIL.Image.Image')
    try:
        image.load()
        return ImageOps.exif_transpose(image).convert('RGB')
    except (OSError, ValueError) as exc:
        raise ValueError('image cannot be decoded') from exc


def pixels(image):
    return np.asarray(rgb(image).resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32)


def hog_features(image):
    from skimage.color import rgb2gray
    from skimage.feature import hog
    # RGB intensity in [0,1]; 9 orientation bins, 8x8 cells, 2x2 blocks, L2-Hys.
    gray = rgb2gray(pixels(image) / 255.0)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm='L2-Hys', feature_vector=True).astype(np.float32)


def predict(image, model_id):
    image = rgb(image)
    if model_id not in ('hog_knn', 'hog_svm', 'mobilenetv2'):
        raise ValueError(f'Unknown model_id: {model_id}')
    path = MODELS / (model_id + ('.keras' if model_id == 'mobilenetv2' else '.joblib'))
    if not path.is_file():
        raise FileNotFoundError(f'Model artifact not found: {path}; run training first')
    if model_id == 'mobilenetv2':
        import tensorflow as tf
        model = tf.keras.models.load_model(path, compile=False)
        prob = float(model.predict(np.expand_dims(pixels(image), 0), verbose=0)[0][0])
        probabilities = {'Cat': 1.0 - prob, 'Dog': prob}
        prediction = 'Dog' if prob >= .5 else 'Cat'
    else:
        import joblib
        model = joblib.load(path)
        features = hog_features(image).reshape(1, -1)
        prediction = str(model.predict(features)[0])
        probabilities = {str(k): float(v) for k, v in zip(model.classes_, model.predict_proba(features)[0])}
    return {'model_id': model_id, 'prediction': prediction, 'probabilities': probabilities}


def features(rows):
    out = []
    for r in rows:
        with Image.open(ROOT / r['path']) as im:
            out.append(hog_features(im))
    return np.asarray(out)


def scores(y, pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision_macro': float(precision_score(y, pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y, pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y, pred, average='macro', zero_division=0))}


MODEL_NAMES = {'hog_knn': 'HOG + KNN', 'hog_svm': 'HOG + SVM', 'mobilenetv2': 'MobileNetV2'}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cached_features(rows, split):
    """Cache immutable features by ordered image content, resize/HOG source and split."""
    key = fingerprint({'split': split, 'images': [(r['name'], r['file_sha256']) for r in rows],
                       'algorithm': digest(Path(__file__)),
                       'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'Pillow', 'scikit-image')}})
    cache = DATA / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'hog-{split}-{key}.npy'
    checksum = path.with_suffix('.sha256')
    try:
        if path.exists() and checksum.exists() and digest(path) == checksum.read_text(encoding='ascii').strip():
            cached = np.load(path, allow_pickle=False)
            if cached.ndim == 2 and len(cached) == len(rows):
                print(f'Reusing HOG cache for {split}.', flush=True)
                return cached
    except (OSError, ValueError, UnicodeError):
        print(f'Invalid HOG cache for {split}; recomputing.', flush=True)
    print(f'Extracting HOG features for {split} ({len(rows)} images)...', flush=True)
    result = features(rows)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, result, allow_pickle=False)
    os.replace(tmp, path)
    checksum.write_text(digest(path), encoding='ascii')
    return result


def image_arrays(rows):
    # uint8 keeps memory lower; Keras casts to float before normalization.
    result = []
    for r in rows:
        with Image.open(ROOT / r['path']) as image:
            result.append(pixels(image).astype(np.uint8))
    return np.stack(result)


def learning_curve_records(history):
    """Export measured Keras epoch history using the shared chart schema."""
    return [{'epoch': i + 1, 'train_accuracy': float(history['accuracy'][i]),
             'val_accuracy': float(history['val_accuracy'][i]),
             'train_loss': float(history['loss'][i]),
             'val_loss': float(history['val_loss'][i])}
            for i in range(len(history['loss']))]


def model_path(mid):
    return MODELS / (mid + ('.keras' if mid == 'mobilenetv2' else '.joblib'))


def check_hashes():
    manifest = REPORTS / 'artifact_sha256.json'
    values = json.loads(manifest.read_text(encoding='utf-8'))
    expected = {model_path(mid).name for mid in MODEL_NAMES}
    if set(values) != expected:
        raise ValueError('Artifact manifest does not contain exactly the three expected models')
    for name, expected_hash in values.items():
        path = MODELS / name
        if not path.is_file() or digest(path) != expected_hash:
            raise ValueError(f'Missing or incorrect artifact hash: {name}')
        print(f'OK {name} {expected_hash}')
    return values


def test_predictions(y, predictions, rows):
    """Evaluate frozen models only; no model selection or fitting happens here."""
    from sklearn.metrics import confusion_matrix, classification_report
    metrics, matrices, reports, examples = {}, {}, {}, {}
    for mid in MODEL_NAMES:
        pred = np.asarray(predictions[mid])
        if len(pred) != len(y) or len(rows) != len(y):
            raise ValueError('All models must predict the same test rows')
        metrics[mid] = scores(y, pred)
        matrices[mid] = {'labels': LABELS, 'matrix': confusion_matrix(y, pred, labels=LABELS).tolist()}
        reports[mid] = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
        examples[mid] = [{'name': r['name'], 'image_path': r['path'], 'truth': str(truth),
                          'prediction': str(guess), 'correct': bool(truth == guess)}
                         for r, truth, guess in zip(rows, y, pred)]
    return metrics, matrices, reports, examples


class Workflow:
    """Short explicit stages; notebook and command line use the same implementation."""
    def __init__(self, resume=False):
        self.resume = resume
        self.models, self.tuning, self.val_predictions = {}, {}, {}
        self.curves = []
        MODELS.mkdir(parents=True, exist_ok=True)
        REPORTS.mkdir(parents=True, exist_ok=True)
        # Do not leave stale production reports visible if a new run fails halfway.
        for name in ('metrics.json', 'charts.json', 'evaluation.json', 'artifact_sha256.json'):
            (REPORTS / name).unlink(missing_ok=True)

    def load_data(self):
        print('[1/8] Verify dataset and official partitions', flush=True)
        self.splits, self.exclusions, self.official = dataset()
        self.y = {k: np.array([r['label'] for r in rows]) for k, rows in self.splits.items()}
        versions = {name: importlib.metadata.version(name) for name in
                    ('numpy', 'Pillow', 'scikit-learn', 'scikit-image', 'tensorflow', 'keras', 'joblib')}
        self.run_key = fingerprint({'splits': self.splits, 'seed': SEED, 'code': digest(Path(__file__)), 'versions': versions})
        return self.splits

    def explore(self):
        from collections import Counter
        self.info = {'official_annotation_counts': self.official,
            'retained_counts': {k: len(v) for k, v in self.splits.items()},
            'class_distribution': {k: dict(Counter(self.y[k])) for k in self.splits},
            'breed_distribution': {k: dict(Counter(str(r['breed_id']) for r in v)) for k, v in self.splits.items()},
            'dimensions': {k: {'width_min': min(r['width'] for r in v), 'width_median': float(np.median([r['width'] for r in v])), 'width_max': max(r['width'] for r in v),
                               'height_min': min(r['height'] for r in v), 'height_median': float(np.median([r['height'] for r in v])), 'height_max': max(r['height'] for r in v)} for k, v in self.splits.items()},
            'exclusions': self.exclusions, 'splits': self.splits, 'run_fingerprint': self.run_key}
        write_json(REPORTS / 'dataset.json', self.info)
        return self.info

    def visualize(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.gallery = [{'name': r['name'], 'image_path': r['path'], 'label': r['label'],
                         'breed_id': r['breed_id'], 'partition': 'train'} for r in self.splits['train'][:8]]
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for ax, row in zip(axes.flat, self.splits['train'][:8]):
            with Image.open(ROOT / row['path']) as im: ax.imshow(rgb(im))
            ax.set_title(row['label']); ax.axis('off')
        fig.tight_layout(); fig.savefig(REPORTS / 'gallery.png'); plt.close(fig)
        return self.gallery

    def prepare_hog(self):
        print('[2/8] Prepare training and validation HOG features', flush=True)
        self.xtrain = cached_features(self.splits['train'], 'train')
        self.xval = cached_features(self.splits['validation'], 'validation')

    def _restore(self, mid):
        import joblib
        path = model_path(mid)
        meta = MODELS / (mid + '.checkpoint.json')
        if not self.resume or not path.is_file() or not meta.is_file():
            return None
        try:
            info = json.loads(meta.read_text(encoding='utf-8'))
            if info['fingerprint'] != self.run_key or info['sha256'] != digest(path):
                print(f'Checkpoint {mid} differs from current data/code; retraining.', flush=True)
                return None
            if mid == 'mobilenetv2':
                import tensorflow as tf
                model = tf.keras.models.load_model(path, compile=False)
                self.curves = info['learning_curves']
            else:
                model = joblib.load(path)
                self.tuning[mid] = info['tuning']
            print(f'Restored verified {mid} checkpoint.', flush=True)
            return model
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            print(f'Could not restore {mid}; retraining.', flush=True)
            return None

    def _checkpoint(self, mid, model, metadata):
        import joblib
        path = model_path(mid)
        # Never advertise a partial model as complete.
        temp = path.with_name(mid + '.tmp' + path.suffix)
        if mid == 'mobilenetv2': model.save(temp)
        else: joblib.dump(model, temp)
        os.replace(temp, path)
        write_json(MODELS / (mid + '.checkpoint.json'),
                   {'fingerprint': self.run_key, 'sha256': digest(path), **metadata})
        print(f'Saved completed {mid} checkpoint.', flush=True)

    def fit_classical(self, mid):
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.calibration import CalibratedClassifierCV
        if mid not in ('hog_knn', 'hog_svm'):
            raise ValueError('Expected a classical model ID')
        print(f'[3/8] Tune and fit {mid}', flush=True)
        model = self._restore(mid)
        if model is None:
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
            if mid == 'hog_knn':
                pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=1))
                grid = {'kneighborsclassifier__n_neighbors': [3, 5, 9], 'kneighborsclassifier__weights': ['uniform', 'distance']}
            else:
                # No expensive internal probability calibration for CV candidates.
                pipe = make_pipeline(StandardScaler(), SVC(probability=False, random_state=SEED, cache_size=256))
                grid = {'svc__C': [0.1, 1, 10], 'svc__kernel': ['linear', 'rbf']}
            search = GridSearchCV(pipe, grid, cv=cv, scoring='f1_macro', n_jobs=1, refit=False, verbose=1, error_score='raise')
            search.fit(self.xtrain, self.y['train'])
            self.tuning[mid] = [{'parameters': p, 'mean_cv_f1_macro': float(s), 'std_cv_f1_macro': float(sd)}
                for p, s, sd in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'], search.cv_results_['std_test_score'])]
            pipe.set_params(**search.best_params_)
            # Calibration is fitted AFTER tuning, using training folds only.
            model = CalibratedClassifierCV(pipe, cv=cv, method='sigmoid', ensemble=False, n_jobs=1) if mid == 'hog_svm' else pipe
            model.fit(self.xtrain, self.y['train'])
            self._checkpoint(mid, model, {'tuning': self.tuning[mid], 'best_parameters': search.best_params_})
        self.models[mid] = model
        self.val_predictions[mid] = model.predict(self.xval)
        return model

    def fit_mobilenet(self):
        print('[4/8] Fit MobileNetV2 (or restore verified checkpoint)', flush=True)
        import tensorflow as tf
        random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
        try: tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError): pass
        net = self._restore('mobilenetv2')
        train_x, val_x = None, image_arrays(self.splits['validation'])
        if net is None:
            train_x = image_arrays(self.splits['train'])
            train_y = (self.y['train'] == 'Dog').astype('float32')
            val_y = (self.y['validation'] == 'Dog').astype('float32')
            augmentation = tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal', seed=SEED),
                tf.keras.layers.RandomRotation(.08, seed=SEED), tf.keras.layers.RandomZoom(.1, seed=SEED)])
            base = tf.keras.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False, weights='imagenet')
            base.trainable = False
            inputs = tf.keras.Input(shape=(*SIZE, 3))
            z = augmentation(inputs)
            z = tf.keras.applications.mobilenet_v2.preprocess_input(z)
            z = base(z, training=False)
            z = tf.keras.layers.GlobalAveragePooling2D()(z)
            z = tf.keras.layers.Dropout(.2)(z)
            net = tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation='sigmoid')(z))
            net.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
            best_path = MODELS / 'mobilenetv2.training-best.keras'
            history = net.fit(train_x, train_y, validation_data=(val_x, val_y), epochs=20, batch_size=32,
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
                           tf.keras.callbacks.ModelCheckpoint(str(best_path), monitor='val_loss', save_best_only=True)], verbose=2)
            self.curves = learning_curve_records(history.history)
            net = tf.keras.models.load_model(best_path, compile=False)
            self._checkpoint('mobilenetv2', net, {'learning_curves': self.curves})
            best_path.unlink(missing_ok=True)
        self.models['mobilenetv2'] = net
        self.val_predictions['mobilenetv2'] = np.where(net.predict(val_x, batch_size=32, verbose=0).ravel() >= .5, 'Dog', 'Cat')
        return net

    def select(self):
        print('[5/8] Freeze models and select using validation macro F1', flush=True)
        if set(self.models) != set(MODEL_NAMES) or set(self.val_predictions) != set(MODEL_NAMES):
            raise RuntimeError('Train or restore all three models before selection')
        self.val_scores = {mid: scores(self.y['validation'], self.val_predictions[mid]) for mid in MODEL_NAMES}
        self.best = max(MODEL_NAMES, key=lambda mid: self.val_scores[mid]['f1_macro'])
        self.frozen_hashes = {model_path(mid).name: digest(model_path(mid)) for mid in MODEL_NAMES}
        print(f'Validation choice: {self.best}', flush=True)
        return self.val_scores

    def evaluate(self):
        if not hasattr(self, 'frozen_hashes'):
            raise RuntimeError('Select and freeze using validation before test evaluation')
        if any(digest(MODELS / name) != value for name, value in self.frozen_hashes.items()):
            raise RuntimeError('A frozen model changed after selection')
        print('[6/8] Evaluate all frozen models on identical untouched test rows', flush=True)
        x = cached_features(self.splits['test'], 'test')
        preds = {mid: self.models[mid].predict(x) for mid in ('hog_knn', 'hog_svm')}
        del x
        test_x = image_arrays(self.splits['test'])
        preds['mobilenetv2'] = np.where(self.models['mobilenetv2'].predict(test_x, batch_size=32, verbose=0).ravel() >= .5, 'Dog', 'Cat')
        self.test_metrics, self.matrices, self.reports, self.examples = test_predictions(self.y['test'], preds, self.splits['test'])
        return self.test_metrics

    def save_reports(self):
        print('[7/8] Verify saved checkpoints and publish reports', flush=True)
        import joblib
        import tensorflow as tf
        for mid in MODEL_NAMES:
            path = model_path(mid)
            if digest(path) != self.frozen_hashes[path.name]: raise RuntimeError(f'Model changed: {mid}')
            if mid == 'mobilenetv2':
                restored = tf.keras.models.load_model(path, compile=False)
                x = image_arrays(self.splits['validation'][:3])
                if not np.allclose(restored.predict(x, verbose=0), self.models[mid].predict(x, verbose=0), rtol=1e-5, atol=1e-6):
                    raise RuntimeError(f'Reload mismatch: {mid}')
            elif not np.array_equal(joblib.load(path).predict(self.xval[:3]), self.val_predictions[mid][:3]):
                raise RuntimeError(f'Reload mismatch: {mid}')
        metrics = {'task': 'images', 'test_count': len(self.y['test']), 'best_model_id': self.best,
                   'selection_basis': 'maximum validation macro F1; ties follow model order',
                   'models': [{'id': mid, 'name': name, 'metrics': self.test_metrics[mid], 'validation_metrics': self.val_scores[mid]} for mid, name in MODEL_NAMES.items()]}
        charts = {'confusion_matrices': self.matrices, 'class_distribution': self.info['class_distribution']['train'],
                  'breed_distribution': self.info['breed_distribution'], 'image_dimension_statistics': self.info['dimensions'],
                  'learning_curves': {'mobilenetv2': self.curves}, 'tuning_comparison': self.tuning,
                  'gallery': self.gallery, 'prediction_examples': {mid: {'correct': [e for e in rows if e['correct']][:10],
                      'incorrect': [e for e in rows if not e['correct']][:10]} for mid, rows in self.examples.items()}}
        write_json(REPORTS / 'artifact_sha256.json', self.frozen_hashes)
        write_json(REPORTS / 'evaluation.json', {'classification_reports': self.reports, 'test_predictions': self.examples})
        write_json(REPORTS / 'charts.json', charts)
        write_json(REPORTS / 'metrics.json', metrics)
        print('[8/8] Finished; reports and hashes written.', flush=True)
        return metrics


def train(resume=False):
    w = Workflow(resume=resume)
    w.load_data(); w.explore(); w.visualize(); w.prepare_hog()
    w.fit_classical('hog_knn'); w.fit_classical('hog_svm'); w.fit_mobilenet()
    w.select(); w.evaluate(); return w.save_reports()


def external(paths, output, truths=None, source=None, license_name=None):
    """External photographs stay separate from official test metrics."""
    if truths is not None and len(truths) != len(paths):
        raise ValueError('Provide one truth label per image')
    check_hashes()
    records = []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            results = [predict(image, mid) for mid in MODEL_NAMES]
        truth = truths[i] if truths else None
        for result in results:
            result['correct'] = (result['prediction'] == truth) if truth else None
        records.append({'path': str(path), 'sha256': digest(path), 'truth': truth,
                        'source': source, 'license': license_name, 'predictions': results})
    write_json(output, {'purpose': 'external images; not official test results', 'images': records})
    print(f'External predictions saved to {output}; record source, license, truth and failures separately.')


def environment():
    """Check the pinned Windows/local environment without loading data or models."""
    expected = {'numpy': '1.26.4', 'pandas': '2.2.3', 'scikit-learn': '1.6.1',
                'scipy': '1.15.3', 'joblib': '1.4.2', 'matplotlib': '3.9.4',
                'seaborn': '0.13.2', 'pytest': '8.4.2', 'nbformat': '5.11.1',
                'ipykernel': '6.31.0', 'Pillow': '11.3.0', 'scikit-image': '0.25.2',
                'tensorflow': '2.19.1', 'keras': '3.11.3', 'nbclient': '0.10.2'}
    print(f'Python {platform.python_version()} ({sys.executable})')
    problems = []
    if sys.version_info[:2] != (3, 11): problems.append('Python 3.11 is required')
    for package, version in expected.items():
        try: actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: actual = 'missing'
        print(f'{package}: {actual} (expected {version})')
        if actual != version: problems.append(f'{package}: expected {version}, got {actual}')
    import tensorflow as tf
    print(f'TensorFlow devices: {[d.name for d in tf.config.list_physical_devices()]}')
    if problems: raise RuntimeError('Environment verification failed: ' + '; '.join(problems))
    print('Environment verification passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('download'); p.add_argument('--archive-dir', type=Path)
    sub.add_parser('verify')
    p = sub.add_parser('train'); p.add_argument('--resume', action='store_true')
    sub.add_parser('verify-models')
    sub.add_parser('environment')
    p = sub.add_parser('external'); p.add_argument('images', nargs='+', type=Path); p.add_argument('--output', type=Path, default=REPORTS / 'external_predictions.json')
    p.add_argument('--truth', nargs='+', choices=LABELS, help='One true label per image, in order')
    p.add_argument('--source', help='Source or attribution shared by these images')
    p.add_argument('--license', dest='license_name', help='License shared by these images')
    args = parser.parse_args()
    if args.command == 'download': download(args.archive_dir)
    elif args.command == 'verify':
        splits, exclusions, official = dataset()
        print(json.dumps({'official_annotation_counts': official, 'retained_counts': {k: len(v) for k, v in splits.items()}, 'exclusions': exclusions}, indent=2))
    elif args.command == 'train': train(resume=args.resume)
    elif args.command == 'verify-models': check_hashes()
    elif args.command == 'environment': environment()
    else: external(args.images, args.output, args.truth, args.source, args.license_name)

if __name__ == '__main__':
    main()
