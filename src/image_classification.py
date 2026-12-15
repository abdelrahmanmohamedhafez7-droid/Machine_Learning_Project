"""Oxford-IIIT Pet species classification. Run `python -m src.image_classification --help`.

Only load artifacts you trust: joblib and Keras model files are executable formats.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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


def download():
    DATA.joinpath('raw').mkdir(parents=True, exist_ok=True)
    dest = DATA / 'extracted'
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('images.tar.gz', 'annotations.tar.gz'):
        target = DATA / 'raw' / name
        if not target.exists():
            temp = target.with_suffix('.partial')
            try:
                urllib.request.urlretrieve(URL + name, temp)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        # Reject links, devices, absolute paths and traversal before extracting anything.
        with tarfile.open(target, 'r:gz') as archive:
            members = archive.getmembers()
            for member in members:
                p = Path(member.name)
                if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f'Unsafe archive member: {member.name}')
                if not (dest / p).resolve().is_relative_to(dest.resolve()):
                    raise ValueError(f'Unsafe archive path: {member.name}')
            archive.extractall(dest, members=members, filter='data')
        print(name, digest(target))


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


def train():
    import joblib
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from collections import Counter
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import confusion_matrix, classification_report
    # Fail early rather than publishing a partial three-model comparison.
    import tensorflow as tf
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass
    MODELS.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    splits, exclusions, official = dataset()
    y = {k: np.array([r['label'] for r in v]) for k, v in splits.items()}
    info = {'official_annotation_counts': official, 'retained_counts': {k: len(v) for k, v in splits.items()},
            'class_distribution': {k: dict(Counter(y[k])) for k in splits},
            'breed_distribution': {k: dict(Counter(str(r['breed_id']) for r in v)) for k, v in splits.items()},
            'dimensions': {k: {'width_min': min(r['width'] for r in v), 'width_median': float(np.median([r['width'] for r in v])), 'width_max': max(r['width'] for r in v),
                               'height_min': min(r['height'] for r in v), 'height_median': float(np.median([r['height'] for r in v])), 'height_max': max(r['height'] for r in v)} for k, v in splits.items()},
            'exclusions': exclusions, 'splits': splits}
    (REPORTS / 'dataset.json').write_text(json.dumps(info, indent=2))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, row in zip(axes.flat, splits['train'][:8]):
        with Image.open(ROOT / row['path']) as im: ax.imshow(rgb(im))
        ax.set_title(row['label']); ax.axis('off')
    fig.tight_layout(); fig.savefig(REPORTS / 'gallery.png'); plt.close(fig)
    Xtrain, Xval = features(splits['train']), features(splits['validation'])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    specs = {'hog_knn': (make_pipeline(StandardScaler(), KNeighborsClassifier()), {'kneighborsclassifier__n_neighbors': [3, 5, 9], 'kneighborsclassifier__weights': ['uniform', 'distance']}),
             'hog_svm': (make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)), {'svc__C': [0.1, 1, 10], 'svc__kernel': ['linear', 'rbf']})}
    models, val_predictions, tuning = {}, {}, {}
    for mid, (pipe, grid) in specs.items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring='f1_macro', n_jobs=1, refit=True)
        search.fit(Xtrain, y['train'])
        models[mid] = search.best_estimator_
        val_predictions[mid] = models[mid].predict(Xval)
        tuning[mid] = [{'parameters': p, 'mean_cv_f1_macro': float(s), 'std_cv_f1_macro': float(sd)} for p, s, sd in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'], search.cv_results_['std_test_score'])]
        joblib.dump(models[mid], MODELS / (mid + '.joblib'))
    def arrays(rows):
        images = []
        for r in rows:
            with Image.open(ROOT / r['path']) as im: images.append(pixels(im).astype(np.uint8))
        return np.stack(images)
    train_x, val_x = arrays(splits['train']), arrays(splits['validation'])
    train_y = (y['train'] == 'Dog').astype('float32'); val_y = (y['validation'] == 'Dog').astype('float32')
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal', seed=SEED), tf.keras.layers.RandomRotation(.08, seed=SEED), tf.keras.layers.RandomZoom(.1, seed=SEED)])
    base = tf.keras.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = False
    inputs = tf.keras.Input(shape=(*SIZE, 3)); z = aug(inputs); z = tf.keras.applications.mobilenet_v2.preprocess_input(z)
    z = base(z, training=False); z = tf.keras.layers.GlobalAveragePooling2D()(z); z = tf.keras.layers.Dropout(.2)(z)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(z)
    net = tf.keras.Model(inputs, outputs)
    net.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    history = net.fit(train_x, train_y, validation_data=(val_x, val_y), epochs=20, batch_size=32, callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True), tf.keras.callbacks.ModelCheckpoint(str(MODELS / 'mobilenetv2.keras'), monitor='val_loss', save_best_only=True)], verbose=2)
    net = tf.keras.models.load_model(MODELS / 'mobilenetv2.keras')
    val_predictions['mobilenetv2'] = np.where(net.predict(val_x, verbose=0).ravel() >= .5, 'Dog', 'Cat')
    val_scores = {mid: scores(y['validation'], pred) for mid, pred in val_predictions.items()}
    best = max(val_scores, key=lambda mid: val_scores[mid]['f1_macro'])
    if best == 'mobilenetv2':
        test_pred = np.where(net.predict(arrays(splits['test']), verbose=0).ravel() >= .5, 'Dog', 'Cat')
    else:
        test_pred = models[best].predict(features(splits['test']))
    test_scores = scores(y['test'], test_pred)
    names = {'hog_knn': 'HOG + KNN', 'hog_svm': 'HOG + SVM', 'mobilenetv2': 'MobileNetV2'}
    metrics = {'task': 'images', 'test_count': len(y['test']), 'best_model_id': best, 'selection_basis': 'maximum validation macro F1; ties follow model order',
               'models': [{'id': mid, 'name': name, 'metrics': test_scores if mid == best else {k: None for k in test_scores}, 'validation_metrics': val_scores[mid]} for mid, name in names.items()]}
    curves = [{'epoch': i + 1, 'train_loss': float(history.history['loss'][i]), 'validation_loss': float(history.history['val_loss'][i]), 'train_accuracy': float(history.history['accuracy'][i]), 'validation_accuracy': float(history.history['val_accuracy'][i])} for i in range(len(history.history['loss']))]
    charts = {'confusion_matrices': {best: {'labels': LABELS, 'matrix': confusion_matrix(y['test'], test_pred, labels=LABELS).tolist()}},
              'class_distribution': dict(Counter(y['train'])), 'learning_curves': {'mobilenetv2': curves}, 'tuning_comparison': tuning}
    report = {'test_classification_report': classification_report(y['test'], test_pred, labels=LABELS, output_dict=True, zero_division=0),
              'test_predictions': [{'name': r['name'], 'truth': truth, 'prediction': pred, 'correct': bool(truth == pred)} for r, truth, pred in zip(splits['test'], y['test'].tolist(), test_pred.tolist())]}
    for name, obj in [('metrics.json', metrics), ('charts.json', charts), ('evaluation.json', report)]:
        (REPORTS / name).write_text(json.dumps(obj, indent=2))
    # Check that each saved artifact reloads and reproduces its in-memory result.
    for mid in ('hog_knn', 'hog_svm'):
        restored = joblib.load(MODELS / (mid + '.joblib'))
        if not np.array_equal(restored.predict(Xval[:5]), models[mid].predict(Xval[:5])):
            raise RuntimeError(f'Artifact reload mismatch: {mid}')
    restored_net = tf.keras.models.load_model(MODELS / 'mobilenetv2.keras', compile=False)
    if not np.allclose(restored_net.predict(val_x[:5], verbose=0), net.predict(val_x[:5], verbose=0), rtol=1e-5, atol=1e-6):
        raise RuntimeError('Artifact reload mismatch: mobilenetv2')
    hashes = {p.name: digest(p) for p in sorted(MODELS.glob('*')) if p.is_file() and p.suffix in ('.joblib', '.keras')}
    (REPORTS / 'artifact_sha256.json').write_text(json.dumps(hashes, indent=2))
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download', 'verify', 'train'])
    args = parser.parse_args()
    if args.command == 'download': download()
    elif args.command == 'verify':
        splits, exclusions, official = dataset()
        print(json.dumps({'official_annotation_counts': official, 'retained_counts': {k: len(v) for k, v in splits.items()}, 'exclusions': exclusions}, indent=2))
    else: train()

if __name__ == '__main__':
    main()
