import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from src import image_classification as ic


def test_rgb_and_grayscale_hog():
    image = Image.new('L', (40, 60), 127)
    assert ic.rgb(image).mode == 'RGB'
    assert ic.pixels(image).shape == (128, 128, 3)
    assert np.isfinite(ic.hog_features(image)).all()
    assert np.array_equal(ic.hog_features(image), ic.hog_features(image.convert('RGB')))


def test_invalid_input_and_missing_model(tmp_path, monkeypatch):
    with pytest.raises(TypeError): ic.predict('not an image', 'hog_svm')
    with pytest.raises(ValueError): ic.predict(Image.new('RGB', (2, 2)), 'unknown')
    monkeypatch.setattr(ic, 'MODELS', tmp_path)
    with pytest.raises(FileNotFoundError, match='run training first'):
        ic.predict(Image.new('RGB', (2, 2)), 'hog_knn')


def test_classical_inference_with_real_saved_pipeline(tmp_path, monkeypatch):
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    a = Image.new('RGB', (128, 128), 'black')
    b = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (128, 1))).convert('RGB')
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    model.fit([ic.hog_features(a), ic.hog_features(b)], ['Cat', 'Dog'])
    joblib.dump(model, tmp_path / 'hog_knn.joblib')
    monkeypatch.setattr(ic, 'MODELS', tmp_path)
    result = ic.predict(a.convert('L'), 'hog_knn')
    assert result['prediction'] == 'Cat'
    assert result['model_id'] == 'hog_knn'
    assert sum(result['probabilities'].values()) == pytest.approx(1)


def test_annotation_official_species(tmp_path):
    path = tmp_path / 'test.txt'
    path.write_text('# comment\ndoglike_name 1 1 1\ncatlike_name 2 2 2\n')
    assert [r['label'] for r in ic.read_annotation(path)] == ['Cat', 'Dog']
    path.write_text('../escape 1 1 1\n')
    with pytest.raises(ValueError): ic.read_annotation(path)


def test_duplicate_exclusion_and_split(tmp_path, monkeypatch):
    base = tmp_path / 'extracted'
    (base / 'images').mkdir(parents=True)
    (base / 'annotations').mkdir()
    lines = []
    # Different uniform RGB colors yield unique pixel hashes; both classes can be stratified.
    for i in range(20):
        name = f'image_{i}'
        Image.new('RGB', (8, 8), (i * 9, 0, 0)).save(base / 'images' / (name + '.jpg'), quality=100)
        lines.append(f'{name} 1 {1 if i < 10 else 2} 1\n')
    # A trainval name with exactly the same decoded pixels as a test image.
    (base / 'images' / 'duplicate.jpg').write_bytes((base / 'images' / 'image_0.jpg').read_bytes())
    (base / 'annotations' / 'test.txt').write_text(lines[0] + lines[10])
    (base / 'annotations' / 'trainval.txt').write_text(''.join(lines[1:10] + lines[11:]) + 'duplicate 1 1 1\n')
    monkeypatch.setattr(ic, 'DATA', tmp_path)
    monkeypatch.setattr(ic, 'ROOT', tmp_path)
    splits, exclusions, official = ic.dataset()
    assert official == {'trainval': 19, 'test': 2}
    assert len(splits['test']) == 2 and sum(map(len, splits.values())) == 20
    assert any(e['name'] == 'duplicate' and e['duplicate_partition'] == 'test' for e in exclusions)
    assert splits == ic.dataset()[0]


def test_reject_archive_traversal(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'; raw.mkdir()
    with tarfile.open(raw / 'images.tar.gz', 'w:gz') as t:
        content = b'bad'
        item = tarfile.TarInfo('../outside'); item.size = len(content)
        t.addfile(item, io.BytesIO(content))
    monkeypatch.setattr(ic, 'DATA', tmp_path)
    with pytest.raises(ValueError, match='Unsafe'):
        ic.download()
    assert not (tmp_path.parent / 'outside').exists()


def test_mobilenet_inference_uses_saved_model_without_download(tmp_path, monkeypatch):
    tf = pytest.importorskip('tensorflow')
    inputs = tf.keras.Input(shape=(128, 128, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid', kernel_initializer='zeros', bias_initializer='zeros')(x)
    tf.keras.Model(inputs, outputs).save(tmp_path / 'mobilenetv2.keras')
    monkeypatch.setattr(ic, 'MODELS', tmp_path)
    result = ic.predict(Image.new('L', (10, 10)), 'mobilenetv2')
    assert result['prediction'] == 'Dog'
    assert result['probabilities'] == pytest.approx({'Cat': .5, 'Dog': .5})


def test_all_three_test_models_are_reported():
    y = np.array(['Cat', 'Dog', 'Cat', 'Dog'])
    preds = {'hog_knn': y.copy(), 'hog_svm': np.array(['Dog', 'Dog', 'Cat', 'Dog']),
             'mobilenetv2': np.array(['Cat', 'Cat', 'Dog', 'Dog'])}
    rows = [{'name': str(i), 'path': f'{i}.jpg'} for i in range(4)]
    metrics, matrices, reports, examples = ic.test_predictions(y, preds, rows)
    assert set(metrics) == set(ic.MODEL_NAMES) == set(matrices) == set(reports) == set(examples)
    assert metrics['hog_knn']['accuracy'] == 1.0
    assert metrics['hog_svm']['accuracy'] == .75
    assert matrices['mobilenetv2']['matrix'] == [[1, 1], [1, 1]]
    assert not examples['hog_svm'][0]['correct']
    with pytest.raises(ValueError, match='same test rows'):
        ic.test_predictions(y, dict(preds, hog_knn=['Cat']), rows)


def test_selection_happens_before_test_and_freezes_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, 'MODELS', tmp_path / 'models')
    monkeypatch.setattr(ic, 'REPORTS', tmp_path / 'reports')
    w = ic.Workflow()
    w.models = {mid: object() for mid in ic.MODEL_NAMES}
    w.y = {'validation': np.array(['Cat', 'Dog'])}
    w.val_predictions = {'hog_knn': np.array(['Dog', 'Cat']), 'hog_svm': np.array(['Cat', 'Dog']),
                         'mobilenetv2': np.array(['Cat', 'Cat'])}
    for mid in ic.MODEL_NAMES: ic.model_path(mid).write_bytes(mid.encode())
    with pytest.raises(RuntimeError, match='Select and freeze'):
        w.evaluate()
    w.select()
    assert w.best == 'hog_svm'
    ic.model_path('hog_knn').write_bytes(b'modified')
    with pytest.raises(RuntimeError, match='changed'):
        w.evaluate()


def test_hog_cache_reuse_and_content_change(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, 'DATA', tmp_path)
    calls = []
    monkeypatch.setattr(ic, 'features', lambda rows: calls.append(rows) or np.array([[len(calls)]], dtype=np.float32))
    rows = [{'name': 'a', 'file_sha256': 'first'}]
    assert ic.cached_features(rows, 'train')[0, 0] == 1
    assert ic.cached_features(rows, 'train')[0, 0] == 1
    assert len(calls) == 1
    rows[0]['file_sha256'] = 'changed'
    assert ic.cached_features(rows, 'train')[0, 0] == 2
    # A corrupt cache is not trusted.
    for path in (tmp_path / 'cache').glob('*.npy'): path.write_bytes(b'broken')
    assert ic.cached_features(rows, 'train')[0, 0] == 3


def test_svm_tunes_without_probability_and_resumes(tmp_path, monkeypatch):
    import sklearn.model_selection as ms
    from sklearn.calibration import CalibratedClassifierCV
    monkeypatch.setattr(ic, 'MODELS', tmp_path / 'models')
    monkeypatch.setattr(ic, 'REPORTS', tmp_path / 'reports')
    original = ms.GridSearchCV
    def checked(estimator, *args, **kwargs):
        assert estimator.named_steps['svc'].probability is False
        return original(estimator, *args, **kwargs)
    monkeypatch.setattr(ms, 'GridSearchCV', checked)
    w = ic.Workflow()
    rng = np.random.RandomState(42)
    w.xtrain = rng.randn(42, 4); w.xval = rng.randn(6, 4)
    w.y = {'train': np.array(['Cat', 'Dog'] * 21)}
    w.run_key = 'synthetic'
    model = w.fit_classical('hog_svm')
    assert isinstance(model, CalibratedClassifierCV)
    assert len(w.tuning['hog_svm']) == 6
    assert model.predict_proba(w.xval).shape == (6, 2)
    w2 = ic.Workflow(resume=True)
    w2.run_key = 'synthetic'; w2.xval = w.xval
    w2.xtrain = w.xtrain; w2.y = w.y
    monkeypatch.setattr(ms, 'GridSearchCV', lambda *a, **k: pytest.fail('should restore completed model'))
    w2.fit_classical('hog_svm')
    assert np.array_equal(w.val_predictions['hog_svm'], w2.val_predictions['hog_svm'])
    assert w2._restore('hog_svm') is not None
    ic.model_path('hog_svm').write_bytes(b'corrupted')
    assert w2._restore('hog_svm') is None


def test_manual_archive_reuse_and_corruption_detection(tmp_path, monkeypatch, capsys):
    raw = tmp_path / 'manual'; raw.mkdir()
    def archive(name, files):
        with tarfile.open(raw / name, 'w:gz') as t:
            for path, data in files.items():
                item = tarfile.TarInfo(path); item.size = len(data)
                t.addfile(item, io.BytesIO(data))
    archive('images.tar.gz', {'images/a.jpg': b'image'})
    archive('annotations.tar.gz', {'annotations/trainval.txt': b'a', 'annotations/test.txt': b'b'})
    monkeypatch.setattr(ic, 'DATA', tmp_path / 'data')
    ic.download(raw)
    assert (ic.DATA / 'extracted/images/a.jpg').read_bytes() == b'image'
    ic.download(raw)
    assert 'Reusing verified' in capsys.readouterr().out
    (ic.DATA / 'extracted/images/a.jpg').write_bytes(b'tampered')
    ic.download(raw)
    assert (ic.DATA / 'extracted/images/a.jpg').read_bytes() == b'image'


def _notebook_structure(notebook):
    """Cell types and cell sources in order, tolerating list- or str-valued sources."""
    structure = []
    for cell in notebook['cells']:
        source = cell['source']
        structure.append((cell['cell_type'], source if isinstance(source, str) else ''.join(source)))
    return structure


def test_notebook_sections_and_schema():
    """The image notebook keeps the A3 schema in both supported states.

    A clean checkout holds the unexecuted source notebook; after the owner-local handoff is
    installed the same path holds the executed copy.  Both must match the immutable A3
    notebook cell for cell, with no half-executed or failed cells.
    """
    import nbformat
    from notebook_reference import immutable_notebook

    source = immutable_notebook()
    nb = nbformat.read('notebooks/03_Image_Classification.ipynb', as_version=4)
    nbformat.validate(nb)
    headings = '\n'.join(c.source for c in nb.cells if c.cell_type == 'markdown')
    for i in range(1, 16):
        assert f'## {i}. ' in headings

    assert _notebook_structure(json.loads(nbformat.writes(nb))) == _notebook_structure(source)
    code = [c for c in nb.cells if c.cell_type == 'code']
    source_code = [c for c in source['cells'] if c['cell_type'] == 'code']
    assert len(code) == len(source_code) == 15

    executed = [c for c in code if c.execution_count is not None]
    # Either the unexecuted source notebook or the fully executed installed copy.
    assert len(executed) in (0, 15)
    for cell in executed:
        assert isinstance(cell.execution_count, int) and cell.execution_count > 0
    for cell in code:
        assert not [o for o in cell.get('outputs', []) if o.get('output_type') == 'error']


def test_external_results_record_failures_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, 'check_hashes', lambda: {})
    monkeypatch.setattr(ic, 'predict', lambda im, mid: {'model_id': mid, 'prediction': 'Dog', 'probabilities': {'Cat': .2, 'Dog': .8}})
    image = tmp_path / 'cat.png'; Image.new('RGB', (8, 8)).save(image)
    output = tmp_path / 'external.json'
    ic.external([image], output, ['Cat'], 'synthetic', 'test only')
    import json
    result = json.loads(output.read_text())
    assert result['images'][0]['truth'] == 'Cat'
    assert len(result['images'][0]['predictions']) == 3
    assert all(not p['correct'] for p in result['images'][0]['predictions'])
    with pytest.raises(ValueError, match='one truth label'):
        ic.external([image], output, ['Cat', 'Dog'])


def test_all_model_evaluation_uses_one_shared_test_partition(tmp_path, monkeypatch):
    monkeypatch.setattr(ic, 'MODELS', tmp_path / 'models')
    monkeypatch.setattr(ic, 'REPORTS', tmp_path / 'reports')
    w = ic.Workflow()
    class Classical:
        def predict(self, x): return np.array(['Cat', 'Dog'])
    class Neural:
        def predict(self, x, **kwargs): return np.array([[.8], [.9]])
    w.models = {'hog_knn': Classical(), 'hog_svm': Classical(), 'mobilenetv2': Neural()}
    w.y = {'validation': np.array(['Cat', 'Dog']), 'test': np.array(['Cat', 'Dog'])}
    w.val_predictions = {mid: np.array(['Cat', 'Dog']) for mid in ic.MODEL_NAMES}
    w.splits = {'test': [{'name': 'one', 'path': '1'}, {'name': 'two', 'path': '2'}]}
    for mid in ic.MODEL_NAMES: ic.model_path(mid).write_bytes(mid.encode())
    calls = []
    monkeypatch.setattr(ic, 'cached_features', lambda rows, split: calls.append((rows, split)) or np.zeros((2, 2)))
    monkeypatch.setattr(ic, 'image_arrays', lambda rows: np.zeros((len(rows), 2)))
    w.select(); results = w.evaluate()
    assert calls == [(w.splits['test'], 'test')]
    assert set(results) == set(ic.MODEL_NAMES)
    assert results['hog_knn']['accuracy'] == 1 and results['mobilenetv2']['accuracy'] == .5
    assert all(len(examples) == 2 for examples in w.examples.values())


def test_mobilenet_architecture_serializes_without_pretrained_download(tmp_path):
    tf = pytest.importorskip('tensorflow')
    inputs = tf.keras.Input(shape=(128, 128, 3))
    z = tf.keras.layers.RandomFlip('horizontal')(inputs)
    z = tf.keras.applications.mobilenet_v2.preprocess_input(z)
    backbone = tf.keras.applications.MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights=None)
    backbone.trainable = False
    z = backbone(z, training=False)
    z = tf.keras.layers.GlobalAveragePooling2D()(z)
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(1, activation='sigmoid')(z))
    path = tmp_path / 'test.keras'; model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    x = np.zeros((1, 128, 128, 3), dtype=np.uint8)
    np.testing.assert_allclose(model(x, training=False), restored(x, training=False), rtol=1e-5, atol=1e-6)


def test_reports_include_every_requested_field(tmp_path, monkeypatch):
    import json
    import joblib
    tf = pytest.importorskip('tensorflow')
    monkeypatch.setattr(ic, 'MODELS', tmp_path / 'models')
    monkeypatch.setattr(ic, 'REPORTS', tmp_path / 'reports')
    w = ic.Workflow()
    class Classical:
        def predict(self, x): return np.array(['Cat', 'Dog'])[:len(x)]
    class Neural:
        def predict(self, x, **kwargs): return np.array([[.1], [.9]])[:len(x)]
    w.models = {'hog_knn': Classical(), 'hog_svm': Classical(), 'mobilenetv2': Neural()}
    w.y = {'validation': np.array(['Cat', 'Dog']), 'test': np.array(['Cat', 'Dog'])}
    w.val_predictions = {mid: np.array(['Cat', 'Dog']) for mid in ic.MODEL_NAMES}
    w.splits = {'validation': [{'name': 'v1'}, {'name': 'v2'}], 'test': [{'name': 't1', 'path': '1'}, {'name': 't2', 'path': '2'}]}
    w.xval = np.zeros((2, 2))
    w.info = {'class_distribution': {'train': {'Cat': 1, 'Dog': 1}}, 'breed_distribution': {}, 'dimensions': {}}
    w.gallery = []; w.curves = [{'epoch': 1, 'train_loss': 1., 'val_loss': 2., 'train_accuracy': .5, 'val_accuracy': .5}]
    w.tuning = {'hog_knn': [], 'hog_svm': []}
    for mid in ic.MODEL_NAMES: ic.model_path(mid).write_bytes(mid.encode())
    monkeypatch.setattr(ic, 'cached_features', lambda rows, split: np.zeros((2, 2)))
    monkeypatch.setattr(ic, 'image_arrays', lambda rows: np.zeros((len(rows), 2)))
    monkeypatch.setattr(joblib, 'load', lambda path: Classical())
    monkeypatch.setattr(tf.keras.models, 'load_model', lambda path, **kwargs: Neural())
    w.select(); w.evaluate(); w.save_reports()
    metrics = json.loads((ic.REPORTS / 'metrics.json').read_text())
    charts = json.loads((ic.REPORTS / 'charts.json').read_text())
    evaluation = json.loads((ic.REPORTS / 'evaluation.json').read_text())
    assert {m['id'] for m in metrics['models']} == set(ic.MODEL_NAMES)
    assert all(m['metrics']['accuracy'] == 1 for m in metrics['models'])
    assert set(charts['confusion_matrices']) == set(ic.MODEL_NAMES)
    assert {'class_distribution', 'breed_distribution', 'image_dimension_statistics', 'learning_curves', 'tuning_comparison', 'gallery', 'prediction_examples'} <= charts.keys()
    assert charts['learning_curves']['mobilenetv2'] == [{'epoch': 1, 'train_loss': 1., 'val_loss': 2., 'train_accuracy': .5, 'val_accuracy': .5}]
    assert set(evaluation['classification_reports']) == set(ic.MODEL_NAMES)
    assert set(ic.check_hashes()) == {ic.model_path(mid).name for mid in ic.MODEL_NAMES}


def test_learning_curve_schema_uses_measured_history():
    history = {'accuracy': [.2, .7], 'val_accuracy': [.3, .6],
               'loss': [1.2, .5], 'val_loss': [1.3, .8]}
    records = ic.learning_curve_records(history)
    assert records == [{'epoch': 1, 'train_accuracy': .2, 'val_accuracy': .3,
                        'train_loss': 1.2, 'val_loss': 1.3},
                       {'epoch': 2, 'train_accuracy': .7, 'val_accuracy': .6,
                        'train_loss': .5, 'val_loss': .8}]
    assert ic.learning_curve_records({k: [] for k in history}) == []
