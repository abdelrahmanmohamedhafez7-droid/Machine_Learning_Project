import io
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
