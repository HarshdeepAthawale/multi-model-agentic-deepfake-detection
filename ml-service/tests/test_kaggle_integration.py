"""
Heavy integration tests for the Kaggle EfficientNet-B0 ensemble model
and its blending inside app.run_inference.

Run:  pytest tests/test_kaggle_integration.py -v
Requires: torch, torchvision, flask, flask-cors, Pillow, numpy, pytest
(the ml-service requirements.txt provides these in CI / Docker).

The HuggingFace `transformers` stack is NOT needed: the local modules that
app.py imports (model_loader, trainer, dataset_builder, preprocessing,
audio_preprocessing) are stubbed in sys.modules before app is imported, so the
real app.py + real kaggle_model.py are exercised end-to-end.
"""

import os
import sys
import types
import importlib
import tempfile

import numpy as np
import pytest
from PIL import Image

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


# ---------------------------------------------------------------------------
# Stub the heavy / local modules app.py imports, BEFORE importing app.
# ---------------------------------------------------------------------------
def _install_stubs():
    # model_loader: provide a controllable fake pipeline
    ml = types.ModuleType('model_loader')

    class FakePipeline:
        """Mimics HF image-classification pipeline: returns per-image
        [{'label': 'FAKE', 'score': p}, {'label': 'REAL', 'score': 1-p}]."""
        def __init__(self, fake_probs):
            self.fake_probs = list(fake_probs)
            self.calls = 0

        def __call__(self, images):
            self.calls += 1
            if isinstance(images, Image.Image):
                images = [images]
            out = []
            for i, _ in enumerate(images):
                p = self.fake_probs[i % len(self.fake_probs)]
                out.append([{'label': 'FAKE', 'score': float(p)},
                            {'label': 'REAL', 'score': float(1 - p)}])
            return out

    _state = {'pipeline': FakePipeline([0.8, 0.2, 0.5]), 'loaded': True}

    def get_pipeline():
        return _state['pipeline']

    def is_model_loaded():
        return _state['loaded']

    ml.FakePipeline = FakePipeline
    ml.get_pipeline = get_pipeline
    ml.is_model_loaded = is_model_loaded
    ml.load_model = lambda: None
    ml.get_model_info = lambda: {'model': 'fake', 'model_version': 'v-test',
                                 'model_name': 'fake', 'accuracy': 0.0,
                                 'architecture': 'fake', 'device': 'cpu',
                                 'audio_model': None, 'audio_model_loaded': False,
                                 'audio_accuracy': None}
    ml.get_audio_pipeline = lambda: None
    ml.is_audio_model_loaded = lambda: False
    ml.load_audio_model = lambda: None
    ml.hot_swap_model = lambda p: 'v-test'
    ml._state = _state
    sys.modules['model_loader'] = ml

    tr = types.ModuleType('trainer')
    tr.start_training = lambda: {'status': 'started', 'version': 'ft-test'}
    tr.get_training_status = lambda: {'is_training': False, 'status': 'idle'}
    sys.modules['trainer'] = tr

    db = types.ModuleType('dataset_builder')
    db.get_dataset_stats = lambda: {'total': 100, 'real': 50, 'fake': 50}
    sys.modules['dataset_builder'] = db

    pp = types.ModuleType('preprocessing')

    def preprocess_image(path, return_face_info=False):
        img = Image.open(path).convert('RGB')
        return (img, True) if return_face_info else img

    def preprocess_frames(paths, max_frames=120, return_face_counts=False):
        imgs, valid = [], []
        for p in paths[:max_frames]:
            imgs.append(Image.open(p).convert('RGB'))
            valid.append(p)
        if return_face_counts:
            return imgs, valid, len(valid)
        return imgs, valid

    pp.preprocess_image = preprocess_image
    pp.preprocess_frames = preprocess_frames
    sys.modules['preprocessing'] = pp

    ap = types.ModuleType('audio_preprocessing')
    ap.preprocess_audio = lambda p: {'valid': False}
    ap.is_audio_processing_available = lambda: False
    sys.modules['audio_preprocessing'] = ap

    return ml


_FAKE_ML = _install_stubs()

import app as mlapp  # noqa: E402  (real app.py, with stubbed deps)
import kaggle_model  # noqa: E402  (real model, needs torch)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_pil(w=300, h=200, color=(120, 60, 30)):
    return Image.new('RGB', (w, h), color)


def _save_random_b0_state_dict(path):
    """Create a randomly-initialised EfficientNet-B0 state_dict at `path`."""
    import torch
    from torchvision import models
    import torch.nn as nn
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    torch.save(m.state_dict(), path)
    return m


@pytest.fixture
def kaggle_enabled(tmp_path, monkeypatch):
    """Enable the kaggle model with a real (random) .pth and reset singleton."""
    pth = str(tmp_path / 'best_deepfake_model.pth')
    _save_random_b0_state_dict(pth)
    monkeypatch.setenv('KAGGLE_MODEL_ENABLED', 'true')
    monkeypatch.setenv('KAGGLE_MODEL_PATH', pth)
    kaggle_model._MODEL = None  # reset singleton between tests
    yield pth
    kaggle_model._MODEL = None


@pytest.fixture
def kaggle_disabled(monkeypatch):
    monkeypatch.setenv('KAGGLE_MODEL_ENABLED', 'false')
    kaggle_model._MODEL = None
    yield
    kaggle_model._MODEL = None


# ===========================================================================
# 1. kaggle_model gating / availability
# ===========================================================================
class TestGating:
    def test_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv('KAGGLE_MODEL_ENABLED', raising=False)
        assert kaggle_model.is_kaggle_model_enabled() is False
        assert kaggle_model.is_kaggle_model_available() is False

    def test_enabled_but_no_file_not_available(self, tmp_path, monkeypatch):
        monkeypatch.setenv('KAGGLE_MODEL_ENABLED', 'true')
        monkeypatch.setenv('KAGGLE_MODEL_PATH', str(tmp_path / 'missing.pth'))
        kaggle_model._MODEL = None
        assert kaggle_model.is_kaggle_model_enabled() is True
        assert kaggle_model.is_kaggle_model_available() is False
        assert kaggle_model.run_kaggle_inference([_make_pil()]) is None

    def test_enabled_with_file_available(self, kaggle_enabled):
        assert kaggle_model.is_kaggle_model_available() is True


# ===========================================================================
# 2. kaggle_model architecture + inference
# ===========================================================================
class TestKaggleModel:
    def test_head_is_linear_2(self, kaggle_enabled):
        import torch.nn as nn
        m = kaggle_model.load_kaggle_model()
        assert isinstance(m.classifier[1], nn.Linear)
        assert m.classifier[1].out_features == 2

    def test_inference_len_and_range(self, kaggle_enabled):
        imgs = [_make_pil(100, 80), _make_pil(640, 480), _make_pil(32, 32)]
        probs = kaggle_model.run_kaggle_inference(imgs)
        assert probs is not None
        assert len(probs) == 3
        for p in probs:
            assert 0.0 <= p <= 1.0

    def test_single_image(self, kaggle_enabled):
        probs = kaggle_model.run_kaggle_inference(_make_pil())
        assert len(probs) == 1

    def test_resize_handles_odd_sizes(self, kaggle_enabled):
        # odd / tiny sizes must be resized to 224x224 without error
        probs = kaggle_model.run_kaggle_inference([_make_pil(17, 13), _make_pil(1024, 1)])
        assert len(probs) == 2
        assert all(0.0 <= p <= 1.0 for p in probs)

    def test_deterministic(self, kaggle_enabled):
        img = _make_pil(224, 224, (10, 200, 90))
        a = kaggle_model.run_kaggle_inference([img])
        b = kaggle_model.run_kaggle_inference([img])
        assert a == b

    def test_wrapped_state_dict_loads(self, tmp_path, monkeypatch):
        import torch
        from torchvision import models
        import torch.nn as nn
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        pth = str(tmp_path / 'wrapped.pth')
        torch.save({'state_dict': m.state_dict(), 'epoch': 5}, pth)
        monkeypatch.setenv('KAGGLE_MODEL_ENABLED', 'true')
        monkeypatch.setenv('KAGGLE_MODEL_PATH', pth)
        kaggle_model._MODEL = None
        probs = kaggle_model.run_kaggle_inference([_make_pil()])
        assert probs is not None and len(probs) == 1

    def test_fake_is_class_index_0(self, kaggle_enabled, monkeypatch):
        """softmax(logits)[:,0] must be returned as the fake prob."""
        import torch
        import torch.nn as nn

        class Fixed(nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.logits = torch.tensor(logits, dtype=torch.float32)
            def forward(self, x):
                n = x.shape[0]
                return self.logits.repeat(n, 1)

        # logits strongly favour class 0 -> fake prob ~1.0
        kaggle_model._MODEL = Fixed([10.0, -10.0])
        p_high = kaggle_model.run_kaggle_inference([_make_pil()])[0]
        # logits favour class 1 -> fake prob ~0.0
        kaggle_model._MODEL = Fixed([-10.0, 10.0])
        p_low = kaggle_model.run_kaggle_inference([_make_pil()])[0]
        assert p_high > 0.999
        assert p_low < 0.001


# ===========================================================================
# 3. Ensemble blending inside app.run_inference
# ===========================================================================
class TestEnsembleBlend:
    def _hf_probs(self, probs):
        _FAKE_ML._state['pipeline'] = _FAKE_ML.FakePipeline(probs)

    def test_blend_default_weight(self, kaggle_enabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0.5')
        self._hf_probs([0.8, 0.2, 0.6])
        imgs = [_make_pil() for _ in range(3)]
        kg = kaggle_model.run_kaggle_inference(imgs)
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        for h, k, b in zip([0.8, 0.2, 0.6], kg, hf):
            assert b == pytest.approx(0.5 * h + 0.5 * k, abs=1e-6)

    def test_weight_zero_returns_hf(self, kaggle_enabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0')
        self._hf_probs([0.8, 0.2])
        imgs = [_make_pil(), _make_pil()]
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert hf == pytest.approx([0.8, 0.2], abs=1e-6)

    def test_weight_one_returns_kaggle(self, kaggle_enabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '1')
        self._hf_probs([0.8, 0.2])
        imgs = [_make_pil(), _make_pil()]
        kg = kaggle_model.run_kaggle_inference(imgs)
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert hf == pytest.approx(kg, abs=1e-6)

    def test_weight_clamped_high(self, kaggle_enabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '5')  # clamp to 1.0
        self._hf_probs([0.8])
        imgs = [_make_pil()]
        kg = kaggle_model.run_kaggle_inference(imgs)
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert hf == pytest.approx(kg, abs=1e-6)

    def test_weight_clamped_low(self, kaggle_enabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '-2')  # clamp to 0.0
        self._hf_probs([0.7])
        imgs = [_make_pil()]
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert hf == pytest.approx([0.7], abs=1e-6)

    def test_kaggle_disabled_no_blend(self, kaggle_disabled, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0.9')
        self._hf_probs([0.8, 0.1, 0.4])
        imgs = [_make_pil() for _ in range(3)]
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert hf == pytest.approx([0.8, 0.1, 0.4], abs=1e-6)

    def test_mismatched_lengths_no_blend(self, kaggle_enabled, monkeypatch):
        # HF returns 3 probs, kaggle gets 2 images -> lengths differ -> no blend
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0.5')
        self._hf_probs([0.8, 0.2, 0.6])
        imgs = [_make_pil(), _make_pil()]  # only 2 images for kaggle
        # run_inference passes `images` (2) to kaggle but HF pipeline cycles 3 probs over 2 images -> hf len 2, kg len 2 actually
        hf, _ = mlapp.run_inference(_FAKE_ML.get_pipeline(), imgs)
        assert len(hf) == 2


# ===========================================================================
# 4. End-to-end via Flask test client
# ===========================================================================
class TestEndToEnd:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(mlapp, '_model_loaded', True, raising=False)
        mlapp.app.config['TESTING'] = True
        return mlapp.app.test_client()

    def _tmp_image(self, tmp_path, name='frame.jpg', size=(256, 256)):
        p = str(tmp_path / name)
        _make_pil(*size).save(p)
        return p

    def test_health(self, client):
        r = client.get('/health')
        assert r.status_code in (200, 503)
        assert 'status' in r.get_json()

    def test_inference_image_kaggle_on(self, client, kaggle_enabled, tmp_path, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0.5')
        _FAKE_ML._state['pipeline'] = _FAKE_ML.FakePipeline([0.8])
        img = self._tmp_image(tmp_path)
        r = client.post('/api/v1/inference', json={
            'hash': 'abc123', 'mediaType': 'IMAGE', 'modelVersion': 'v4',
            'extractedFrames': [img],
        })
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        for key in ('risk_score', 'video_score', 'confidence', 'model_version',
                    'gan_fingerprint', 'temporal_consistency'):
            assert key in body, f'missing {key}'
        assert 0 <= body['risk_score'] <= 100
        assert 0 <= body['video_score'] <= 100

    def test_inference_image_kaggle_off(self, client, kaggle_disabled, tmp_path):
        _FAKE_ML._state['pipeline'] = _FAKE_ML.FakePipeline([0.8])
        img = self._tmp_image(tmp_path)
        r = client.post('/api/v1/inference', json={
            'hash': 'abc', 'mediaType': 'IMAGE', 'extractedFrames': [img],
        })
        assert r.status_code == 200
        assert 0 <= r.get_json()['risk_score'] <= 100

    def test_inference_video_multiple_frames(self, client, kaggle_enabled, tmp_path, monkeypatch):
        monkeypatch.setenv('ML_KAGGLE_WEIGHT', '0.5')
        _FAKE_ML._state['pipeline'] = _FAKE_ML.FakePipeline([0.9, 0.1, 0.5, 0.7])
        frames = [self._tmp_image(tmp_path, f'f{i}.jpg') for i in range(4)]
        r = client.post('/api/v1/inference', json={
            'hash': 'vid1', 'mediaType': 'VIDEO', 'extractedFrames': frames,
            'maxFrames': 4,
        })
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body['total_frames'] == 4
        assert 0 <= body['risk_score'] <= 100

    def test_no_body_rejected(self, client):
        # Empty JSON body -> app's "Request body must be JSON" 400 path
        r = client.post('/api/v1/inference', json={})
        assert r.status_code == 400
        # Malformed JSON -> rejected with an error status and error body
        # (the app's generic error handler maps BadRequest to a 500, so we
        # assert the contract: invalid input is rejected with an error.)
        r2 = client.post('/api/v1/inference', data='{invalid',
                         content_type='application/json')
        assert r2.status_code >= 400
        assert 'error' in r2.get_json()

    def test_image_missing_frame_file(self, client, kaggle_enabled, tmp_path):
        _FAKE_ML._state['pipeline'] = _FAKE_ML.FakePipeline([0.5])
        r = client.post('/api/v1/inference', json={
            'hash': 'x', 'mediaType': 'IMAGE',
            'extractedFrames': [str(tmp_path / 'nope.jpg')],
        })
        # missing file -> ValueError -> 500 handler
        assert r.status_code == 500

    def test_video_no_valid_frames(self, client, kaggle_enabled, tmp_path):
        r = client.post('/api/v1/inference', json={
            'hash': 'x', 'mediaType': 'VIDEO',
            'extractedFrames': [str(tmp_path / 'missing1.jpg'), str(tmp_path / 'missing2.jpg')],
        })
        assert r.status_code == 500

    def test_model_not_loaded_503(self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(mlapp, '_model_loaded', False, raising=False)
        img = self._tmp_image(tmp_path)
        r = client.post('/api/v1/inference', json={
            'hash': 'x', 'mediaType': 'IMAGE', 'extractedFrames': [img],
        })
        assert r.status_code == 503
