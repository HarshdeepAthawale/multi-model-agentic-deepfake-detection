"""
Kaggle EfficientNet-B0 ensemble model.

Replicates the architecture from the Kaggle notebook
  https://www.kaggle.com/code/hrushikeshawate22/deepfake-ipynb
  model = models.efficientnet_b0(weights="DEFAULT")
  model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

The notebook fine-tunes on xhlulu/140k-real-and-fake-faces and saves
`best_deepfake_model.pth` (state_dict). Class order from ImageFolder on
real-vs-fake/{train,valid} is alphabetical: ['fake', 'real'] -> fake == index 0.

Enable by setting env vars:
  KAGGLE_MODEL_ENABLED=true
  KAGGLE_MODEL_PATH=/app/model/best_deepfake_model.pth   (optional; falls back to /app/model/best_deepfake_model.pth)
  ML_KAGGLE_WEIGHT=0.5   (blend weight vs the HuggingFace pipeline, used in app.py)

If no trained .pth is found the module reports unavailable and app.py skips it,
so the service behaves exactly as before.
"""

import os
import logging
import threading

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

logger = logging.getLogger(__name__)

_MODEL = None
_LOCK = threading.Lock()
_DEVICE = None

# ImageNet normalization (matches the notebook's val_transform)
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def _get_device():
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return _DEVICE


def _candidate_paths():
    env_path = os.environ.get('KAGGLE_MODEL_PATH')
    cands = []
    if env_path:
        cands.append(env_path)
    cands.append('/app/model/best_deepfake_model.pth')
    cands.append(os.path.join(os.path.dirname(__file__), 'best_deepfake_model.pth'))
    return cands


def is_kaggle_model_enabled():
    return os.environ.get('KAGGLE_MODEL_ENABLED', 'false').lower() == 'true'


def is_kaggle_model_available():
    """True only when enabled AND a trained state_dict file exists."""
    if not is_kaggle_model_enabled():
        return False
    return any(os.path.exists(p) for p in _candidate_paths())


def load_kaggle_model():
    """
    Build EfficientNet-B0 with a 2-class head and load the fine-tuned state_dict.
    Singleton; thread-safe.
    """
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL

        device = _get_device()
        model = models.efficientnet_b0(weights=None)  # build architecture; weights loaded from .pth
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

        path = next((p for p in _candidate_paths() if os.path.exists(p)), None)
        if path is None:
            logger.warning('[KAGGLE_MODEL] No best_deepfake_model.pth found; model not loaded')
            return None

        state = torch.load(path, map_location=device)
        # state_dict may be wrapped
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()
        _MODEL = model
        logger.info(f'[KAGGLE_MODEL] Loaded EfficientNet-B0 from {path} on {device}')
        return _MODEL


@torch.no_grad()
def run_kaggle_inference(pil_images):
    """
    Run the Kaggle EfficientNet-B0 on a list of PIL images.

    Returns:
        list[float]: fake probability (class index 0) per image, in [0, 1].
    """
    model = load_kaggle_model()
    if model is None:
        return None

    if isinstance(pil_images, Image.Image):
        pil_images = [pil_images]

    device = _get_device()
    batch = torch.stack([_TRANSFORM(img.convert('RGB')) for img in pil_images]).to(device)

    logits = model(batch)
    probs = torch.softmax(logits, dim=1)[:, 0]  # index 0 == 'fake' (ImageFolder alphabetical)
    return probs.detach().cpu().tolist()
