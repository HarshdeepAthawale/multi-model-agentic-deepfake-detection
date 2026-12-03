"""ONNX inference, face cropping and class-activation heatmaps. No PyTorch needed.

The model is the trained EfficientNet-B0 (real vs fake faces) exported with tools/export_onnx.py. Preprocessing
matches the training notebook's validation transform: resize to 224x224, scale to 0-1, ImageNet mean/std.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "efficientnet_b0_deepfake.onnx"
CAM_PATH = HERE / "models" / "cam_weights.json"

CLASS_NAMES = ("fake", "real")  # index 0 = fake, 1 = real (ImageFolder is alphabetical)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 array of shape (1, 3, 224, 224)."""
    arr = np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((arr - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)


def crop_face(img: Image.Image, pad: float = 0.3):
    """Crop the largest detected face with some padding. Returns (image, face_found)."""
    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    min_side = max(30, min(gray.shape) // 8)
    faces = _CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    if len(faces) == 0:
        return img, False
    x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    px, py = int(w * pad), int(h * pad)
    box = (max(0, x - px), max(0, y - py), min(img.width, x + w + px), min(img.height, y + h + py))
    return img.crop(box), True


class Detector:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(MODEL_PATH), opts, providers=["CPUExecutionProvider"])
        cam = json.loads(CAM_PATH.read_text())
        self.cam_weights = np.asarray(cam["weights"], dtype=np.float32)  # (2, 1280)

    def predict(self, images):
        """Returns (fake probability per image, last feature maps of shape (N, 1280, 7, 7))."""
        batch = np.concatenate([preprocess(i) for i in images])
        logits, feats = self.session.run(None, {"input": batch})
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return probs[:, 0], feats

    def heatmap(self, feat: np.ndarray, class_idx: int) -> np.ndarray:
        """Class-activation map (224x224, 0-1) for one image's feature map.

        With global average pooling before the classifier, Grad-CAM reduces to weighting the feature
        channels by the classifier weights of the chosen class, so no gradients are needed.
        """
        cam = np.maximum(np.tensordot(self.cam_weights[class_idx], feat, axes=(0, 0)), 0)
        cam = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = img.convert("RGB").resize((224, 224))
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return Image.blend(base, Image.fromarray(heat), alpha)
