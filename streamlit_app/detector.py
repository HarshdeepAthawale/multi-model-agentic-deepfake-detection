"""Inference helpers for the SENTINEL Streamlit demo.

EfficientNet-B0 (ImageNet init, fine-tuned) classifying a face image as fake or real.
Preprocessing matches the training notebook's validation transform exactly.
"""
import os
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Some virtualised ARM CPUs (e.g. Docker on Apple/Windows ARM) crash in oneDNN depthwise
# convolutions. Set DISABLE_MKLDNN=1 there; it is unnecessary on normal x86 hosts.
torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", "2"))))
if os.environ.get("DISABLE_MKLDNN") == "1":
    torch.backends.nnpack.enabled = False
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False

CLASS_NAMES = ["fake", "real"]  # ImageFolder is alphabetical: fake = 0, real = 1
HERE = Path(__file__).resolve().parent

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def candidate_paths():
    env = os.environ.get("STREAMLIT_MODEL_PATH")
    paths = [Path(env)] if env else []
    paths += [
        HERE / "best_deepfake_model.pth",
        HERE.parent / "ml-service" / "model" / "best_deepfake_model.pth",
    ]
    return paths


def find_weights(model_url=None):
    """Return the path to the trained weights, downloading them from model_url if needed."""
    for p in candidate_paths():
        # A Git LFS pointer is a tiny text file, not real weights: skip it.
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    if model_url:
        dest = HERE / "best_deepfake_model.pth"
        urllib.request.urlretrieve(model_url, dest)
        return dest
    return None


def load_model(weights_path):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess(img: Image.Image) -> torch.Tensor:
    return _TRANSFORM(img.convert("RGB"))


def predict(model, img: Image.Image) -> dict:
    """Return {'fake': p, 'real': 1 - p} for one PIL image."""
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return {"fake": float(probs[0]), "real": float(probs[1])}


def verdict(p_fake: float) -> str:
    """SENTINEL thresholds: >=75% deepfake, 40-74% suspicious, <40% authentic."""
    if p_fake >= 0.75:
        return "DEEPFAKE"
    if p_fake >= 0.40:
        return "SUSPICIOUS"
    return "AUTHENTIC"


def grad_cam(model, img: Image.Image, class_idx=None):
    """Grad-CAM heatmap (224x224, values 0-1) for the predicted (or given) class."""
    x = preprocess(img).unsqueeze(0)
    store = {}
    layer = model.features[-1]

    def fwd(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(fwd)
    try:
        model.zero_grad()
        out = model(x)
        if class_idx is None:
            class_idx = int(out.argmax(1))
        out[0, class_idx].backward()
    finally:
        handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy()


def overlay(img: Image.Image, cam, alpha: float = 0.45) -> Image.Image:
    from matplotlib import colormaps

    base = img.convert("RGB").resize((224, 224))
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype("uint8")
    return Image.blend(base, Image.fromarray(heat), alpha)
