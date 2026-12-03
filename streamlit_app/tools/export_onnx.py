"""One-off: export the trained EfficientNet-B0 to ONNX so the Streamlit app needs no PyTorch.

Outputs (written to <out_dir>):
  efficientnet_b0_deepfake.onnx  -> inputs: input (N,3,224,224); outputs: logits (N,2), features (N,1280,7,7)
  cam_weights.json               -> classifier weights, used to build class-activation heatmaps

Usage:  python export_onnx.py <best_deepfake_model.pth> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

# Some virtualised ARM CPUs crash in oneDNN depthwise convs; harmless elsewhere.
torch.set_num_threads(1)
torch.backends.nnpack.enabled = False
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

weights, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load(weights, map_location="cpu"))
model.eval()


class Wrapper(nn.Module):
    """Returns the logits and the last feature map (for CAM heatmaps)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        feats = self.m.features(x)
        logits = self.m.classifier(torch.flatten(self.m.avgpool(feats), 1))
        return logits, feats


wrapped = Wrapper(model).eval()
onnx_path = out_dir / "efficientnet_b0_deepfake.onnx"
kwargs = dict(
    input_names=["input"],
    output_names=["logits", "features"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}},
    opset_version=17,
)
dummy = torch.randn(1, 3, 224, 224)
try:
    torch.onnx.export(wrapped, dummy, str(onnx_path), dynamo=False, **kwargs)
except TypeError:  # older torch without the dynamo flag
    torch.onnx.export(wrapped, dummy, str(onnx_path), **kwargs)

fc = model.classifier[1]
(out_dir / "cam_weights.json").write_text(json.dumps({
    "weights": fc.weight.detach().numpy().tolist(),
    "bias": fc.bias.detach().numpy().tolist(),
}))
print("wrote", onnx_path, onnx_path.stat().st_size, "bytes")

# --- parity check: ONNX Runtime must match PyTorch ---
import onnxruntime as ort

sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
x = torch.randn(4, 3, 224, 224)
with torch.no_grad():
    ref_logits, ref_feats = wrapped(x)
logits, feats = sess.run(None, {"input": x.numpy()})
print("max |logits diff| :", float(np.abs(logits - ref_logits.numpy()).max()))
print("max |features diff|:", float(np.abs(feats - ref_feats.numpy()).max()))
print("feature map shape :", feats.shape)
