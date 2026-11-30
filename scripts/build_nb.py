#!/usr/bin/env python
"""Build SENTINEL_EfficientNetB0_Training.ipynb — the from-scratch EfficientNet-B0
deepfake classifier training notebook (matches the project report exactly)."""
import json, os

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                       "outputs": [], "source": src.splitlines(keepends=True)}

cells = [
md("""# SENTINEL — Deepfake Detection: EfficientNet-B0 (Trained From Scratch)
**Course:** UML501 — Machine Learning | **Authors:** Harshdeep Athawale (1024031062) & Girikshit (1024031056)

This notebook trains a **binary real/fake face classifier from scratch** using **EfficientNet-B0** on the
**140k Real and Fake Faces** dataset (100k train / 20k valid / 20k test, 50/50 real/fake).

**Recipe (matches the project report):**
- Backbone: torchvision `efficientnet_b0` (ImageNet init) with classifier head replaced by `nn.Linear(1280, 2)`
- Input: 224×224 RGB, ImageNet normalisation
- Augmentation: RandomHorizontalFlip(0.5), RandomRotation(15°), RandomAffine, ColorJitter
- Optimizer: Adam lr=1e-3 | Scheduler: CosineAnnealingLR | Loss: CrossEntropyLoss
- Batch: 32 | Epochs: ≤150 | **Early stopping patience = 7** (best checkpoint → `best_deepfake_model.pth`)
- Labels: `ImageFolder` alphabetical → **`fake` = index 0, `real` = index 1**

**Expected result:** ~99.8% test accuracy (see report §6)."""),

md("## 1. Setup"),

code("""import os, time, random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Reproducibility
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
print(f'Device: {device}')"""),

md("## 2. Dataset — 140k Real and Fake Faces\n"
    "Works on Kaggle (`xhlulu/140k-real-and-fake-faces` attached) or a local/Colab copy of `real_vs_fake/real-vs-fake`."),

code("""# ---- locate dataset root ----
CANDIDATES = [
    '/kaggle/input/datasets/xhlulu/140k-real-and-fake-faces/real_vs_fake/real-vs-fake',
    '/kaggle/input/140k-real-and-fake-faces/real_vs_fake/real-vs-fake',
    '/content/dataset/real_vs_fake/real-vs-fake',
    './real_vs_fake/real-vs-fake',           # local run
]
DATA_ROOT = None
for c in CANDIDATES:
    if os.path.isdir(os.path.join(c, 'train')):
        DATA_ROOT = c; break
assert DATA_ROOT, 'Dataset not found. Attach the 140k dataset or set DATA_ROOT manually.'
print('Dataset root:', DATA_ROOT)

TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
VALID_DIR = os.path.join(DATA_ROOT, 'valid')
TEST_DIR  = os.path.join(DATA_ROOT, 'test')
print('Classes (alphabetical, fake=0, real=1):', sorted(os.listdir(TRAIN_DIR)))"""),

code("""# ---- transforms ----
# Train: augmentation  |  Val/Test: deterministic
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
valid_dataset = datasets.ImageFolder(VALID_DIR, transform=val_transform)
test_dataset  = datasets.ImageFolder(TEST_DIR,  transform=val_transform)

BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=64,          shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=64,          shuffle=False, num_workers=2, pin_memory=True)

print(f'Train: {len(train_dataset)} | Valid: {len(valid_dataset)} | Test: {len(test_dataset)}')
print('Class mapping:', train_dataset.class_to_idx)  # {'fake': 0, 'real': 1}"""),

md("## 3. Model — EfficientNet-B0 with a 2-class head (from scratch)"),

code("""model = models.efficientnet_b0(weights='DEFAULT')   # ImageNet backbone init only

# Replace the 1000-class ImageNet head with our binary real/fake head
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

model = model.to(device)
print(model.classifier)
print('Head trained from scratch: Linear(1280 -> 2)  |  params:',
      sum(p.numel() for p in model.classifier.parameters()))"""),

md("## 4. Training configuration"),

code("""epochs      = 150
patience    = 7          # early stopping patience (on rounded val accuracy)
lr          = 1e-3

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

train_losses, val_losses, val_accuracies = [], [], []
best_val_accuracy_for_es = 0.0
best_val_accuracy_actual = 0.0
trigger_times = 0
print(f'Training for up to {epochs} epochs | early stopping patience = {patience}')"""),

md("## 5. Training loop (with early stopping; saves `best_deepfake_model.pth`)"),

code("""def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item() * labels.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, 100.0 * correct / total

for epoch in range(epochs):
    epoch_start = time.time()
    # ---- train ----
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * labels.size(0)
    epoch_train_loss = running_loss / len(train_dataset)
    scheduler.step()

    # ---- validate ----
    epoch_val_loss, epoch_val_accuracy = evaluate(model, valid_loader)
    train_losses.append(epoch_train_loss); val_losses.append(epoch_val_loss)
    val_accuracies.append(epoch_val_accuracy)
    current_lr = scheduler.get_last_lr()[0]
    epoch_duration = time.time() - epoch_start

    # ---- early stopping ----
    current_val_accuracy_rounded = round(epoch_val_accuracy, 1)
    status_msg = ''
    if current_val_accuracy_rounded > best_val_accuracy_for_es:
        best_val_accuracy_for_es = current_val_accuracy_rounded
        best_val_accuracy_actual = epoch_val_accuracy
        trigger_times = 0
        torch.save(model.state_dict(), 'best_deepfake_model.pth')
        status_msg = 'STAR New Best Model Saved!'
    else:
        trigger_times += 1
        status_msg = f'No improvement. Patience: {trigger_times}/{patience}'

    print(f'Epoch {epoch+1:03d}/{epochs:03d} | Loss: {epoch_train_loss:.4f} | '
          f'Val Acc: {epoch_val_accuracy:.2f}% | LR: {current_lr:.6f} | '
          f'Time: {epoch_duration:.1f}s | {status_msg}')

    if trigger_times >= patience:
        print(f'EARLY STOPPING TRIGGERED at epoch {epoch+1}. Best Val Acc: {best_val_accuracy_actual:.2f}%')
        break

print(f'Training complete. Best Val Acc: {best_val_accuracy_actual:.2f}% -> best_deepfake_model.pth')"""),

md("## 6. Training curves"),

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_losses, label='Train Loss'); axes[0].plot(val_losses, label='Val Loss')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].set_title('Loss vs Epoch')
axes[1].plot(val_accuracies, color='green', label='Val Accuracy')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)'); axes[1].legend(); axes[1].set_title('Validation Accuracy vs Epoch')
plt.tight_layout(); plt.savefig('training_curves.png', dpi=150); plt.show()"""),

md("## 7. Final evaluation on the test set"),

code("""# Load best checkpoint
model.load_state_dict(torch.load('best_deepfake_model.pth', map_location=device))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device, non_blocking=True))
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.tolist())

class_names = ['fake', 'real']  # index 0 = fake, 1 = real
acc = accuracy_score(all_labels, all_preds)
print(f'Test Accuracy: {acc*100:.2f}%')
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion Matrix (Test Set)')
plt.tight_layout(); plt.savefig('confusion_matrix_final.png', dpi=150); plt.show()"""),

md("## 8. Explainability — Grad-CAM\n"
   "Visualises which facial regions drive the real/fake decision (matches the XAI figures in the report)."),

code("""import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.gradients, self.activations = None, None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out): self.activations = out
    def _bwd(self, module, gin, gout): self.gradients = gout[0]

    def __call__(self, image_tensor, class_idx=None):
        out = self.model(image_tensor.unsqueeze(0).to(device))
        if class_idx is None: class_idx = out.argmax(1).item()
        self.model.zero_grad()
        out[0, class_idx].backward()
        w = self.gradients.mean(dim=[2, 3], keepdim=True)          # channel weights
        cam = (w * self.activations).sum(1, keepdim=True)           # weighted sum
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.squeeze().cpu().numpy(), class_idx

gradcam = GradCAM(model, model.features[-1])

def show_gradcam(dataset, idx, title):
    img, label = dataset[idx]
    cam, pred = gradcam(img, class_idx=None)
    orig = img.permute(1, 2, 0).numpy()
    orig = (orig - orig.min()) / (orig.max() - orig.min())
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1] / 255.0
    overlay = 0.4 * orig + 0.6 * heatmap
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(orig); axes[0].set_title(f'{title} (label={["fake","real"][label]})'); axes[0].axis('off')
    axes[1].imshow(overlay); axes[1].set_title(f'Grad-CAM (pred={["fake","real"][pred]})'); axes[1].axis('off')
    plt.tight_layout(); plt.show()

# Example: one image from each class
fake_idx = next(i for i, (img, lbl) in enumerate(test_dataset) if lbl == 0)
real_idx = next(i for i, (img, lbl) in enumerate(test_dataset) if lbl == 1)
show_gradcam(test_dataset, fake_idx, 'Sample FAKE')
show_gradcam(test_dataset, real_idx, 'Sample REAL')

print('Done. Artifacts: best_deepfake_model.pth, training_curves.png, confusion_matrix_final.png')"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.13", "mimetype": "text/x-python",
                          "file_extension": ".py", "pygments_lexer": "ipython3"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'SENTINEL_EfficientNetB0_Training.ipynb')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('notebook written:', out, os.path.getsize(out), 'bytes')
