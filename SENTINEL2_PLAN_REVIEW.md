# SENTINEL-2 Plan Review: Is It Realistic, and What to Improve

## 1. Verdict

**The idea is sound and realistic, but the plan as written is over-scoped and has a few weak points.**
A multi-signal ensemble with a stacking layer is a legitimate, well-supported design. It can be built in 5–6 weeks
if the scope is trimmed and the evaluation is designed carefully. Four things should be fixed before you start:

1. The "beat 94.44%" target is not a valid comparison.
2. The frequency model (F3-Net style) is the weakest of the three on unseen data.
3. The Xception/EfficientNet choice is dated, and fine-tuned foundation models do better.
4. Dataset access and compute are bigger obstacles than the modelling.

---

## 2. What is realistic

| Item | Assessment |
|---|---|
| Ensemble + stacking meta-learner | Realistic. Lightweight and quick to train. |
| Reusing the existing Express / Next.js / Redis stack | Realistic. The Detection Agent endpoint changes. |
| Switching MongoDB → PostgreSQL | Realistic, but budget about 3–4 days: new schema, rewrite the Mongoose models and queries, migrate data. |
| Per-model score breakdown in the UI | Realistic and a strong demo feature. |
| Cross-dataset evaluation (FF++ → Celeb-DF) | Realistic. This is the most valuable part of the project. |
| Training 3 models from scratch in 2–3 weeks | Tight. Fine-tune pretrained backbones instead. |
| Full DFDC training | Not realistic on student hardware. The dataset is about 470 GB. |
| Audio modality as a stretch goal | Keep it as a stretch goal only. |
| Gains from the ensemble | Plausible, but "2–5%" is a guess. Measure it, don't promise it. |

---

## 3. Problems to fix

### 3.1 The "beat 94.44%" claim is invalid
The 94.44% figure comes from the Hugging Face model card for `prithivMLmods/deepfake-detector-model-v1`. It was measured on that
model's own test split. If your ensemble is tested on FF++ or Celeb-DF, you are comparing numbers from different datasets.

**Fix:** re-evaluate the existing SigLIP model on your own test sets and use that as the baseline. State the goal as
"the ensemble beats the best single model, on the same splits, with a higher AUC on Celeb-DF." In-distribution accuracy is
always high (often over 95%) and says little. Cross-dataset AUC is what shows the model works.

### 3.2 The frequency model is the weak link
F3-Net-style frequency detectors score well on FF++ but their cross-dataset performance is often close to chance on modern fakes.
They are also fragile to JPEG compression and resizing, which every uploaded video goes through.

**Fix:** keep the frequency branch, but treat it as a complementary signal with a lower prior weight. Train it with
compression augmentation (JPEG, H.264 re-encoding, blur, resize), and report its robustness to compression in the ablation.
If it does not help the ensemble on Celeb-DF, say so honestly. A negative result is acceptable in a report.

### 3.3 Xception is dated. Use stronger backbones
Xception was the FF++ baseline in 2019. Today the best cross-dataset results come from fine-tuning large pretrained foundation models.

### 3.4 Stacking leakage
This is the most common error in ensemble projects.
- Split by **video / identity**, never by frame. Frames from one video in both train and test inflates accuracy to nearly 100%.
- Train the meta-learner only on **out-of-fold** predictions. Never use predictions the base models made on their own training data.
- Hold out a final test set that no component, including the meta-learner, ever sees.

### 3.5 Dataset access and compute
- FF++ and Celeb-DF require filling out an access request form. This can take days. Start now.
- DFDC is far too large for a student project. Use a subset of about 5–10k clips, or skip it and use Celeb-DF v2 plus DF40 or WildDeepfake.
- Plan for free or cheap GPUs (Kaggle 30 h/week, Colab, or a university lab). Keep each training run under about 4 hours.
- Face detection and alignment (RetinaFace or MediaPipe) over the whole dataset is a significant preprocessing cost.

### 3.6 Image-only analysis misses video signals
The plan treats video as independent frames. Many forgeries show temporal flicker, lip-sync mismatch and unstable blending
that a single frame cannot show. Even a simple temporal pooling step adds real signal (see section 5).

---

## 4. Stronger model choices

| Role | Plan says | Recommended | Why |
|---|---|---|---|
| Spatial | Xception / EfficientNet-B4 | **EfficientNet-B4 or ConvNeXt-V2** via `timm`, with SBI-style (self-blended image) augmentation | SBI training is cheap and noticeably improves generalization to unseen fakes. |
| Semantic | SigLIP / ViT | **CLIP ViT-L/14 or DINOv2**, fine-tuned with **LoRA** (parameter-efficient) | CLIP-based detectors are the strongest published approach for generalization. LoRA keeps training within a free GPU. |
| Frequency | FFT/DCT CNN (F3-Net style) | Keep, but add **compression augmentation**. Alternative: a small high-pass / SRM-filter branch | More robust to real-world re-encoding. |
| Temporal (new) | none | Lightweight temporal head over per-frame embeddings (1D conv, GRU or small transformer) | Captures flicker and inconsistency over time at very low cost. |
| Fusion | Logistic Regression / MLP | Logistic Regression first, then **gradient boosting (LightGBM)** as a comparison | Logistic regression is hard to beat and easy to explain. |
| Audio (optional) | RawNet2 / Wav2Vec2 | **wav2vec2-XLSR + AASIST** head, trained on ASVspoof | Current standard for voice-clone detection. |

Reference ideas worth reading before you commit: UniversalFakeDetect (CLIP features), Self-Blended Images (SBI),
UCF and DeepfakeBench (a benchmark that gives consistent splits and baselines), and the Effort / LoRA-style CLIP detectors.
**DeepfakeBench** is especially useful: it ships preprocessing, splits and reference implementations, which saves weeks.

---

## 5. Recommended changes to the architecture

1. **Frame to video aggregation.** Sample N frames (for example 16–32), run the ensemble on each, then aggregate
   (mean, top-k mean, or a temporal head). Report a video-level verdict.
2. **Face crop first.** Detect and align the face, then run models 1 and 3 on the crop. Run the semantic model on both the crop
   and the full frame so it can see context.
3. **Calibrate the outputs.** Apply temperature scaling or Platt scaling so the percentages shown in the UI mean something.
   Keep the existing 75% / 40% verdict thresholds only if calibration supports them.
4. **Add an "uncertain" state.** When the models strongly disagree, return "needs human review" instead of forcing a verdict.
   This is a real feature and already fits your agreement-rate metric.
5. **Explainability.** Grad-CAM heatmaps from the spatial model and the CLIP branch make the demo much more convincing than a score alone.
6. **Serving.** Move to FastAPI with the models loaded once at startup. Batch frames. Export to ONNX or use `torch.compile`
   if latency matters. Return per-model scores, the fused score, the agreement rate and the heatmaps.

---

## 6. Recommended stack (changes only)

| Layer | Keep | Add / change |
|---|---|---|
| Training | PyTorch, HF Transformers, timm | `peft` (LoRA), `albumentations` for compression and blur augmentation |
| Data | OpenCV, NumPy | RetinaFace or MediaPipe for face crops, DeepfakeBench preprocessing |
| Fusion | scikit-learn | `lightgbm` for comparison, `sklearn.calibration` for calibration |
| Database | Redis | **PostgreSQL** replaces MongoDB. Use Prisma or `pg`. Tables: users, scans, model_results (one row per model per scan), audit_logs. JSONB for raw outputs. |
| Tracking | W&B or MLflow | Pick one and log every run with the split seed |
| Serving | Flask works | FastAPI + Uvicorn, ONNX Runtime optional |
| Eval | n/a | `scikit-learn` metrics, ROC plots, per-dataset tables |

---

## 7. Realistic scope: what to build in 5–6 weeks

**Must have**
- Two or three base models: CLIP-LoRA (semantic), EfficientNet + SBI (spatial), compression-robust frequency branch.
- Logistic-regression fusion trained on out-of-fold predictions.
- Video-level aggregation.
- Cross-dataset evaluation: train on FF++ (c23 compression), test on Celeb-DF v2.
- Ablation table: each model alone, pairs, all three, and the existing SigLIP baseline.
- UI showing per-model scores, the fused verdict and the agreement state.

**Nice to have**
- Grad-CAM heatmaps.
- Temporal head.
- "Uncertain, send to human" state.
- Calibration plot.

**Drop or defer**
- Training on full DFDC.
- Audio ensemble (keep the existing audio model and mention it as future work).
- Anything requiring more than one GPU.

---

## 8. Honest expectations for the results

- In-distribution accuracy on FF++ will be very high (95–99%) for every model. Do not present this as the headline.
- Cross-dataset AUC on Celeb-DF v2 will be much lower, typically in the 0.70–0.85 range for good methods. An ensemble that
  lifts this by a few points is a good result.
- The frequency branch may add little or nothing on cross-dataset tests. Report whatever you measure.
- Modern diffusion-generated faces and face-swaps made after your training data will lower accuracy for everyone. List this
  as a limitation instead of hiding it.

---

## 9. Suggested timeline (adjusted)

| Week | Work |
|---|---|
| 0 (now) | Request FF++ and Celeb-DF access. Set up DeepfakeBench. Re-measure the SigLIP baseline on your splits. |
| 1 | Preprocess FF++ (frames, face crops, video-level splits). Spatial model baseline. |
| 2 | CLIP-LoRA semantic model. Frequency branch with compression augmentation. |
| 3 | Out-of-fold predictions, fusion, calibration. First cross-dataset numbers on Celeb-DF. |
| 4 | FastAPI ensemble service, Detection Agent change, PostgreSQL migration, UI breakdown. |
| 5 | Ablations, Grad-CAM, robustness tests (compression, resize). |
| 6 | Report, demo, slides. |

---

## 10. Bottom line

Keep the 3-model + fusion design. It is a good, defensible project. To make it strong rather than just plausible:
swap Xception for a stronger spatial setup with SBI, upgrade the semantic model to CLIP/DINOv2 with LoRA, harden the
frequency branch against compression, add temporal aggregation, avoid frame-level leakage, and judge success by
cross-dataset AUC against a baseline re-measured on your own splits.
