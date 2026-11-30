# SENTINEL-2 — Proposal Presentation Content (6 slides)

Purpose: propose the project idea to the professor. Aim: 8–10 minutes plus questions.
The tone is a *proposal*: the problem is real, the approach is justified, the plan is feasible, and the evaluation is honest.

**Rule for every slide:** at most 5 short bullets, one visual, and the detail goes in your speech, not on the slide.

---

## Slide 1 — Title & Problem

**Title:** SENTINEL-2: Multi-Model Deepfake Detection & Authenticity Verification

**Subtitle:** Combining spatial, semantic and frequency evidence for detectors that generalize
Presented by: Harshdeep Athawale | Guide: (professor's name) | Date

**Problem points (pick 4):**
- Deepfakes are now cheap to produce (face-swap apps, diffusion models, voice cloning) and hard to spot.
- They cause real harm: misinformation, fraud, impersonation, non-consensual content, evidence tampering.
- Most detectors work well on the data they were trained on and fail on new generation methods.
- Single-model systems have blind spots, because each generator leaves a different kind of fingerprint.

**Visual:** one real image next to a fake, or a headline-style collage.

**Say aloud:** "The problem is not detecting last year's fakes. It is detecting fakes the model has never seen."

---

## Slide 2 — Our Starting Point & the Gap

**What we already built (SENTINEL v1):**
- Full-stack platform: Next.js frontend, Express backend, Flask ML service, MongoDB, Redis, Docker.
- 4-agent pipeline: Perception, Detection, Compression, Cognitive.
- Detector: a single SigLIP model (reported 94.44% accuracy on its own test set).
- Features: image, video and audio upload, batch scanning, role-based access, evidence vault, reports.

**The gap (be honest):**
- One model means one kind of evidence.
- The 94.44% figure was not measured on our own splits and was never tested across datasets.
- Output is a single score with no explanation of *why*.

**Visual:** screenshot of the running SENTINEL dashboard/scanner (we will capture this once the stack is up).

**Say aloud:** "The platform part is done. The research contribution is upgrading the detection engine."

---

## Slide 3 — Proposed Solution: Multi-Model Ensemble

**Core idea:** three detectors that look at different signals, fused by a small meta-learner.

| Model | Looks at | Backbone (proposed) |
|---|---|---|
| Spatial | Blending seams, texture and skin inconsistencies | EfficientNet-B4, trained with self-blended-image augmentation |
| Semantic | Lighting, geometry, context, "does this look right" | CLIP ViT-L or DINOv2 with LoRA fine-tuning |
| Frequency | GAN/upsampling fingerprints invisible in RGB | FFT/DCT CNN with compression augmentation |
| **Fusion** | Combines the three scores plus their agreement | Logistic regression (LightGBM as comparison) |

**Extras that make it stronger:**
- Video-level aggregation across sampled frames.
- Calibrated confidence and an "uncertain, needs human review" state when models disagree.
- Per-model score breakdown and heatmaps in the UI.

**Visual:** the architecture diagram: input frame → 3 branches → fusion → verdict (redraw cleanly from the plan).

**Say aloud:** "Each model covers a blind spot of the others. When they disagree, that disagreement is itself useful information."

---

## Slide 4 — System Architecture & Tech Stack

**Flow:** Upload → Express API + 4-agent pipeline → ML ensemble service (FastAPI) → PostgreSQL / Redis → Dashboard with per-model breakdown.

**What changes vs v1:** the Detection Agent, the ML service, and the database (MongoDB → PostgreSQL). Auth logic, queue, evidence vault and UI shell are reused.

**Why PostgreSQL:** the data is relational (users → scans → per-model results → audit logs), so foreign keys and transactions keep it consistent. JSONB columns still hold raw model outputs flexibly, and SQL makes the evaluation queries (accuracy per model, agreement rate) straightforward.

**Stack (one line each):**
- ML: PyTorch, timm, HuggingFace Transformers, PEFT (LoRA), scikit-learn
- Preprocessing: OpenCV, RetinaFace/MediaPipe, NumPy/SciPy (FFT/DCT)
- Serving: FastAPI, Docker Compose (GPU-ready)
- App: Next.js, Express, PostgreSQL (via Prisma or `pg`), Redis
- Tracking: Weights & Biases or MLflow

**Visual:** layered architecture diagram.

**Say aloud:** "We are not rebuilding the system. We are swapping the engine inside a working car."

---

## Slide 5 — Datasets, Evaluation & Plan

**Datasets:**
- FaceForensics++ (train, compressed version), Celeb-DF v2 (unseen test), a subset of DFDC or DF40 if time allows.

**How we will prove it works:**
- Metrics: accuracy, precision, recall, F1, **AUC-ROC**, per model and for the ensemble.
- **Cross-dataset test:** train on FF++, test on Celeb-DF. This is the headline result.
- **Ablation:** each model alone, pairs, all three, and the existing SigLIP baseline re-measured on the same splits.
- **Robustness:** performance after JPEG compression, resizing and blur.
- **Agreement rate:** how often models disagree, and whether disagreement predicts errors.
- Safeguards: video-level splits and out-of-fold training for the fusion layer, to avoid leakage.

**Timeline (6 weeks):**
Wk 0 data access + baseline → Wk 1 preprocessing + spatial → Wk 2 semantic + frequency → Wk 3 fusion + calibration → Wk 4 integration + UI → Wk 5 ablations + heatmaps → Wk 6 report + demo

**Visual:** timeline bar and a mock results table with empty cells (to be filled in).

**Say aloud:** "Success is measured by cross-dataset AUC, not by in-dataset accuracy."

---

## Slide 6 — Expected Outcomes, Risks & Conclusion

**Expected outcomes:**
- A working end-to-end platform with a multi-model detection engine.
- Evidence on whether combining signals improves generalization (a clear ablation table).
- Explainable output: per-model scores, heatmaps, and an "uncertain" flag.

**Risks and how we handle them:**
- Dataset access takes time → request FF++ and Celeb-DF immediately, use public subsets meanwhile.
- Limited GPU → fine-tune pretrained models with LoRA, use free Kaggle/Colab GPUs.
- Frequency model may add little → report it honestly as a finding.
- New generators outperform the training data → listed as a limitation and future work.

**Future work:** audio ensemble (wav2vec2 + AASIST), temporal models, newer diffusion-based fakes.

**Closing line:** "No single detector is enough. Combining independent evidence is how we get closer to detection that holds up on fakes we have not seen yet."

**Then:** "Questions?" slide or just the closing line.

---

## Likely questions from the professor, with prepared answers

| Question | Short answer |
|---|---|
| Why not just use one bigger model? | A bigger model still shares one set of biases. Different signals fail differently, so combining them is more robust. We will test this with an ablation. |
| How do you know the ensemble actually helps? | Ablation on identical splits, plus cross-dataset AUC. If it does not help, we report that. |
| How is this different from existing work? | The pipeline is a known direction. Our contribution is a working integrated system, an honest cross-dataset study, calibration and an uncertainty state. |
| Is 94.44% your result? | No. It is the pretrained model's published figure on its own test set. We will re-measure it on our splits. |
| What about data leakage? | Splits are by video, and the fusion layer trains on out-of-fold predictions only. |
| Compute and time? | Fine-tuning pretrained backbones (LoRA) keeps each run to a few hours on a single free GPU. |
| What if it fails on new deepfakes? | Expected for some generators. That is why we flag uncertainty and document limitations. |
| Why PostgreSQL instead of MongoDB? | The data is relational: users, scans, per-model scores, audit logs. Postgres gives foreign keys, transactions and easy SQL analytics, and JSONB still stores raw model output flexibly. |
| Ethics and privacy? | Detection tool only. Uploaded media is stored encrypted with access control, and audit logs are kept. |
| Real-world use? | Journalism, legal evidence checks, social media moderation, KYC verification. |

---

## Demo (optional, 1 minute, only if the stack is running)

1. Upload a known real image, then a known fake image.
2. Show the verdict and score for each.
3. Mention that in SENTINEL-2 this screen will also show the three per-model scores.

Use screenshots as a backup in case the live demo fails.

---

## Practical checklist before tomorrow

- [ ] Fill in guide name, date, your name on slide 1.
- [ ] Take 2–3 screenshots of the working app (we will capture them from the running stack).
- [ ] Redraw the architecture diagram cleanly.
- [ ] Do not claim any SENTINEL-2 accuracy numbers. This is a proposal, so present targets and methodology only.
- [ ] Rehearse once with a timer: about 1.5 minutes per slide.
- [ ] Keep the plan-review file handy for deeper questions: [SENTINEL2_PLAN_REVIEW.md](SENTINEL2_PLAN_REVIEW.md).
