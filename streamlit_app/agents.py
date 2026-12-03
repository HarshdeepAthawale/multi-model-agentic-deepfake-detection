"""The four SENTINEL agents: Perception -> Detection -> Compression -> Cognitive."""
import hashlib
import io
import os
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

import engine

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
MAX_FRAMES = 16
MAX_BYTES = 25 * 1024 * 1024


# ---------------------------------------------------------------- 1. Perception
def _sample_video(data: bytes, ext: str, max_frames: int):
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    cap = cv2.VideoCapture(path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        if total > 0:
            for idx in np.linspace(0, total - 1, min(max_frames, total)).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
        os.unlink(path)
    if not frames:
        raise ValueError("Could not read any frames from this video.")
    duration = round(total / fps, 2) if fps > 0 and total > 0 else None
    return frames, {"width": width, "height": height, "fps": round(fps, 2), "frame_count": total,
                    "duration_s": duration, "format": ext.strip(".").upper()}


def perception(data: bytes, name: str, max_frames: int = MAX_FRAMES):
    """Hash the file, read its metadata and extract the frames to analyse."""
    ext = os.path.splitext(name)[1].lower()
    meta = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data), "extension": ext}
    if ext in IMAGE_EXT:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img = img.convert("RGB")
        meta.update(media_type="IMAGE", width=img.width, height=img.height, format=fmt or ext.strip(".").upper())
        return meta, [img]
    if ext in VIDEO_EXT:
        frames, vmeta = _sample_video(data, ext, max_frames)
        meta.update(media_type="VIDEO", **vmeta)
        return meta, frames
    raise ValueError(f"Unsupported file type '{ext or name}'. Use JPG, PNG, WEBP, MP4, MOV, AVI or WEBM.")


# ---------------------------------------------------------------- 2. Detection
def detection(det: engine.Detector, frames, use_face_crop: bool = True):
    crops, found = [], 0
    for f in frames:
        if use_face_crop:
            crop, ok = engine.crop_face(f)
            found += int(ok)
            crops.append(crop)
        else:
            crops.append(f)
    p_fake, feats = det.predict(crops)
    result = {
        "p_fake_frames": [round(float(x), 5) for x in p_fake],
        "frames_analyzed": len(frames),
        "face_crop_used": use_face_crop,
        "faces_detected": found if use_face_crop else None,
        "face_rate": (found / len(frames)) if use_face_crop else None,
        "peak_index": int(np.argmax(p_fake)),
    }
    return result, crops, feats


# ---------------------------------------------------------------- 3. Compression
def compression(meta: dict) -> dict:
    """Heavily compressed or tiny media hides artifacts, so lower the confidence in the score."""
    notes, penalty = [], 0.0
    short = min(meta.get("width") or 0, meta.get("height") or 0)
    if short and short < 224:
        penalty += 0.10
        notes.append(f"Low resolution (shorter side {short} px, model input is 224 px)")
    bpp = None
    if meta["media_type"] == "IMAGE":
        pixels = meta["width"] * meta["height"]
        bpp = meta["size_bytes"] * 8 / pixels if pixels else None
        if meta.get("format") in ("JPEG", "WEBP") and bpp is not None and bpp < 1.0:
            penalty += 0.10
            notes.append(f"Heavy compression ({bpp:.2f} bits per pixel)")
    elif meta.get("duration_s"):
        mbps = meta["size_bytes"] * 8 / meta["duration_s"] / 1e6
        if mbps < 1.0:
            penalty += 0.10
            notes.append(f"Low video bitrate ({mbps:.2f} Mbps)")
    return {"confidence_factor": round(1 - penalty, 2), "notes": notes,
            "bits_per_pixel": round(bpp, 3) if bpp is not None else None}


# ---------------------------------------------------------------- 4. Cognitive
def cognitive(meta: dict, det: dict, comp: dict) -> dict:
    p = np.asarray(det["p_fake_frames"], dtype=float)
    is_video = meta["media_type"] == "VIDEO"
    risk = float(np.percentile(p, 90)) if is_video else float(p[0])
    peak, mean = float(p.max()), float(p.mean())
    if is_video and peak > risk + 0.10:  # catches a short manipulated segment
        risk = risk * 0.7 + peak * 0.3
    risk_pct = float(np.clip(risk * 100, 0, 100))
    temporal = 100.0 if len(p) == 1 else float(np.clip(100 * (1 - 4 * np.var(p)), 0, 100))

    confidence = float(np.mean(np.abs(p - 0.5) * 2) * 100)
    rate = det["face_rate"]
    face_penalty = 0.0 if rate is None else 0.20 if rate < 0.3 else 0.10 if rate < 0.5 else 0.05 if rate < 0.7 else 0.0
    confidence *= (1 - face_penalty) * comp["confidence_factor"]

    verdict = "DEEPFAKE" if risk_pct >= 75 else "SUSPICIOUS" if risk_pct >= 40 else "AUTHENTIC"
    why = []
    if verdict == "DEEPFAKE":
        why.append(f"The model rates this {risk_pct:.0f}% likely to be AI-generated or manipulated.")
    elif verdict == "AUTHENTIC":
        why.append(f"The model rates this only {risk_pct:.0f}% likely to be fake, so it looks genuine.")
    else:
        why.append(f"Mixed signals ({risk_pct:.0f}% fake probability): a human should review this file.")
    if det["face_crop_used"] and det["faces_detected"] == 0:
        why.append("No face was detected, so the whole image was analysed. Results may be less accurate.")
    elif rate is not None and rate < 0.7:
        why.append(f"A face was found in only {det['faces_detected']} of {det['frames_analyzed']} frames.")
    why.extend(comp["notes"])
    if is_video and temporal < 60:
        why.append(f"Fake scores vary a lot between frames (consistency {temporal:.0f}%).")
    if is_video and peak - mean > 0.20:
        why.append("A short segment looks more manipulated than the rest of the video.")

    return {
        "verdict": verdict,
        "risk_score": round(risk_pct, 2),
        "confidence": round(confidence, 2),
        "needs_review": verdict == "SUSPICIOUS" or confidence < 30,
        "temporal_consistency": round(temporal, 2),
        "peak_risk": round(peak * 100, 2),
        "mean_risk": round(mean * 100, 2),
        "explanations": why,
    }


# ---------------------------------------------------------------- pipeline
def run_pipeline(det: engine.Detector, data: bytes, name: str, use_face_crop: bool = True) -> dict:
    timings = {}
    t = time.perf_counter()
    meta, frames = perception(data, name)
    timings["perception_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    det_res, _, _ = detection(det, frames, use_face_crop)
    timings["detection_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    comp = compression(meta)
    timings["compression_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    verdict = cognitive(meta, det_res, comp)
    timings["cognitive_ms"] = round((time.perf_counter() - t) * 1000)

    return {"file_name": name, "media_type": meta["media_type"], "sha256": meta["sha256"],
            "size_bytes": meta["size_bytes"], **verdict, "meta": meta, "detection": det_res,
            "compression": comp, "timings": timings}


def explain(det: engine.Detector, data: bytes, name: str, result: dict):
    """Re-run the most suspicious frame and return (analysed crop, heatmap overlay, predicted class)."""
    _, frames = perception(data, name)
    frame = frames[min(result["detection"]["peak_index"], len(frames) - 1)]
    if result["detection"]["face_crop_used"]:
        frame, _ = engine.crop_face(frame)
    p_fake, feats = det.predict([frame])
    class_idx = 0 if p_fake[0] >= 0.5 else 1
    cam = det.heatmap(feats[0], class_idx)
    return frame.resize((224, 224)), engine.overlay(frame, cam), class_idx
