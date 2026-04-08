import logging
import os
import tempfile
import base64
import io
import json
import wave
import audioop
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Tuple
from uuid import uuid4

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from extractor.feature_extractor import extract_features


# Basic logger setup for API events and errors.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("cyber_shield_api")


MODEL_PATH = Path("models/model.pkl")
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".mpeg", ".webm"}
VOICE_MATCH_STRONG_THRESHOLD = 75.0
VOICE_MATCH_MEDIUM_THRESHOLD = 55.0
SUSPICIOUS_KEYWORDS = (
    "otp",
    "password",
    "pin",
    "cvv",
    "bank",
    "account",
    "transfer",
    "wire",
    "payment",
    "urgent",
    "verify",
    "reset",
    "wallet",
    "crypto",
    "gift card",
    "social security",
    "loan",
    "investment",
    "click link",
)
LIVE_CALL_CHUNK_SECONDS = 4
LIVE_CALL_SAMPLE_RATE = 8000
LIVE_CALL_CHUNK_BYTES = LIVE_CALL_SAMPLE_RATE * LIVE_CALL_CHUNK_SECONDS

MODEL_LABEL_INVERSION = os.environ.get(
    "MODEL_LABEL_INVERSION", "false").lower() == "true"


app = FastAPI(
    title="Cyber Shield API",
    description="Real-time deepfake audio detection backend",
    version="1.1.0",
)

# Allow frontend apps on different local ports/domains during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RealtimeEndRequest(BaseModel):
    session_id: str


class VoiceMatchEndRequest(BaseModel):
    session_id: str


class LiveCallEndRequest(BaseModel):
    call_id: str


def load_model() -> Any:
    """Load the trained classifier from disk."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Train and save the model first.")

    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load model: {exc}") from exc


def validate_uploaded_file(audio: UploadFile) -> str:
    """Validate incoming file metadata and return normalized extension."""
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    extension = Path(audio.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{extension}'. Allowed: {allowed}",
        )

    return extension


async def save_upload_temp_file(audio: UploadFile, extension: str) -> Path:
    """Save uploaded bytes to a temporary file for feature extraction."""
    try:
        content = await audio.read()
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    fd, temp_file_path = tempfile.mkstemp(
        prefix="cyber_shield_", suffix=extension)
    os.close(fd)

    temp_path = Path(temp_file_path)
    temp_path.write_bytes(content)
    return temp_path


def predict_probabilities(features: np.ndarray) -> Tuple[float, float]:
    """Run model inference and return (real_probability, fake_probability)."""
    model = app.state.model
    probabilities = model.predict_proba(features.reshape(1, -1))[0]
    class_probs = {int(cls): float(prob)
                   for cls, prob in zip(model.classes_, probabilities)}

    real_prob = class_probs.get(0, 0.0)
    fake_prob = class_probs.get(1, 0.0)
    return real_prob, fake_prob


def build_result_from_probabilities(real_prob: float, fake_prob: float) -> Tuple[str, float, str]:
    """Convert class probabilities into API result fields."""
    if fake_prob > real_prob:
        prediction = "FAKE"
        confidence = fake_prob
    else:
        prediction = "REAL"
        confidence = real_prob

    if MODEL_LABEL_INVERSION:
        prediction = "REAL" if prediction == "FAKE" else "FAKE"
        # If inverted, confidence should still reflect the selected class
        confidence = fake_prob if prediction == "FAKE" else real_prob

    risk = determine_risk(prediction, confidence)
    return prediction, float(confidence), risk


def determine_risk(prediction: str, confidence: float) -> str:
    """Translate model output into a risk level."""
    if prediction == "FAKE" and confidence > 0.75:
        return "HIGH"
    if 0.5 <= confidence <= 0.75:
        return "MEDIUM"
    return "LOW"


def compute_cosine_similarity(reference: np.ndarray, probe: np.ndarray) -> float:
    """Compute cosine similarity between two feature vectors."""
    reference_norm = float(np.linalg.norm(reference))
    probe_norm = float(np.linalg.norm(probe))
    if reference_norm == 0.0 or probe_norm == 0.0:
        return 0.0
    similarity = float(np.dot(reference, probe) /
                       (reference_norm * probe_norm))
    return float(np.clip(similarity, -1.0, 1.0))


def similarity_to_percent(similarity: float) -> float:
    """Map cosine similarity [-1, 1] to [0, 100] percent."""
    return float(np.clip((similarity + 1.0) * 50.0, 0.0, 100.0))


def determine_match_level(match_percent: float) -> str:
    """Categorize speaker match strength from percentage."""
    if match_percent >= VOICE_MATCH_STRONG_THRESHOLD:
        return "STRONG_MATCH"
    if match_percent >= VOICE_MATCH_MEDIUM_THRESHOLD:
        return "POSSIBLE_MATCH"
    return "LOW_MATCH"


def compute_original_modified_percentages(real_prob: float, fake_prob: float) -> Tuple[float, float]:
    """Return normalized percentages for original-vs-modified likelihood."""
    total = real_prob + fake_prob
    if total <= 0.0:
        return 50.0, 50.0
    original_percent = float((real_prob / total) * 100.0)
    modified_percent = float((fake_prob / total) * 100.0)
    return original_percent, modified_percent


def detect_suspicious_keywords(transcript: str) -> Dict[str, Any]:
    """Find suspicious terms in transcript text."""
    normalized = (transcript or "").lower()
    if not normalized.strip():
        return {"keywords": [], "count": 0}

    matches = []
    for keyword in SUSPICIOUS_KEYWORDS:
        hit_count = normalized.count(keyword)
        if hit_count > 0:
            matches.append({"keyword": keyword, "count": int(hit_count)})

    matches.sort(key=lambda item: (-item["count"], item["keyword"]))
    return {
        "keywords": [item["keyword"] for item in matches],
        "count": int(sum(item["count"] for item in matches)),
    }


def detect_edit_signals(
    probe_features: np.ndarray,
    fake_prob: float,
    reference_features: np.ndarray | None = None,
) -> list[str]:
    """Generate heuristic hints about potential voice edits/modifications."""
    eps = 1e-8
    spectrum = np.maximum(probe_features.astype(np.float32), eps)

    low = float(np.mean(spectrum[:32]))
    mid = float(np.mean(spectrum[32:96]))
    high = float(np.mean(spectrum[96:]))
    total = max(low + mid + high, eps)

    low_ratio = low / total
    high_ratio = high / total
    flatness = float(np.exp(np.mean(np.log(spectrum + eps))) /
                     (np.mean(spectrum) + eps))

    signals: list[str] = []
    if high_ratio > 0.43:
        signals.append(
            "High-frequency boost detected (possible timbre enhancement).")
    if low_ratio > 0.42:
        signals.append(
            "Low-frequency emphasis detected (possible bass or formant shift).")
    if flatness > 0.60:
        signals.append(
            "Spectral texture is unusually flat (possible denoise/vocoder artifacts).")

    if reference_features is not None and reference_features.shape == probe_features.shape:
        delta = np.abs(probe_features - reference_features)
        low_delta = float(np.mean(delta[:32]))
        high_delta = float(np.mean(delta[96:]))
        overall_delta = float(np.mean(delta))

        if high_delta > (low_delta * 1.20) and high_delta > 0.05:
            signals.append(
                "Compared to suspect reference: upper harmonics shifted.")
        if low_delta > (high_delta * 1.20) and low_delta > 0.05:
            signals.append(
                "Compared to suspect reference: low-formant region shifted.")
        if overall_delta < 0.015:
            signals.append(
                "Compared to suspect reference: acoustic signature is very close.")

    if fake_prob > 0.65:
        signals.append(
            "Model confidence suggests synthetic/modified voice characteristics.")

    if not signals:
        signals.append(
            "No strong edit signature detected from current audio features.")

    return signals[:4]


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def extract_features_from_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    """Extract features from in-memory WAV bytes."""
    fd, temp_file_path = tempfile.mkstemp(
        prefix="cyber_shield_live_", suffix=".wav")
    os.close(fd)
    temp_path = Path(temp_file_path)
    temp_path.write_bytes(wav_bytes)
    try:
        logger.debug("WAV bytes size: %d, temp file: %s",
                     len(wav_bytes), temp_path)
        features = extract_features(str(temp_path))
        logger.debug("Extracted features shape: %s, has NaN: %s, has Inf: %s",
                     features.shape, np.isnan(features).any(), np.isinf(features).any())
        if np.isnan(features).any() or np.isinf(features).any():
            raise ValueError("Extracted features contain NaN or Inf values")
        return features
    except ValueError as exc:
        logger.warning("Feature extraction validation failed: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"Feature extraction failed: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Unexpected live-call feature extraction failure: %s", exc)
        raise HTTPException(
            status_code=500, detail="Failed to process live audio chunk.") from exc
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning(
                "Could not delete temp live-call file %s: %s", temp_path, exc)


def ulaw_to_wav_bytes(ulaw_payload: bytes, sample_rate: int = LIVE_CALL_SAMPLE_RATE) -> bytes:
    """Convert μ-law bytes into WAV bytes."""
    try:
        logger.debug("Converting ulaw: payload size=%d bytes, sample_rate=%d", len(
            ulaw_payload), sample_rate)
        pcm_bytes = audioop.ulaw2lin(ulaw_payload, 2)
        logger.debug("PCM conversion successful: %d bytes", len(pcm_bytes))
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm_bytes)
        wav_data = buffer.getvalue()
        logger.debug("WAV file created: %d bytes", len(wav_data))
        return wav_data
    except Exception as exc:
        logger.exception("ulaw_to_wav conversion failed: %s", exc)
        raise


def _get_live_call_session_or_404(call_id: str) -> Dict[str, Any]:
    """Fetch live-call session or raise 404."""
    session = app.state.live_call_sessions.get(call_id)
    if session is None:
        raise HTTPException(
            status_code=404, detail=f"Live call session not found: {call_id}")
    return session


def _create_live_call_session(
    call_id: str,
    source: str,
    reference_id: str | None = None,
    stream_sid: str | None = None,
) -> Dict[str, Any]:
    """Create and store a new live-call session."""
    reference_features = None
    if reference_id:
        reference_features = app.state.live_call_references.get(reference_id)
        if reference_features is None:
            raise HTTPException(
                status_code=404, detail=f"Live call reference not found: {reference_id}")

    session = {
        "call_id": call_id,
        "source": source,
        "stream_sid": stream_sid,
        "reference_id": reference_id,
        "reference_features": reference_features,
        "started_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
        "ended_at": None,
        "chunk_count": 0,
        "match_percents": [],
        "original_percents": [],
        "modified_percents": [],
        "risk_levels": [],
        "suspicious_word_hits": {},
        "last_prediction": None,
        "last_confidence": None,
        "last_risk": None,
        "last_original_percent": None,
        "last_modified_percent": None,
        "audio_buffer": bytearray(),
    }
    app.state.live_call_sessions[call_id] = session
    return session


def _build_live_call_snapshot(session: Dict[str, Any]) -> Dict[str, Any]:
    """Build a dashboard-friendly live-call snapshot payload."""
    chunk_count = int(session["chunk_count"])
    rolling_match_percent = None
    rolling_match_level = None
    if session["match_percents"]:
        rolling_match_percent = float(np.mean(session["match_percents"]))
        rolling_match_level = determine_match_level(rolling_match_percent)

    rolling_original_percent = None
    rolling_modified_percent = None
    if session["original_percents"]:
        rolling_original_percent = float(np.mean(session["original_percents"]))
    if session["modified_percents"]:
        rolling_modified_percent = float(np.mean(session["modified_percents"]))

    rolling_suspicious_keywords = sorted(
        session["suspicious_word_hits"].items(),
        key=lambda item: (-item[1], item[0]),
    )

    return {
        "call_id": session["call_id"],
        "status": "ended" if session["ended_at"] else "active",
        "source": session["source"],
        "stream_sid": session["stream_sid"],
        "reference_id": session["reference_id"],
        "started_at": session["started_at"],
        "updated_at": session["updated_at"],
        "ended_at": session["ended_at"],
        "chunks_processed": chunk_count,
        "last_prediction": session["last_prediction"],
        "last_confidence": session["last_confidence"],
        "last_risk": session["last_risk"],
        "last_original_percent": session["last_original_percent"],
        "last_modified_percent": session["last_modified_percent"],
        "rolling_match_percent": rolling_match_percent,
        "rolling_match_level": rolling_match_level,
        "rolling_original_percent": rolling_original_percent,
        "rolling_modified_percent": rolling_modified_percent,
        "rolling_suspicious_keywords": [keyword for keyword, _ in rolling_suspicious_keywords[:10]],
    }


def _apply_live_call_chunk(
    session: Dict[str, Any],
    probe_features: np.ndarray,
    transcript: str,
) -> Dict[str, Any]:
    """Process and aggregate one live-call chunk into a session."""
    logger.info("Processing live-call chunk: call_id=%s, probe_features shape=%s, transcript=%s",
                session["call_id"], probe_features.shape, transcript[:50] if transcript else "")

    real_prob, fake_prob = predict_probabilities(probe_features)
    logger.info("Chunk prediction: real_prob=%.3f, fake_prob=%.3f",
                real_prob, fake_prob)

    deepfake_prediction, deepfake_confidence, deepfake_risk = build_result_from_probabilities(
        real_prob, fake_prob)
    original_percent, modified_percent = compute_original_modified_percentages(
        real_prob, fake_prob)
    suspicious = detect_suspicious_keywords(transcript)
    edit_signals = detect_edit_signals(
        probe_features, fake_prob, session.get("reference_features"))

    chunk_match_percent = None
    chunk_match_level = None
    if session.get("reference_features") is not None:
        similarity = compute_cosine_similarity(
            session["reference_features"], probe_features)
        chunk_match_percent = similarity_to_percent(similarity)
        chunk_match_level = determine_match_level(chunk_match_percent)
        session["match_percents"].append(chunk_match_percent)

    session["chunk_count"] += 1
    session["original_percents"].append(original_percent)
    session["modified_percents"].append(modified_percent)
    session["risk_levels"].append(deepfake_risk)
    session["updated_at"] = _utc_now_iso()
    session["last_prediction"] = deepfake_prediction
    session["last_confidence"] = deepfake_confidence
    session["last_risk"] = deepfake_risk
    session["last_original_percent"] = original_percent
    session["last_modified_percent"] = modified_percent

    for keyword in suspicious["keywords"]:
        session["suspicious_word_hits"][keyword] = int(
            session["suspicious_word_hits"].get(keyword, 0)) + 1

    rolling_original_percent = float(np.mean(session["original_percents"]))
    rolling_modified_percent = float(np.mean(session["modified_percents"]))
    rolling_match_percent = None
    rolling_match_level = None
    if session["match_percents"]:
        rolling_match_percent = float(np.mean(session["match_percents"]))
        rolling_match_level = determine_match_level(rolling_match_percent)

    rolling_suspicious_keywords = sorted(
        session["suspicious_word_hits"].items(),
        key=lambda item: (-item[1], item[0]),
    )

    return {
        "call_id": session["call_id"],
        "chunk_index": int(session["chunk_count"]),
        "chunk_match_percent": chunk_match_percent,
        "chunk_match_level": chunk_match_level,
        "rolling_match_percent": rolling_match_percent,
        "rolling_match_level": rolling_match_level,
        "deepfake_prediction": deepfake_prediction,
        "deepfake_confidence": deepfake_confidence,
        "deepfake_risk": deepfake_risk,
        "original_percent": original_percent,
        "modified_percent": modified_percent,
        "rolling_original_percent": rolling_original_percent,
        "rolling_modified_percent": rolling_modified_percent,
        "suspicious_keywords": suspicious["keywords"],
        "suspicious_word_count": suspicious["count"],
        "rolling_suspicious_keywords": [keyword for keyword, _ in rolling_suspicious_keywords[:10]],
        "edit_signals": edit_signals,
        "updated_at": session["updated_at"],
    }


def _compute_rolling_result(session: Dict[str, Any]) -> Dict[str, Any]:
    """Compute rolling (session-level) prediction from all processed chunks."""
    if session["chunk_count"] == 0:
        return {
            "prediction": "REAL",
            "confidence": 0.0,
            "risk": "LOW",
            "real_prob": 0.0,
            "fake_prob": 0.0,
        }

    avg_real = float(np.mean(session["real_probs"]))
    avg_fake = float(np.mean(session["fake_probs"]))
    prediction, confidence, risk = build_result_from_probabilities(
        avg_real, avg_fake)
    return {
        "prediction": prediction,
        "confidence": confidence,
        "risk": risk,
        "real_prob": avg_real,
        "fake_prob": avg_fake,
    }


def _get_session_or_404(session_id: str) -> Dict[str, Any]:
    """Fetch realtime session or raise 404."""
    session = app.state.realtime_sessions.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=404, detail=f"Session not found: {session_id}")
    return session


def _get_voice_match_session_or_404(session_id: str) -> Dict[str, Any]:
    """Fetch voice-match session or raise 404."""
    session = app.state.voice_match_sessions.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=404, detail=f"Voice match session not found: {session_id}")
    return session


async def extract_uploaded_features(audio: UploadFile) -> np.ndarray:
    """Extract feature vector from an uploaded file and clean up temp artifacts."""
    extension = validate_uploaded_file(audio)
    temp_path = await save_upload_temp_file(audio, extension)

    try:
        return extract_features(str(temp_path))
    except ValueError as exc:
        logger.warning("Feature extraction failed for %s: %s", temp_path, exc)
        raise HTTPException(
            status_code=422, detail=f"Feature extraction failed: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected feature extraction failure: %s", exc)
        raise HTTPException(
            status_code=500, detail="Failed to process audio.") from exc
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Could not delete temp file %s: %s", temp_path, exc)
        await audio.close()


async def process_audio_file(audio: UploadFile, include_raw_scores: bool = False) -> Dict[str, Any]:
    """Shared processing pipeline for /detect, /stream and realtime chunk endpoints."""
    try:
        features = await extract_uploaded_features(audio)
        real_prob, fake_prob = predict_probabilities(features)
        prediction, confidence, risk = build_result_from_probabilities(
            real_prob, fake_prob)

        result = {
            "prediction": prediction,
            "confidence": float(confidence),
            "risk": risk,
        }
        if include_raw_scores:
            result["real_prob"] = float(real_prob)
            result["fake_prob"] = float(fake_prob)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected processing failure: %s", exc)
        raise HTTPException(
            status_code=500, detail="Failed to process audio.") from exc


@app.on_event("startup")
def startup_event() -> None:
    """Load model once when API starts."""
    app.state.model = load_model()
    app.state.realtime_sessions = {}
    app.state.realtime_lock = Lock()
    app.state.voice_match_sessions = {}
    app.state.voice_match_lock = Lock()
    app.state.live_call_sessions = {}
    app.state.live_call_lock = Lock()
    app.state.live_call_references = {}
    app.state.live_call_reference_meta = {}
    app.state.live_call_reference_lock = Lock()
    logger.info("Model loaded successfully from %s", MODEL_PATH)


@app.get("/health")
def health() -> Dict[str, str]:
    """Health-check endpoint."""
    return {"status": "ok"}


@app.post("/detect")
async def detect(audio: UploadFile = File(...)) -> Dict[str, Any]:
    """Detect whether uploaded audio is real or fake."""
    return await process_audio_file(audio)


@app.post("/stream")
async def stream(audio: UploadFile = File(...)) -> Dict[str, Any]:
    """Simulate real-time stream chunk classification."""
    return await process_audio_file(audio)


@app.post("/realtime/start")
def realtime_start() -> Dict[str, str]:
    """Create a realtime session for chunk-by-chunk analysis."""
    session_id = uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()

    with app.state.realtime_lock:
        app.state.realtime_sessions[session_id] = {
            "started_at": started_at,
            "chunk_count": 0,
            "real_probs": [],
            "fake_probs": [],
        }

    logger.info("Realtime session started: %s", session_id)
    return {
        "session_id": session_id,
        "status": "started",
        "started_at": started_at,
    }


@app.post("/realtime/chunk")
async def realtime_chunk(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
) -> Dict[str, Any]:
    """Process one realtime chunk and update rolling session state."""
    chunk_result = await process_audio_file(audio, include_raw_scores=True)

    with app.state.realtime_lock:
        session = _get_session_or_404(session_id)
        session["chunk_count"] += 1
        session["real_probs"].append(chunk_result["real_prob"])
        session["fake_probs"].append(chunk_result["fake_prob"])
        chunk_index = session["chunk_count"]
        rolling = _compute_rolling_result(session)

    return {
        "session_id": session_id,
        "chunk_index": chunk_index,
        "prediction": chunk_result["prediction"],
        "confidence": chunk_result["confidence"],
        "risk": chunk_result["risk"],
        "rolling_prediction": rolling["prediction"],
        "rolling_confidence": rolling["confidence"],
        "rolling_risk": rolling["risk"],
    }


@app.get("/realtime/status/{session_id}")
def realtime_status(session_id: str) -> Dict[str, Any]:
    """Return current realtime session status without ending it."""
    with app.state.realtime_lock:
        session = _get_session_or_404(session_id)
        rolling = _compute_rolling_result(session)
        chunk_count = int(session["chunk_count"])

    return {
        "session_id": session_id,
        "chunks_processed": chunk_count,
        "prediction": rolling["prediction"] if chunk_count else None,
        "confidence": rolling["confidence"] if chunk_count else None,
        "risk": rolling["risk"] if chunk_count else None,
        "status": "active",
    }


@app.post("/realtime/end")
def realtime_end(payload: RealtimeEndRequest) -> Dict[str, Any]:
    """End session and return final aggregated prediction across all chunks."""
    with app.state.realtime_lock:
        session = app.state.realtime_sessions.pop(payload.session_id, None)
        if session is None:
            raise HTTPException(
                status_code=404, detail=f"Session not found: {payload.session_id}")
        rolling = _compute_rolling_result(session)
        chunk_count = int(session["chunk_count"])

    logger.info("Realtime session ended: %s, chunks=%d",
                payload.session_id, chunk_count)
    return {
        "session_id": payload.session_id,
        "chunks_processed": chunk_count,
        "prediction": rolling["prediction"] if chunk_count else None,
        "confidence": rolling["confidence"] if chunk_count else None,
        "risk": rolling["risk"] if chunk_count else None,
        "status": "ended",
    }


@app.post("/voice-match/start")
async def voice_match_start(suspect_audio: UploadFile = File(...)) -> Dict[str, Any]:
    """Start a voice-match session by uploading suspect reference audio."""
    suspect_filename = suspect_audio.filename or "suspect_audio"
    suspect_features = await extract_uploaded_features(suspect_audio)
    session_id = uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()

    with app.state.voice_match_lock:
        app.state.voice_match_sessions[session_id] = {
            "started_at": started_at,
            "suspect_filename": suspect_filename,
            "suspect_features": suspect_features,
            "chunk_count": 0,
            "match_percents": [],
            "original_percents": [],
            "modified_percents": [],
            "suspicious_word_hits": {},
        }

    logger.info("Voice match session started: %s", session_id)
    return {
        "session_id": session_id,
        "status": "started",
        "started_at": started_at,
        "suspect_filename": suspect_filename,
    }


@app.post("/voice-match/chunk")
async def voice_match_chunk(
    session_id: str = Form(...),
    live_audio: UploadFile = File(...),
    transcript: str = Form(default=""),
) -> Dict[str, Any]:
    """Compare one live chunk to suspect reference and return match percentage."""
    probe_features = await extract_uploaded_features(live_audio)
    real_prob, fake_prob = predict_probabilities(probe_features)
    deepfake_prediction, deepfake_confidence, deepfake_risk = build_result_from_probabilities(
        real_prob,
        fake_prob,
    )
    original_percent, modified_percent = compute_original_modified_percentages(
        real_prob, fake_prob)
    suspicious = detect_suspicious_keywords(transcript)

    with app.state.voice_match_lock:
        session = _get_voice_match_session_or_404(session_id)
        similarity = compute_cosine_similarity(
            session["suspect_features"], probe_features)
        chunk_match_percent = similarity_to_percent(similarity)
        chunk_match_level = determine_match_level(chunk_match_percent)
        edit_signals = detect_edit_signals(
            probe_features, fake_prob, session["suspect_features"])

        session["chunk_count"] += 1
        session["match_percents"].append(chunk_match_percent)
        session["original_percents"].append(original_percent)
        session["modified_percents"].append(modified_percent)

        for keyword in suspicious["keywords"]:
            session["suspicious_word_hits"][keyword] = int(
                session["suspicious_word_hits"].get(keyword, 0)) + 1

        chunk_index = int(session["chunk_count"])

        rolling_match_percent = float(np.mean(session["match_percents"]))
        rolling_match_level = determine_match_level(rolling_match_percent)
        rolling_original_percent = float(np.mean(session["original_percents"]))
        rolling_modified_percent = float(np.mean(session["modified_percents"]))
        rolling_suspicious_keywords = sorted(
            session["suspicious_word_hits"].items(),
            key=lambda item: (-item[1], item[0]),
        )

    return {
        "session_id": session_id,
        "chunk_index": chunk_index,
        "chunk_match_percent": chunk_match_percent,
        "chunk_match_level": chunk_match_level,
        "rolling_match_percent": rolling_match_percent,
        "rolling_match_level": rolling_match_level,
        "deepfake_prediction": deepfake_prediction,
        "deepfake_confidence": deepfake_confidence,
        "deepfake_risk": deepfake_risk,
        "original_percent": original_percent,
        "modified_percent": modified_percent,
        "rolling_original_percent": rolling_original_percent,
        "rolling_modified_percent": rolling_modified_percent,
        "suspicious_keywords": suspicious["keywords"],
        "suspicious_word_count": suspicious["count"],
        "rolling_suspicious_keywords": [keyword for keyword, _ in rolling_suspicious_keywords[:10]],
        "edit_signals": edit_signals,
    }


@app.get("/voice-match/status/{session_id}")
def voice_match_status(session_id: str) -> Dict[str, Any]:
    """Get current voice-match session status without ending it."""
    with app.state.voice_match_lock:
        session = _get_voice_match_session_or_404(session_id)
        chunk_count = int(session["chunk_count"])

        if chunk_count == 0:
            return {
                "session_id": session_id,
                "status": "active",
                "suspect_filename": session["suspect_filename"],
                "chunks_processed": 0,
                "rolling_match_percent": None,
                "rolling_match_level": None,
                "rolling_original_percent": None,
                "rolling_modified_percent": None,
                "rolling_suspicious_keywords": [],
            }

        rolling_match_percent = float(np.mean(session["match_percents"]))
        rolling_match_level = determine_match_level(rolling_match_percent)
        rolling_original_percent = float(np.mean(session["original_percents"]))
        rolling_modified_percent = float(np.mean(session["modified_percents"]))
        rolling_suspicious_keywords = sorted(
            session["suspicious_word_hits"].items(),
            key=lambda item: (-item[1], item[0]),
        )

    return {
        "session_id": session_id,
        "status": "active",
        "suspect_filename": session["suspect_filename"],
        "chunks_processed": chunk_count,
        "rolling_match_percent": rolling_match_percent,
        "rolling_match_level": rolling_match_level,
        "rolling_original_percent": rolling_original_percent,
        "rolling_modified_percent": rolling_modified_percent,
        "rolling_suspicious_keywords": [keyword for keyword, _ in rolling_suspicious_keywords[:10]],
    }


@app.post("/voice-match/end")
def voice_match_end(payload: VoiceMatchEndRequest) -> Dict[str, Any]:
    """End voice-match session and return final rolling match result."""
    with app.state.voice_match_lock:
        session = app.state.voice_match_sessions.pop(payload.session_id, None)
        if session is None:
            raise HTTPException(
                status_code=404, detail=f"Voice match session not found: {payload.session_id}")

        chunk_count = int(session["chunk_count"])
        if chunk_count == 0:
            return {
                "session_id": payload.session_id,
                "status": "ended",
                "suspect_filename": session["suspect_filename"],
                "chunks_processed": 0,
                "final_match_percent": None,
                "final_match_level": None,
                "final_original_percent": None,
                "final_modified_percent": None,
                "suspicious_keywords": [],
            }

        final_match_percent = float(np.mean(session["match_percents"]))
        final_match_level = determine_match_level(final_match_percent)
        final_original_percent = float(np.mean(session["original_percents"]))
        final_modified_percent = float(np.mean(session["modified_percents"]))
        suspicious_keywords = sorted(
            session["suspicious_word_hits"].items(),
            key=lambda item: (-item[1], item[0]),
        )

    logger.info("Voice match session ended: %s, chunks=%d",
                payload.session_id, chunk_count)
    return {
        "session_id": payload.session_id,
        "status": "ended",
        "suspect_filename": session["suspect_filename"],
        "chunks_processed": chunk_count,
        "final_match_percent": final_match_percent,
        "final_match_level": final_match_level,
        "final_original_percent": final_original_percent,
        "final_modified_percent": final_modified_percent,
        "suspicious_keywords": [keyword for keyword, _ in suspicious_keywords[:10]],
    }


@app.post("/voice-insights/analyze")
async def voice_insights_analyze(
    audio: UploadFile = File(...),
    transcript: str = Form(default=""),
) -> Dict[str, Any]:
    """Analyze uploaded audio for original/modified ratio, suspicious words, and edit hints."""
    features = await extract_uploaded_features(audio)
    real_prob, fake_prob = predict_probabilities(features)
    prediction, confidence, risk = build_result_from_probabilities(
        real_prob, fake_prob)
    original_percent, modified_percent = compute_original_modified_percentages(
        real_prob, fake_prob)
    suspicious = detect_suspicious_keywords(transcript)
    edit_signals = detect_edit_signals(features, fake_prob)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "risk": risk,
        "original_percent": original_percent,
        "modified_percent": modified_percent,
        "suspicious_keywords": suspicious["keywords"],
        "suspicious_word_count": suspicious["count"],
        "edit_signals": edit_signals,
    }


@app.post("/live-call/reference")
async def live_call_reference_upload(reference_audio: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a reference voice profile for live-call speaker matching."""
    reference_features = await extract_uploaded_features(reference_audio)
    reference_id = uuid4().hex[:12]
    created_at = _utc_now_iso()
    filename = reference_audio.filename or "reference_audio"

    with app.state.live_call_reference_lock:
        app.state.live_call_references[reference_id] = reference_features
        app.state.live_call_reference_meta[reference_id] = {
            "reference_id": reference_id,
            "filename": filename,
            "created_at": created_at,
        }

    return {
        "reference_id": reference_id,
        "filename": filename,
        "created_at": created_at,
        "status": "ready",
    }


@app.get("/live-call/references")
def live_call_references() -> Dict[str, Any]:
    """List available live-call reference profiles."""
    with app.state.live_call_reference_lock:
        items = list(app.state.live_call_reference_meta.values())
    items.sort(key=lambda item: item["created_at"], reverse=True)
    return {"references": items}


@app.post("/live-call/start")
def live_call_start(
    call_id: str = Form(default=""),
    reference_id: str = Form(default=""),
    source: str = Form(default="manual"),
) -> Dict[str, Any]:
    """Start a live-call analysis session."""
    normalized_call_id = (call_id or "").strip() or uuid4().hex
    normalized_reference_id = (reference_id or "").strip() or None
    normalized_source = (source or "manual").strip() or "manual"

    with app.state.live_call_lock:
        if normalized_call_id in app.state.live_call_sessions:
            raise HTTPException(
                status_code=409, detail=f"Live call session already exists: {normalized_call_id}")
        session = _create_live_call_session(
            call_id=normalized_call_id,
            source=normalized_source,
            reference_id=normalized_reference_id,
        )
        snapshot = _build_live_call_snapshot(session)

    return {
        "status": "started",
        **snapshot,
    }


@app.post("/live-call/chunk")
async def live_call_chunk(
    call_id: str = Form(...),
    audio: UploadFile = File(...),
    transcript: str = Form(default=""),
) -> Dict[str, Any]:
    """Process one live-call chunk for an existing session."""
    logger.info("Live-call chunk received: call_id=%s, audio filename=%s, transcript=%s",
                call_id, audio.filename, transcript[:50] if transcript else "")

    probe_features = await extract_uploaded_features(audio)

    with app.state.live_call_lock:
        session = _get_live_call_session_or_404(call_id)
        if session["ended_at"] is not None:
            raise HTTPException(
                status_code=400, detail=f"Live call session already ended: {call_id}")
        result = _apply_live_call_chunk(session, probe_features, transcript)

    logger.info("Chunk processed successfully: result=%s",
                result.get("deepfake_prediction"))
    return result


@app.get("/live-call/status/{call_id}")
def live_call_status(call_id: str) -> Dict[str, Any]:
    """Get status for one live-call session."""
    with app.state.live_call_lock:
        session = _get_live_call_session_or_404(call_id)
        snapshot = _build_live_call_snapshot(session)
    return snapshot


@app.get("/live-call/active")
def live_call_active(limit: int = 20, include_ended: bool = False) -> Dict[str, Any]:
    """List recent live-call sessions for dashboard polling."""
    safe_limit = max(1, min(int(limit), 200))
    with app.state.live_call_lock:
        snapshots = []
        for session in app.state.live_call_sessions.values():
            if not include_ended and session["ended_at"] is not None:
                continue
            snapshots.append(_build_live_call_snapshot(session))

    snapshots.sort(key=lambda item: item["updated_at"], reverse=True)
    return {
        "total": len(snapshots),
        "calls": snapshots[:safe_limit],
    }


@app.post("/live-call/end")
def live_call_end(payload: LiveCallEndRequest) -> Dict[str, Any]:
    """Mark a live-call session as ended."""
    with app.state.live_call_lock:
        session = _get_live_call_session_or_404(payload.call_id)
        ended_at = _utc_now_iso()
        session["ended_at"] = ended_at
        session["updated_at"] = ended_at
        session["audio_buffer"] = bytearray()
        snapshot = _build_live_call_snapshot(session)

    return {
        "status": "ended",
        **snapshot,
    }


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(content=b"", status_code=204, media_type="image/x-icon")


@app.websocket("/live-call/twilio-stream")
async def live_call_twilio_stream(websocket: WebSocket) -> None:
    """Receive Twilio media stream events and process audio chunks in realtime."""
    await websocket.accept()
    active_call_id: str | None = None

    try:
        while True:
            raw_message = await websocket.receive_text()
            try:
                payload = json.loads(raw_message)
            except json.JSONDecodeError:
                logger.warning("Ignored invalid Twilio websocket payload.")
                continue

            event = str(payload.get("event", "")).lower()

            if event in {"connected", "start"}:
                if event == "connected":
                    continue

                start_info = payload.get("start") or {}
                stream_sid = start_info.get("streamSid")
                call_id = start_info.get(
                    "callSid") or stream_sid or uuid4().hex
                custom_parameters = start_info.get("customParameters") or {}
                reference_id = None
                if isinstance(custom_parameters, dict):
                    reference_id = custom_parameters.get(
                        "reference_id") or custom_parameters.get("referenceId")

                with app.state.live_call_lock:
                    session = app.state.live_call_sessions.get(call_id)
                    if session is None:
                        try:
                            session = _create_live_call_session(
                                call_id=call_id,
                                source="twilio",
                                reference_id=reference_id,
                                stream_sid=stream_sid,
                            )
                        except HTTPException:
                            logger.warning(
                                "Twilio start event provided invalid reference_id=%s. Starting without reference.",
                                reference_id,
                            )
                            session = _create_live_call_session(
                                call_id=call_id,
                                source="twilio",
                                reference_id=None,
                                stream_sid=stream_sid,
                            )
                    else:
                        session["updated_at"] = _utc_now_iso()
                        if stream_sid:
                            session["stream_sid"] = stream_sid

                active_call_id = call_id
                logger.info(
                    "Twilio live-call session started: call_id=%s stream_sid=%s", call_id, stream_sid)
                continue

            if event == "media":
                media_info = payload.get("media") or {}
                stream_sid = media_info.get("streamSid")
                media_payload = media_info.get("payload")
                if not media_payload:
                    continue

                if active_call_id is None and stream_sid:
                    with app.state.live_call_lock:
                        for session in app.state.live_call_sessions.values():
                            if session.get("stream_sid") == stream_sid and session["ended_at"] is None:
                                active_call_id = session["call_id"]
                                break

                if active_call_id is None:
                    continue

                try:
                    ulaw_bytes = base64.b64decode(media_payload)
                except Exception:
                    logger.warning(
                        "Invalid Twilio media payload for call_id=%s", active_call_id)
                    continue

                logger.debug("Twilio media event: payload size=%d bytes, decoded ulaw=%d bytes",
                             len(media_payload) if media_payload else 0, len(ulaw_bytes))

                chunks_to_process: list[bytes] = []
                with app.state.live_call_lock:
                    session = app.state.live_call_sessions.get(active_call_id)
                    if session is None:
                        session = _create_live_call_session(
                            call_id=active_call_id,
                            source="twilio",
                            stream_sid=stream_sid,
                        )
                    if stream_sid and not session.get("stream_sid"):
                        session["stream_sid"] = stream_sid
                    session["audio_buffer"].extend(ulaw_bytes)
                    session["updated_at"] = _utc_now_iso()

                    logger.debug("Audio buffer size: %d bytes, need %d for chunk",
                                 len(session["audio_buffer"]), LIVE_CALL_CHUNK_BYTES)

                    while len(session["audio_buffer"]) >= LIVE_CALL_CHUNK_BYTES:
                        chunk = bytes(
                            session["audio_buffer"][:LIVE_CALL_CHUNK_BYTES])
                        del session["audio_buffer"][:LIVE_CALL_CHUNK_BYTES]
                        chunks_to_process.append(chunk)
                        logger.debug("Extracted chunk from buffer, %d chunks ready for processing", len(
                            chunks_to_process))

                for ulaw_chunk in chunks_to_process:
                    try:
                        wav_bytes = ulaw_to_wav_bytes(
                            ulaw_chunk, LIVE_CALL_SAMPLE_RATE)
                        probe_features = extract_features_from_wav_bytes(
                            wav_bytes)
                        with app.state.live_call_lock:
                            session = app.state.live_call_sessions.get(
                                active_call_id)
                            if session is None or session["ended_at"] is not None:
                                break
                            chunk_result = _apply_live_call_chunk(
                                session, probe_features, "")
                        logger.info(
                            "Twilio live-call chunk processed call_id=%s chunk=%s risk=%s",
                            active_call_id,
                            chunk_result["chunk_index"],
                            chunk_result["deepfake_risk"],
                        )
                    except HTTPException as exc:
                        logger.warning(
                            "Twilio live-call chunk processing warning for call_id=%s: %s", active_call_id, exc.detail)
                    except Exception as exc:
                        logger.exception(
                            "Twilio live-call chunk processing failed for call_id=%s: %s", active_call_id, exc)

                continue

            if event == "stop":
                stop_info = payload.get("stop") or {}
                stop_call_id = stop_info.get("callSid") or active_call_id
                if stop_call_id:
                    with app.state.live_call_lock:
                        session = app.state.live_call_sessions.get(
                            stop_call_id)
                        if session is not None:
                            ended_at = _utc_now_iso()
                            session["ended_at"] = ended_at
                            session["updated_at"] = ended_at
                            session["audio_buffer"] = bytearray()
                    logger.info(
                        "Twilio live-call session ended: call_id=%s", stop_call_id)
                active_call_id = None
                continue

    except WebSocketDisconnect:
        logger.info("Twilio live-call websocket disconnected.")
    except Exception as exc:
        logger.exception("Twilio live-call websocket failure: %s", exc)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.exception_handler(HTTPException)
async def handle_http_exception(_, exc: HTTPException) -> JSONResponse:
    """Ensure all HTTP errors return JSON in a stable format."""
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.exception_handler(Exception)
async def handle_unexpected_exception(_, exc: Exception) -> JSONResponse:
    """Fallback handler for uncaught exceptions."""
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})
