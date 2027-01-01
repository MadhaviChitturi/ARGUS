"""Speech-to-text transcription using faster-whisper or pre-aligned transcript JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    """Timestamped ASR segment."""

    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    text: str
    avg_logprob: Optional[float] = None
    language: str = "en"


def _load_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "int8",
    language: Optional[str] = "en",
) -> list[TranscriptSegment]:
    """Transcribe a 16kHz mono WAV file into timestamped segments via faster-whisper."""
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    model = _load_whisper_model(model_size=model_size, device=device, compute_type=compute_type)
    raw_segments, info = model.transcribe(str(src), language=language, vad_filter=True)
    detected_lang = getattr(info, "language", None) or language or "en"

    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start_seconds=round(float(seg.start), 3),
                end_seconds=round(float(seg.end), 3),
                text=text,
                avg_logprob=round(float(seg.avg_logprob), 4) if seg.avg_logprob is not None else None,
                language=detected_lang,
            )
        )
    return segments


def load_existing_transcript(transcript_path: str | Path) -> list[TranscriptSegment]:
    """Load an existing aligned transcript JSON (list of segments or {'segments': [...]})"""
    src = Path(transcript_path)
    if not src.exists():
        raise FileNotFoundError(f"Transcript file not found: {src}")

    payload = json.loads(src.read_text(encoding="utf-8"))
    raw_items = payload["segments"] if isinstance(payload, dict) and "segments" in payload else payload
    return [TranscriptSegment.model_validate(item) for item in raw_items]
