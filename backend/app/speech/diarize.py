"""Speaker diarization using pyannote.audio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class SpeakerTurn(BaseModel):
    """Anonymous speaker turn produced by diarization."""

    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    anonymous_speaker_id: str


def _load_diarization_pipeline(pipeline_name: str, hf_token: str) -> Any:
    from pyannote.audio import Pipeline

    return Pipeline.from_pretrained(pipeline_name, use_auth_token=hf_token)


def diarize_audio(
    audio_path: str | Path,
    hf_token: Optional[str] = None,
    pipeline_name: str = "pyannote/speaker-diarization-3.1",
    num_speakers: Optional[int] = None,
) -> list[SpeakerTurn]:
    """Run pyannote.audio speaker diarization and return sorted anonymous speaker turns."""
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required for pyannote.audio diarization.")

    pipeline = _load_diarization_pipeline(pipeline_name=pipeline_name, hf_token=token)
    kwargs: dict[str, Any] = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    diarization = pipeline(str(src), **kwargs)
    turns: list[SpeakerTurn] = []
    for turn, _, speaker_label in diarization.itertracks(yield_label=True):
        turns.append(
            SpeakerTurn(
                start_seconds=round(float(turn.start), 3),
                end_seconds=round(float(turn.end), 3),
                anonymous_speaker_id=str(speaker_label),
            )
        )
    turns.sort(key=lambda t: (t.start_seconds, t.end_seconds))
    return turns
