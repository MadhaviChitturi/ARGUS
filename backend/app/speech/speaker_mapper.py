"""Align ASR segments with diarization turns and map verified speaker metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from backend.app.speech.diarize import SpeakerTurn
from backend.app.speech.transcribe import TranscriptSegment

IdentityStatus = Literal["verified", "unknown", "ambiguous"]


class SpeakerMappingEntry(BaseModel):
    """Identity resolution status for an anonymous diarized speaker."""

    anonymous_speaker_id: str
    speaker_id: str
    speaker_name: Optional[str] = None
    identity_status: IdentityStatus
    identity_confidence: float = Field(..., ge=0.0, le=1.0)
    source: str = "unverified"


class AttributedSegment(BaseModel):
    """Transcript segment attributed to a speaker turn with identity uncertainty tracked."""

    segment_id: str
    session_id: str
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    text: str
    avg_logprob: Optional[float] = None
    language: str = "en"
    anonymous_speaker_id: str
    speaker_id: str
    speaker_name: Optional[str] = None
    identity_status: IdentityStatus
    identity_confidence: float = Field(..., ge=0.0, le=1.0)


class SessionTranscript(BaseModel):
    """Combined speaker-attributed transcript saved to data/sample_metadata/."""

    session_id: str
    segments: list[AttributedSegment]
    speakers: list[SpeakerMappingEntry]


def _compute_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _find_best_speaker(segment: TranscriptSegment, turns: list[SpeakerTurn]) -> tuple[str, bool]:
    """Return (anonymous_speaker_id, is_tie_ambiguous) by maximum temporal overlap."""
    overlap_by_speaker: dict[str, float] = {}
    for turn in turns:
        overlap = _compute_overlap(
            segment.start_seconds, segment.end_seconds, turn.start_seconds, turn.end_seconds
        )
        if overlap > 0.0:
            overlap_by_speaker[turn.anonymous_speaker_id] = (
                overlap_by_speaker.get(turn.anonymous_speaker_id, 0.0) + overlap
            )

    if not overlap_by_speaker:
        return "SPEAKER_UNKNOWN", True

    ranked = sorted(overlap_by_speaker.items(), key=lambda kv: kv[1], reverse=True)
    best_speaker, best_overlap = ranked[0]
    is_tie = len(ranked) > 1 and abs(ranked[1][1] - best_overlap) < 1e-3
    return best_speaker, is_tie


def _resolve_speaker_entry(
    anon_id: str,
    verified_mapping: dict[str, str],
    ambiguous_speakers: set[str],
    mapping_source: str,
) -> SpeakerMappingEntry:
    """Resolve real speaker name ONLY when verified metadata is supplied."""
    if anon_id == "SPEAKER_UNKNOWN" or anon_id in ambiguous_speakers:
        return SpeakerMappingEntry(
            anonymous_speaker_id=anon_id,
            speaker_id=anon_id,
            speaker_name=None,
            identity_status="ambiguous",
            identity_confidence=0.25,
            source="overlap_ambiguous" if anon_id in ambiguous_speakers else "no_diarization_overlap",
        )

    if anon_id in verified_mapping and verified_mapping[anon_id].strip():
        real_name = verified_mapping[anon_id].strip()
        return SpeakerMappingEntry(
            anonymous_speaker_id=anon_id,
            speaker_id=anon_id,
            speaker_name=real_name,
            identity_status="verified",
            identity_confidence=0.95,
            source=mapping_source,
        )

    return SpeakerMappingEntry(
        anonymous_speaker_id=anon_id,
        speaker_id=anon_id,
        speaker_name=None,
        identity_status="unknown",
        identity_confidence=0.0,
        source="unverified_diarization",
    )


def align_and_save_transcript(
    session_id: str,
    segments: list[TranscriptSegment],
    turns: list[SpeakerTurn],
    verified_mapping: Optional[dict[str, str]] = None,
    ambiguous_speakers: Optional[set[str]] = None,
    mapping_source: str = "session_metadata",
    output_dir: str | Path = "data/sample_metadata",
) -> SessionTranscript:
    """Align ASR segments with diarization turns and save to {session_id}_transcript.json."""
    verified = verified_mapping or {}
    ambiguous = set(ambiguous_speakers or set())

    attributed: list[AttributedSegment] = []
    speaker_registry: dict[str, SpeakerMappingEntry] = {}

    for idx, seg in enumerate(segments, start=1):
        anon_id, is_tie = _find_best_speaker(seg, turns)
        local_ambiguous = ambiguous | ({anon_id} if is_tie else set())
        entry = _resolve_speaker_entry(anon_id, verified, local_ambiguous, mapping_source)
        speaker_registry[anon_id] = entry

        attributed.append(
            AttributedSegment(
                segment_id=f"{session_id}_SEG_{idx:05d}",
                session_id=session_id,
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                text=seg.text,
                avg_logprob=seg.avg_logprob,
                language=seg.language,
                anonymous_speaker_id=anon_id,
                speaker_id=entry.speaker_id,
                speaker_name=entry.speaker_name,
                identity_status=entry.identity_status,
                identity_confidence=entry.identity_confidence,
            )
        )

    transcript = SessionTranscript(
        session_id=session_id,
        segments=attributed,
        speakers=list(speaker_registry.values()),
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_file = out_path / f"{session_id}_transcript.json"
    target_file.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    return transcript
