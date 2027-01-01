"""FFmpeg evidence clip slicing and source-timestamp preservation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import ffmpeg
from pydantic import BaseModel, Field

from backend.app.claims.extractor import AtomicClaim
from backend.app.ingestion.media_ingest import MediaManifest


class EvidenceClip(BaseModel):
    """Playable evidence clip metadata preserving original source timestamps."""

    claim_id: str
    session_id: str
    clip_path: str
    media_type: str  # "video" or "audio"
    source_start_seconds: float = Field(..., ge=0.0)
    source_end_seconds: float = Field(..., ge=0.0)
    clip_start_seconds: float = Field(..., ge=0.0)
    clip_end_seconds: float = Field(..., ge=0.0)
    padding_seconds: float = Field(..., ge=0.0)
    source_span: str
    source_timestamp_basis: str
    cached: bool = False


class PairedEvidence(BaseModel):
    """Paired evidence clips for a claim-comparison finding."""

    finding_id: str
    clip_a: EvidenceClip
    clip_b: EvidenceClip


def _slice_media_ffmpeg(
    source_path: Path,
    output_path: Path,
    clip_start: float,
    clip_end: float,
    is_video: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, clip_end - clip_start)
    stream = ffmpeg.input(str(source_path), ss=clip_start, t=duration)
    if is_video:
        out = stream.output(str(output_path), vcodec="libx264", acodec="aac", movflags="faststart")
    else:
        out = stream.output(str(output_path), acodec="pcm_s16le")
    out.overwrite_output().run(capture_stdout=True, capture_stderr=True)


def retrieve_evidence_clip(
    claim: AtomicClaim,
    manifest: MediaManifest,
    padding_seconds: Optional[float] = None,
    clips_root: str | Path = "data/manifests/clips",
) -> EvidenceClip:
    """Slice and cache a playable video/audio clip around a claim's exact source timestamps."""
    pad = (
        padding_seconds
        if padding_seconds is not None
        else float(os.getenv("CLIP_PADDING_SECONDS", "5.0"))
    )

    is_video = manifest.video_path is not None
    source_path = Path(manifest.video_path if is_video and manifest.video_path else manifest.audio_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Source media not found for clip slicing: {source_path}")

    clip_start = max(0.0, round(claim.start_seconds - pad, 3))
    clip_end = min(manifest.duration_seconds, round(claim.end_seconds + pad, 3))
    if clip_end <= clip_start:
        clip_end = round(clip_start + 1.0, 3)

    ext = ".mp4" if is_video else ".wav"
    out_path = Path(clips_root) / claim.session_id / f"{claim.claim_id}{ext}"

    was_cached = out_path.exists()
    if not was_cached:
        _slice_media_ffmpeg(
            source_path=source_path,
            output_path=out_path,
            clip_start=clip_start,
            clip_end=clip_end,
            is_video=is_video,
        )

    return EvidenceClip(
        claim_id=claim.claim_id,
        session_id=claim.session_id,
        clip_path=out_path.as_posix(),
        media_type="video" if is_video else "audio",
        source_start_seconds=claim.start_seconds,
        source_end_seconds=claim.end_seconds,
        clip_start_seconds=clip_start,
        clip_end_seconds=clip_end,
        padding_seconds=pad,
        source_span=claim.source_span,
        source_timestamp_basis=manifest.source_timestamp_basis,
        cached=was_cached,
    )


def retrieve_paired_evidence(
    finding_id: str,
    claim_a: AtomicClaim,
    manifest_a: MediaManifest,
    claim_b: AtomicClaim,
    manifest_b: MediaManifest,
    padding_seconds: Optional[float] = None,
    clips_root: str | Path = "data/manifests/clips",
) -> PairedEvidence:
    """Retrieve paired playable clips for both claims in a comparison finding."""
    clip_a = retrieve_evidence_clip(
        claim=claim_a,
        manifest=manifest_a,
        padding_seconds=padding_seconds,
        clips_root=clips_root,
    )
    clip_b = retrieve_evidence_clip(
        claim=claim_b,
        manifest=manifest_b,
        padding_seconds=padding_seconds,
        clips_root=clips_root,
    )
    return PairedEvidence(finding_id=finding_id, clip_a=clip_a, clip_b=clip_b)
