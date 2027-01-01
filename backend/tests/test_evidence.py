"""Unit tests for FFmpeg evidence clip retrieval, caching, and source-timestamp preservation."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.claims.extractor import AtomicClaim
from backend.app.evidence.clip_retriever import retrieve_evidence_clip, retrieve_paired_evidence
from backend.app.ingestion.media_ingest import MediaManifest, MediaMetadata


def _make_manifest(tmp_path: Path, with_video: bool = True) -> MediaManifest:
    audio = tmp_path / "session.wav"
    audio.write_bytes(b"RIFF")
    video = tmp_path / "session.mp4"
    if with_video:
        video.write_bytes(b"MP4")
    return MediaManifest(
        file_id="SESSION_01_abc",
        session_id="SESSION_01",
        source_name="UK Parliament Live",
        session_date="2025-02-10",
        sha256="a" * 64,
        duration_seconds=120.0,
        audio_path=audio.as_posix(),
        video_path=video.as_posix() if with_video else None,
        source_timestamp_basis="media_relative",
        media_offset_seconds=0.0,
        metadata=MediaMetadata(duration_seconds=120.0, fps=25.0 if with_video else None),
    )


def _make_claim(claim_id: str, start: float, end: float) -> AtomicClaim:
    return AtomicClaim(
        claim_id=claim_id,
        speaker_id="SPEAKER_01",
        session_id="SESSION_01",
        start_seconds=start,
        end_seconds=end,
        claim_text="No additional funding was allocated.",
        subject="government",
        predicate="allocated",
        object="funding",
        topic="budget",
        polarity="negative",
        modality="asserted",
        source_span="No additional funding was allocated.",
        extraction_confidence=0.9,
    )


def test_retrieve_evidence_clip_slices_and_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = _make_manifest(tmp_path, with_video=True)
    claim = _make_claim("C_001", start=15.0, end=22.0)

    slice_calls: list[Path] = []

    def fake_slice(source_path: Path, output_path: Path, **_: object) -> None:
        slice_calls.append(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"sliced-mp4")

    monkeypatch.setattr("backend.app.evidence.clip_retriever._slice_media_ffmpeg", fake_slice)

    clips_root = tmp_path / "clips"
    clip1 = retrieve_evidence_clip(claim, manifest, padding_seconds=5.0, clips_root=clips_root)
    assert clip1.media_type == "video"
    assert clip1.source_start_seconds == 15.0
    assert clip1.source_end_seconds == 22.0
    assert clip1.clip_start_seconds == 10.0
    assert clip1.clip_end_seconds == 27.0
    assert clip1.cached is False
    assert len(slice_calls) == 1

    # Second call should reuse cached clip without calling FFmpeg
    clip2 = retrieve_evidence_clip(claim, manifest, padding_seconds=5.0, clips_root=clips_root)
    assert clip2.cached is True
    assert len(slice_calls) == 1


def test_retrieve_paired_evidence_audio_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = _make_manifest(tmp_path, with_video=False)
    claim_a = _make_claim("C_A", start=2.0, end=8.0)
    claim_b = _make_claim("C_B", start=110.0, end=118.0)

    monkeypatch.setattr(
        "backend.app.evidence.clip_retriever._slice_media_ffmpeg",
        lambda source_path, output_path, **_: (
            output_path.parent.mkdir(parents=True, exist_ok=True),
            output_path.write_bytes(b"wav"),
        ),
    )

    paired = retrieve_paired_evidence(
        finding_id="F_001",
        claim_a=claim_a,
        manifest_a=manifest,
        claim_b=claim_b,
        manifest_b=manifest,
        padding_seconds=5.0,
        clips_root=tmp_path / "clips",
    )
    assert paired.clip_a.media_type == "audio"
    assert paired.clip_a.clip_start_seconds == 0.0
    assert paired.clip_b.clip_end_seconds == 120.0
