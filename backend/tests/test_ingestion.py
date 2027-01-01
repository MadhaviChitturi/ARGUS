"""Unit tests for media ingestion with mocked FFmpeg probes and extraction."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from backend.app.ingestion.media_ingest import (
    MediaManifest,
    ingest_media,
    probe_media,
    to_session_time,
)


FAKE_PROBE_VIDEO = {
    "format": {"duration": "125.5"},
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "r_frame_rate": "25/1"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
    ],
}

FAKE_PROBE_AUDIO_ONLY = {
    "format": {"duration": "60.0"},
    "streams": [
        {"codec_type": "audio", "codec_name": "mp3", "sample_rate": "44100"},
    ],
}


def test_probe_media_video_and_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dummy = tmp_path / "debate.mp4"
    dummy.write_bytes(b"fake-mp4-bytes")

    monkeypatch.setattr("backend.app.ingestion.media_ingest.ffmpeg.probe", lambda _: FAKE_PROBE_VIDEO)
    meta = probe_media(dummy)

    assert meta.duration_seconds == 125.5
    assert meta.fps == 25.0
    assert meta.sample_rate == 48000
    assert meta.video_codec == "h264"
    assert meta.audio_codec == "aac"


def test_ingest_media_creates_manifest_and_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    media_file = tmp_path / "session_01.mp4"
    media_file.write_bytes(b"parliamentary-video-content")

    monkeypatch.setattr("backend.app.ingestion.media_ingest.ffmpeg.probe", lambda _: FAKE_PROBE_VIDEO)

    mock_stream = MagicMock()
    mock_stream.output.return_value = mock_stream
    mock_stream.overwrite_output.return_value = mock_stream
    mock_stream.run.return_value = (b"", b"")
    monkeypatch.setattr("backend.app.ingestion.media_ingest.ffmpeg.input", lambda _: mock_stream)

    manifests_dir = tmp_path / "manifests"
    audio_dir = tmp_path / "audio"

    manifest = ingest_media(
        media_path=media_file,
        session_id="SESSION_01",
        source_name="UK Parliament Live",
        session_date="2025-02-10",
        media_offset_seconds=120.0,
        manifests_dir=manifests_dir,
        audio_output_dir=audio_dir,
    )

    assert isinstance(manifest, MediaManifest)
    assert manifest.session_id == "SESSION_01"
    assert manifest.duration_seconds == 125.5
    assert manifest.video_path == media_file.as_posix()
    assert manifest.audio_path == (audio_dir / "SESSION_01.wav").as_posix()
    assert manifest.source_timestamp_basis == "session_relative"
    assert manifest.media_offset_seconds == 120.0
    assert manifest.file_id.startswith("SESSION_01_")
    assert len(manifest.sha256) == 64

    saved_json = json.loads((manifests_dir / "SESSION_01_manifest.json").read_text(encoding="utf-8"))
    assert saved_json["sha256"] == manifest.sha256
    mock_stream.output.assert_called_once()
    _, kwargs = mock_stream.output.call_args
    assert kwargs["ac"] == 1
    assert kwargs["ar"] == 16000


def test_ingest_audio_only_sets_video_path_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_file = tmp_path / "session_02.mp3"
    audio_file.write_bytes(b"audio-only")

    monkeypatch.setattr("backend.app.ingestion.media_ingest.ffmpeg.probe", lambda _: FAKE_PROBE_AUDIO_ONLY)
    mock_stream = MagicMock()
    mock_stream.output.return_value = mock_stream
    mock_stream.overwrite_output.return_value = mock_stream
    mock_stream.run.return_value = (b"", b"")
    monkeypatch.setattr("backend.app.ingestion.media_ingest.ffmpeg.input", lambda _: mock_stream)

    manifest = ingest_media(
        media_path=audio_file,
        session_id="SESSION_02",
        source_name="LaCour",
        session_date="2025-02-11",
        manifests_dir=tmp_path / "manifests",
        audio_output_dir=tmp_path / "audio",
    )

    assert manifest.video_path is None
    assert manifest.source_timestamp_basis == "media_relative"
    assert to_session_time(10.0, 15.0) == 25.0


def test_ingest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_media(
            media_path=tmp_path / "does_not_exist.mp4",
            session_id="SESSION_99",
            source_name="Unknown",
            session_date="2025-01-01",
        )
