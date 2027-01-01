"""Unit tests for ASR transcription, diarization, and speaker alignment."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.speech.diarize import SpeakerTurn, diarize_audio
from backend.app.speech.speaker_mapper import align_and_save_transcript
from backend.app.speech.transcribe import TranscriptSegment, load_existing_transcript, transcribe_audio


def test_transcribe_audio_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav_file = tmp_path / "session.wav"
    wav_file.write_bytes(b"RIFF")

    fake_segments = [
        SimpleNamespace(start=0.0, end=4.2, text=" No additional funding was allocated. ", avg_logprob=-0.21),
        SimpleNamespace(start=4.2, end=5.0, text="   ", avg_logprob=-0.5),
    ]
    fake_model = SimpleNamespace(
        transcribe=lambda *args, **kwargs: (iter(fake_segments), SimpleNamespace(language="en"))
    )
    monkeypatch.setattr("backend.app.speech.transcribe._load_whisper_model", lambda **_: fake_model)

    result = transcribe_audio(wav_file)
    assert len(result) == 1
    assert result[0].text == "No additional funding was allocated."
    assert result[0].start_seconds == 0.0
    assert result[0].end_seconds == 4.2
    assert result[0].language == "en"


def test_load_existing_transcript(tmp_path: Path) -> None:
    transcript_json = tmp_path / "aligned.json"
    transcript_json.write_text(
        json.dumps({"segments": [{"start_seconds": 1.0, "end_seconds": 3.5, "text": "Hello."}]}),
        encoding="utf-8",
    )
    segs = load_existing_transcript(transcript_json)
    assert len(segs) == 1
    assert segs[0].text == "Hello."


def test_diarize_audio_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wav_file = tmp_path / "session.wav"
    wav_file.write_bytes(b"RIFF")

    fake_tracks = [
        (SimpleNamespace(start=5.0, end=10.0), None, "SPEAKER_01"),
        (SimpleNamespace(start=0.0, end=4.8), None, "SPEAKER_00"),
    ]
    fake_diarization = SimpleNamespace(itertracks=lambda yield_label=True: fake_tracks)
    monkeypatch.setattr(
        "backend.app.speech.diarize._load_diarization_pipeline",
        lambda **_: (lambda *args, **kwargs: fake_diarization),
    )

    turns = diarize_audio(wav_file, hf_token="hf_test_token")
    assert [t.anonymous_speaker_id for t in turns] == ["SPEAKER_00", "SPEAKER_01"]


def test_align_and_save_transcript_respects_verified_vs_unknown(tmp_path: Path) -> None:
    segments = [
        TranscriptSegment(start_seconds=0.0, end_seconds=5.0, text="Claim one.", language="en"),
        TranscriptSegment(start_seconds=5.5, end_seconds=10.0, text="Claim two.", language="en"),
    ]
    turns = [
        SpeakerTurn(start_seconds=0.0, end_seconds=5.2, anonymous_speaker_id="SPEAKER_00"),
        SpeakerTurn(start_seconds=5.4, end_seconds=10.2, anonymous_speaker_id="SPEAKER_01"),
    ]

    result = align_and_save_transcript(
        session_id="SESSION_01",
        segments=segments,
        turns=turns,
        verified_mapping={"SPEAKER_00": "MP Jane Doe"},
        output_dir=tmp_path,
    )

    seg0, seg1 = result.segments
    assert seg0.speaker_name == "MP Jane Doe"
    assert seg0.identity_status == "verified"
    assert seg0.identity_confidence >= 0.9

    assert seg1.speaker_name is None
    assert seg1.identity_status == "unknown"
    assert seg1.identity_confidence < 0.5

    saved = tmp_path / "SESSION_01_transcript.json"
    assert saved.exists()
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["session_id"] == "SESSION_01"
    assert len(data["segments"]) == 2
