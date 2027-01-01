"""Unit tests for narrow, non-deceptive visual event detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.vision.event_detector import VisualEventRecord, detect_visual_events_for_window


def test_detect_visual_events_audio_first_with_vlm_mocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "session.mp4"
    video.write_bytes(b"mp4")

    monkeypatch.setattr(
        "backend.app.vision.event_detector.sample_window_frames",
        lambda *args, **kwargs: [(10.0, b"jpg1"), (11.0, b"jpg2")],
    )
    monkeypatch.setattr(
        "backend.app.vision.event_detector.detect_head_turns_mediapipe",
        lambda frames, session_id, claim_id=None: [
            VisualEventRecord(
                event_id="VE_HT_1",
                session_id=session_id,
                claim_id=claim_id,
                event_type="head_turn",
                start_seconds=10.0,
                end_seconds=11.0,
                description="Observable head orientation shift.",
                confidence=0.72,
            )
        ],
    )
    monkeypatch.setattr(
        "backend.app.vision.event_detector._call_vlm_endpoint",
        lambda **_: json.dumps(
            {
                "events": [
                    {
                        "event_type": "possible_note_exchange",
                        "start_seconds": 10.2,
                        "end_seconds": 11.0,
                        "description": "Speaker appears to look down at a handed paper note.",
                        "confidence": 0.55,
                        "limitation_note": "Partially occluded by bench.",
                    }
                ]
            }
        ),
    )

    events = detect_visual_events_for_window(
        video_path=video,
        session_id="SESSION_01",
        start_seconds=10.0,
        end_seconds=12.0,
        claim_id="C_001",
        use_vlm=True,
    )

    assert len(events) == 2
    assert all(e.separate_from_claim_reasoning is True for e in events)
    assert events[0].event_type == "head_turn"
    assert events[1].event_type == "possible_note_exchange"
    assert events[1].claim_id == "C_001"
