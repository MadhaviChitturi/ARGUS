"""Audio-first candidate window video sampler and narrow observable-event detector."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from pydantic import BaseModel, Field

from backend.app.vision.prompts import format_vision_event_prompt

ObservableEventType = Literal[
    "head_turn",
    "pause_hesitation",
    "visible_interaction",
    "possible_note_exchange",
    "whisper_like_speech",
]


class VisualEventRecord(BaseModel):
    """Observable visual/audio event kept strictly separate from claim reasoning."""

    event_id: str
    session_id: str
    claim_id: Optional[str] = None
    event_type: ObservableEventType
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    description: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    limitation_note: str = "Visual observation does not establish deception, intent, or truthfulness."
    detector_source: str = "mediapipe"
    separate_from_claim_reasoning: bool = True


def sample_window_frames(
    video_path: str | Path,
    start_seconds: float,
    end_seconds: float,
    sample_fps: float = 1.0,
    max_frames: int = 8,
) -> list[tuple[float, bytes]]:
    """Sample JPEG-encoded keyframes only within [start_seconds, end_seconds] via OpenCV."""
    import cv2

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {src}")

    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step_seconds = max(0.2, 1.0 / max(sample_fps, 0.1))
        frames: list[tuple[float, bytes]] = []
        t = max(0.0, start_seconds)
        while t <= end_seconds and len(frames) < max_frames:
            frame_idx = int(round(t * video_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            ok_enc, buf = cv2.imencode(".jpg", frame)
            if ok_enc:
                frames.append((round(t, 3), buf.tobytes()))
            t += step_seconds
        return frames
    finally:
        cap.release()


def detect_head_turns_mediapipe(
    frames: list[tuple[float, bytes]],
    session_id: str,
    claim_id: Optional[str] = None,
    yaw_shift_threshold: float = 0.08,
) -> list[VisualEventRecord]:
    """Detect noticeable horizontal nose-tip shifts across sampled frames using MediaPipe."""
    if len(frames) < 2:
        return []

    import cv2
    import mediapipe as mp
    import numpy as np

    events: list[VisualEventRecord] = []
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

    nose_x_series: list[tuple[float, float]] = []
    try:
        for ts, jpg_bytes in frames:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)
            if res.multi_face_landmarks:
                nose_tip = res.multi_face_landmarks[0].landmark[1]
                nose_x_series.append((ts, float(nose_tip.x)))
    finally:
        face_mesh.close()

    if len(nose_x_series) < 2:
        return []

    xs = [x for _, x in nose_x_series]
    shift = max(xs) - min(xs)
    if shift >= yaw_shift_threshold:
        events.append(
            VisualEventRecord(
                event_id=f"{session_id}_VE_HT_{int(nose_x_series[0][0] * 100)}",
                session_id=session_id,
                claim_id=claim_id,
                event_type="head_turn",
                start_seconds=nose_x_series[0][0],
                end_seconds=nose_x_series[-1][0],
                description=f"Observable horizontal head orientation shift (delta={shift:.3f}).",
                confidence=min(0.9, round(0.5 + shift, 3)),
                limitation_note="Head orientation shift does not establish agreement, disagreement, or emotion.",
                detector_source="mediapipe_face_mesh",
                separate_from_claim_reasoning=True,
            )
        )
    return events


def _call_vlm_endpoint(
    frames: list[tuple[float, bytes]],
    session_id: str,
    start_seconds: float,
    end_seconds: float,
    api_base: str,
    api_key: str,
    model: str,
) -> str:
    sys_prompt, usr_prompt = format_vision_event_prompt(session_id, start_seconds, end_seconds)
    content: list[dict[str, Any]] = [{"type": "text", "text": usr_prompt}]
    for _, jpg_bytes in frames:
        b64 = base64.b64encode(jpg_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
    }
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def detect_visual_events_for_window(
    video_path: str | Path,
    session_id: str,
    start_seconds: float,
    end_seconds: float,
    claim_id: Optional[str] = None,
    use_vlm: bool = False,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    vlm_model: Optional[str] = None,
) -> list[VisualEventRecord]:
    """Run audio-first candidate window sampling, MediaPipe head-turn check, and optional VLM."""
    frames = sample_window_frames(video_path, start_seconds, end_seconds)
    events = detect_head_turns_mediapipe(frames, session_id=session_id, claim_id=claim_id)

    if use_vlm and frames:
        resolved_base = api_base or os.getenv("LLM_API_BASE", "http://localhost:11434/v1")
        resolved_key = api_key or os.getenv("LLM_API_KEY", "not-needed-for-local")
        resolved_model = vlm_model or os.getenv("VLM_MODEL", "qwen2.5-vl:7b")

        raw = _call_vlm_endpoint(
            frames=frames,
            session_id=session_id,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            api_base=resolved_base,
            api_key=resolved_key,
            model=resolved_model,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned)
        for idx, ev in enumerate(parsed.get("events", []), start=1):
            events.append(
                VisualEventRecord(
                    event_id=f"{session_id}_VE_VLM_{int(start_seconds * 10)}_{idx}",
                    session_id=session_id,
                    claim_id=claim_id,
                    event_type=ev["event_type"],
                    start_seconds=float(ev["start_seconds"]),
                    end_seconds=float(ev["end_seconds"]),
                    description=str(ev["description"]),
                    confidence=float(ev["confidence"]),
                    limitation_note=str(
                        ev.get("limitation_note")
                        or "Observation requires human verification and does not indicate truthfulness."
                    ),
                    detector_source=resolved_model,
                    separate_from_claim_reasoning=True,
                )
            )
    return events
