"""Media ingestion, FFmpeg metadata inspection, 16kHz mono WAV extraction, and manifest generation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import ffmpeg
from pydantic import BaseModel, Field


class MediaMetadata(BaseModel):
    """Technical metadata extracted from a media file via FFmpeg probe."""

    duration_seconds: float = Field(..., ge=0.0)
    fps: Optional[float] = Field(default=None, ge=0.0)
    sample_rate: Optional[int] = Field(default=None, ge=1)
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None


class MediaManifest(BaseModel):
    """Reproducible manifest linking extracted audio, source media, and timestamp basis."""

    file_id: str
    session_id: str
    source_name: str
    session_date: str
    sha256: str
    duration_seconds: float = Field(..., ge=0.0)
    audio_path: str
    video_path: Optional[str] = None
    source_timestamp_basis: str
    media_offset_seconds: float = 0.0
    metadata: MediaMetadata


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a media file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_fps(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", 1)
        den = float(den_str)
        return round(float(num_str) / den, 4) if den != 0 else None
    return float(rate_str)


def probe_media(file_path: Path) -> MediaMetadata:
    """Inspect video and audio stream metadata using ffmpeg.probe."""
    probe_data = ffmpeg.probe(str(file_path))
    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or (video_stream or audio_stream or {}).get("duration") or 0.0)
    fps = _parse_fps(video_stream.get("r_frame_rate")) if video_stream else None
    video_codec = video_stream.get("codec_name") if video_stream else None

    raw_sr = audio_stream.get("sample_rate") if audio_stream else None
    sample_rate = int(raw_sr) if raw_sr is not None else None
    audio_codec = audio_stream.get("codec_name") if audio_stream else None

    return MediaMetadata(
        duration_seconds=duration,
        fps=fps,
        sample_rate=sample_rate,
        video_codec=video_codec,
        audio_codec=audio_codec,
    )


def extract_audio_16k_mono(input_path: Path, output_wav_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV audio from a video or audio file via FFmpeg."""
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    (
        ffmpeg.input(str(input_path))
        .output(str(output_wav_path), acodec="pcm_s16le", ac=1, ar=16000)
        .overwrite_output()
        .run(capture_stdout=True, capture_stderr=True)
    )
    return output_wav_path


def to_session_time(media_seconds: float, media_offset_seconds: float = 0.0) -> float:
    """Convert a media-relative timestamp into a session-relative timestamp."""
    return media_seconds + media_offset_seconds


def ingest_media(
    media_path: str | Path,
    session_id: str,
    source_name: str,
    session_date: str,
    media_offset_seconds: float = 0.0,
    manifests_dir: str | Path = "data/manifests",
    audio_output_dir: str | Path = "data/manifests/audio",
) -> MediaManifest:
    """Ingest a media file, extract 16kHz mono WAV, and write a reproducible JSON manifest."""
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {src}")

    metadata = probe_media(src)
    sha256 = compute_sha256(src)
    file_id = f"{session_id}_{sha256[:12]}"

    wav_path = Path(audio_output_dir) / f"{session_id}.wav"
    extract_audio_16k_mono(src, wav_path)

    has_video = metadata.video_codec is not None
    timestamp_basis = "session_relative" if media_offset_seconds != 0.0 else "media_relative"

    manifest = MediaManifest(
        file_id=file_id,
        session_id=session_id,
        source_name=source_name,
        session_date=session_date,
        sha256=sha256,
        duration_seconds=metadata.duration_seconds,
        audio_path=wav_path.as_posix(),
        video_path=src.as_posix() if has_video else None,
        source_timestamp_basis=timestamp_basis,
        media_offset_seconds=media_offset_seconds,
        metadata=metadata,
    )

    manifests_path = Path(manifests_dir)
    manifests_path.mkdir(parents=True, exist_ok=True)
    manifest_file = manifests_path / f"{session_id}_manifest.json"
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return manifest
