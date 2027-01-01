"""SQLAlchemy metadata database models and session management for ARGUS."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import DateTime, Float, ForeignKey, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class SessionRecord(Base):
    """Registered parliamentary session and its media/transcript paths."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_name: Mapped[str] = mapped_column(String(255))
    session_date: Mapped[str] = mapped_column(String(32))
    media_path: Mapped[str] = mapped_column(Text, default="")
    manifest_path: Mapped[str] = mapped_column(Text, default="")
    transcript_path: Mapped[str] = mapped_column(Text, default="")
    media_offset_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(64), default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ClaimRecord(Base):
    """Stored atomic claim linked to a session and speaker."""

    __tablename__ = "claims"

    claim_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"), index=True)
    speaker_id: Mapped[str] = mapped_column(String(128), index=True)
    speaker_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    identity_status: Mapped[str] = mapped_column(String(32), default="unknown")
    identity_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    start_seconds: Mapped[float] = mapped_column(Float)
    end_seconds: Mapped[float] = mapped_column(Float)
    topic: Mapped[str] = mapped_column(String(255), index=True)
    claim_text: Mapped[str] = mapped_column(Text)
    source_span: Mapped[str] = mapped_column(Text)
    modality: Mapped[str] = mapped_column(String(32))
    polarity: Mapped[str] = mapped_column(String(32))
    time_reference: Mapped[str | None] = mapped_column(String(128), nullable=True)
    extraction_confidence: Mapped[float] = mapped_column(Float)
    payload_json: Mapped[str] = mapped_column(Text)


class FindingRecord(Base):
    """Claim-pair comparison finding produced by HybridReasoner."""

    __tablename__ = "findings"

    finding_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    claim_a_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), index=True)
    claim_b_id: Mapped[str] = mapped_column(ForeignKey("claims.claim_id"), index=True)
    relation_label: Mapped[str] = mapped_column(String(64))
    display_label: Mapped[str] = mapped_column(String(64))
    rationale: Mapped[str] = mapped_column(Text)
    temporal_and_scope_check: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    nli_scores_json: Mapped[str] = mapped_column(Text)
    assumptions_json: Mapped[str] = mapped_column(Text, default="[]")
    model_version: Mapped[str] = mapped_column(String(255))
    prompt_version: Mapped[str] = mapped_column(String(64))
    reviewer_status: Mapped[str] = mapped_column(String(64), default="pending_review")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ReviewRecord(Base):
    """Human reviewer audit trail for a finding."""

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    finding_id: Mapped[str] = mapped_column(ForeignKey("findings.finding_id"), index=True)
    decision: Mapped[str] = mapped_column(String(64))
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "sqlite:///./data/argus.db")
    if url.startswith("sqlite:///"):
        db_file = Path(url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)
    return url


def create_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


_SessionFactory: sessionmaker[Session] | None = None


def get_db() -> Generator[Session, None, None]:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = create_session_factory()
    db = _SessionFactory()
    try:
        yield db
    finally:
        db.close()
