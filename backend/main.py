"""ARGUS FastAPI application entry point (Phase 1 placeholder)."""

from fastapi import FastAPI

app = FastAPI(
    title="ARGUS",
    description="Temporal Multimodal Argument Consistency and Evidence Auditing System",
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok", "phase": "1"}
