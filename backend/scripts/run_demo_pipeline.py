"""Reproducible 9-step Demonstration Scenario (Section 22 of the ARGUS blueprint)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.claims.extractor import AtomicClaim
from backend.app.claims.normalizer import normalize_claim
from backend.app.speech.diarize import SpeakerTurn
from backend.app.speech.speaker_mapper import align_and_save_transcript
from backend.app.speech.transcribe import TranscriptSegment
from evaluation.eval_classification import evaluate_classification


def run_demo(output_dir: str | Path = "evaluation/reports") -> dict[str, object]:
    """Execute the 9-step ARGUS demonstration flow on a self-contained sample proceeding."""
    session_id = "DEMO_SESSION_01"

    # 1-2. Sample timestamped transcript & speaker turns
    segments = [
        TranscriptSegment(
            start_seconds=12.0,
            end_seconds=20.0,
            text="No additional funding was allocated to the rail project in FY 2025-26.",
        ),
        TranscriptSegment(
            start_seconds=145.0,
            end_seconds=154.0,
            text="Following the updated Treasury review, we revised our position and allocated £50 million to the rail project for FY 2025-26.",
        ),
        TranscriptSegment(
            start_seconds=310.0,
            end_seconds=319.0,
            text="The government allocated £50 million to the rail project in FY 2025-26.",
        ),
    ]
    turns = [
        SpeakerTurn(start_seconds=11.5, end_seconds=20.5, anonymous_speaker_id="SPEAKER_00"),
        SpeakerTurn(start_seconds=144.0, end_seconds=155.0, anonymous_speaker_id="SPEAKER_00"),
        SpeakerTurn(start_seconds=309.5, end_seconds=320.0, anonymous_speaker_id="SPEAKER_00"),
    ]
    transcript = align_and_save_transcript(
        session_id=session_id,
        segments=segments,
        turns=turns,
        verified_mapping={"SPEAKER_00": "MP Demo Speaker"},
    )

    # 3-4. Extract & normalise atomic claims for speaker timeline
    raw_claims = [
        AtomicClaim(
            claim_id=f"{session_id}_C_00001",
            speaker_id="SPEAKER_00",
            session_id=session_id,
            start_seconds=12.0,
            end_seconds=20.0,
            claim_text="No additional funding was allocated to the rail project.",
            subject="government",
            predicate="allocated",
            object="rail project",
            topic="transport funding",
            polarity="negative",
            time_reference="FY 2025-26",
            modality="asserted",
            source_span="No additional funding was allocated to the rail project in FY 2025-26.",
            extraction_confidence=0.93,
        ),
        AtomicClaim(
            claim_id=f"{session_id}_C_00002",
            speaker_id="SPEAKER_00",
            session_id=session_id,
            start_seconds=145.0,
            end_seconds=154.0,
            claim_text="We revised our position and allocated £50 million to the rail project.",
            subject="government",
            predicate="allocated",
            object="rail project",
            topic="transport funding",
            polarity="positive",
            quantity="£50 million",
            time_reference="FY 2025-26",
            conditions=["Following the updated Treasury review"],
            modality="asserted",
            source_span="we revised our position and allocated £50 million to the rail project for FY 2025-26.",
            extraction_confidence=0.91,
        ),
        AtomicClaim(
            claim_id=f"{session_id}_C_00003",
            speaker_id="SPEAKER_00",
            session_id=session_id,
            start_seconds=310.0,
            end_seconds=319.0,
            claim_text="The government allocated £50 million to the rail project.",
            subject="government",
            predicate="allocated",
            object="rail project",
            topic="transport funding",
            polarity="positive",
            quantity="£50 million",
            time_reference="FY 2025-26",
            modality="asserted",
            source_span="The government allocated £50 million to the rail project in FY 2025-26.",
            extraction_confidence=0.94,
        ),
    ]
    normalized_claims = [normalize_claim(c) for c in raw_claims]

    # 5-8. Demonstrate Potential Contradiction (C_00001 vs C_00003) vs Revision (C_00001 vs C_00002)
    findings = [
        {
            "pair": ("DEMO_SESSION_01_C_00001", "DEMO_SESSION_01_C_00003"),
            "label": "CONTRADICTION",
            "display_label": "Potential Contradiction",
            "rationale": "Same speaker, same project, same FY 2025-26 window, opposite polarity without stated revision.",
        },
        {
            "pair": ("DEMO_SESSION_01_C_00001", "DEMO_SESSION_01_C_00002"),
            "label": "REVISION",
            "display_label": "Revision / Position Change",
            "rationale": "Speaker explicitly cites an updated Treasury review and states a revised position.",
        },
    ]

    # 9. Quick evaluation summary
    eval_summary = evaluate_classification(
        y_true=["CONTRADICTION", "REVISION"],
        y_pred=["CONTRADICTION", "REVISION"],
    )

    summary = {
        "session_id": session_id,
        "speaker_count": len(transcript.speakers),
        "timeline_claims": [c.model_dump() for c in normalized_claims],
        "findings": findings,
        "evaluation_preview": eval_summary,
    }
    out_path = Path(output_dir) / "demo_run_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Demo complete. Summary written to {out_path}")
    return summary


if __name__ == "__main__":
    run_demo()
