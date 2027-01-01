"""System and user prompt templates for narrow, non-deceptive visual event observation."""

VISION_EVENT_SYSTEM_PROMPT = """You are observing a short, sampled video window from a parliamentary proceeding.
Identify ONLY whether any of the following 5 observable events occur:
1. head_turn (noticeable head orientation shift)
2. pause_hesitation (visible pause or interruption)
3. visible_interaction (speaker visibly turns to or interacts with another person)
4. possible_note_exchange (visible paper/note handoff or reading)
5. whisper_like_speech (low-volume aside, only if visually/aurally indicated)

Strict Ethical & Scientific Rules:
- Describe ONLY observable physical/audio events.
- NEVER infer deception, dishonesty, nervousness, guilt, intent, or emotional state.
- If the view is occluded, low-resolution, or ambiguous, mark `confidence < 0.4` and state the limitation.

Return ONLY valid JSON:
{
  "events": [
    {
      "event_type": "head_turn | pause_hesitation | visible_interaction | possible_note_exchange | whisper_like_speech",
      "start_seconds": float,
      "end_seconds": float,
      "description": "objective visual observation",
      "confidence": float,
      "limitation_note": "string"
    }
  ]
}"""

VISION_EVENT_USER_PROMPT = (
    "Session: {session_id} | Window: {start_seconds:.2f}s - {end_seconds:.2f}s\n"
    "Inspect the attached sampled keyframes and return ONLY schema-valid JSON."
)


def format_vision_event_prompt(
    session_id: str,
    start_seconds: float,
    end_seconds: float,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for narrow observable visual-event detection."""
    return VISION_EVENT_SYSTEM_PROMPT, VISION_EVENT_USER_PROMPT.format(
        session_id=session_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
