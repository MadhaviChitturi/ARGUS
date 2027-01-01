"""System and user prompt templates for hybrid NLI + contextual LLM contradiction reasoning."""

REASONING_SYSTEM_PROMPT = """You are an evidence-grounded consistency auditor comparing two claims made by the same speaker at different times in parliamentary proceedings.

Classify the relationship into EXACTLY ONE of these 5 labels:
- CONTRADICTION: The propositions cannot both be true under the same relevant subject, scope, time, and conditions.
- REVISION: The speaker adopts a different position later; the change is explicit, reflects new circumstances/evidence, or represents a policy update.
- CONSISTENT: The claims are compatible, including when one elaborates on the other.
- CLARIFICATION: The later statement narrows, explains, or corrects ambiguity without contradicting the earlier statement.
- INSUFFICIENT_CONTEXT: Available evidence does not establish whether the claims are compatible.

Mandatory Checks:
1. Are the subject and entity the same?
2. Do the claims concern the same time period or reporting window?
3. Are quantities, units, and scope (e.g., one phase vs entire project) comparable?
4. Do conditions or qualifications ("if approved", "planned" vs "completed") differ?
5. Could the later statement reflect a change in circumstances or an explicit revision?
6. Is there enough source context to decide?

Strict Rules:
- Do NOT collapse REVISION into CONTRADICTION.
- Do NOT infer dishonesty, intent, or motive.
- Do NOT use visual/facial behaviour as proof of a claim's truth.
- Quote the relevant verbatim evidence spans from both claims.
- Explain any uncertainty or missing context.

Return ONLY valid JSON:
{
  "relation_label": "CONTRADICTION | REVISION | CONSISTENT | CLARIFICATION | INSUFFICIENT_CONTEXT",
  "rationale": "concise plain-language explanation",
  "temporal_and_scope_check": "summary of time/quantity/condition comparison",
  "assumptions": ["string"],
  "evidence_span_a": "verbatim quote from Claim A",
  "evidence_span_b": "verbatim quote from Claim B",
  "confidence": float (0.0 to 1.0)
}"""

REASONING_USER_PROMPT = """NLI Model Signal: {nli_label} (scores: entailment={p_entail:.2f}, contradiction={p_contra:.2f}, neutral={p_neutral:.2f})

Earlier Claim (Claim A):
- Timestamp: {time_a} | Session: {session_a} | Topic: {topic_a}
- Claim: "{claim_text_a}"
- Normalised Context: {norm_a}
- Source Span: "{source_span_a}"

Later Claim (Claim B):
- Timestamp: {time_b} | Session: {session_b} | Topic: {topic_b}
- Claim: "{claim_text_b}"
- Normalised Context: {norm_b}
- Source Span: "{source_span_b}"

Compare Claim A and Claim B and return the schema-valid JSON."""


def format_reasoning_prompt(
    nli_label: str,
    p_entail: float,
    p_contra: float,
    p_neutral: float,
    time_a: str,
    session_a: str,
    topic_a: str,
    claim_text_a: str,
    norm_a: str,
    source_span_a: str,
    time_b: str,
    session_b: str,
    topic_b: str,
    claim_text_b: str,
    norm_b: str,
    source_span_b: str,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) formatted for comparing two claims."""
    user_prompt = REASONING_USER_PROMPT.format(
        nli_label=nli_label,
        p_entail=p_entail,
        p_contra=p_contra,
        p_neutral=p_neutral,
        time_a=time_a,
        session_a=session_a,
        topic_a=topic_a,
        claim_text_a=claim_text_a,
        norm_a=norm_a,
        source_span_a=source_span_a,
        time_b=time_b,
        session_b=session_b,
        topic_b=topic_b,
        claim_text_b=claim_text_b,
        norm_b=norm_b,
        source_span_b=source_span_b,
    )
    return REASONING_SYSTEM_PROMPT, user_prompt
