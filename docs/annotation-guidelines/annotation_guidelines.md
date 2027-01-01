# ARGUS Claim-Pair Annotation Guidelines

## 1. Purpose
Annotators label pairs of claims `(claim_a, claim_b)` made by the same speaker across a session or across multiple sessions. These annotations form the held-out benchmark (`evaluation/benchmarks/`).

## 2. Relation Labels (5-Class Taxonomy)

| Label | Operational Definition |
| :--- | :--- |
| `CONTRADICTION` | The propositions cannot both be true under the **same** relevant subject, scope, time period, and conditions. |
| `REVISION` | The speaker adopts a different position later; the change is explicit, reflects new circumstances/evidence, or represents a policy update. |
| `CONSISTENT` | The claims are compatible, including when one elaborates on or supports the other. |
| `CLARIFICATION` | The later statement narrows, explains, or corrects ambiguity without contradicting the earlier statement. |
| `INSUFFICIENT_CONTEXT` | Available transcript/evidence does not establish whether the claims are compatible. |

## 3. Key Decision Rules (Preventing False Contradictions)
1. **Do NOT collapse `REVISION` into `CONTRADICTION`.** If time passed, circumstances changed, or the speaker explicitly updated their stance, label `REVISION`.
2. **Check Scope & Quantities:** "₹100 crore for Phase 1" vs "₹150 crore for the entire project" is `CONSISTENT` or `CLARIFICATION`, not `CONTRADICTION`.
3. **Check Conditions & Modality:** "We will allocate if approved" vs "No funds were allocated yet" may be `CONSISTENT` or `INSUFFICIENT_CONTEXT`.
4. **Check Time Reference:** Claims about different financial years or reporting periods are not contradictory unless they refer to the same event.
5. **No Motive / Deception Inference:** Never label based on perceived tone, facial expression, or assumed intent.

## 4. Annotation Schema (10 Fields)
Each annotated pair in `evaluation/benchmarks/` must include:
- `pair_id`: Unique ID (e.g., `PAIR_0001`)
- `speaker_match`: `same_speaker` | `different_speaker` | `uncertain`
- `claim_a`: Verbatim or source-grounded earlier atomic claim
- `claim_b`: Verbatim or source-grounded later atomic claim
- `topic_and_entity`: Shared topic and key entities
- `time_a`: Source timestamp and date for `claim_a`
- `time_b`: Source timestamp and date for `claim_b`
- `relation_label`: One of the 5 labels above
- `annotator_rationale`: Short explanation citing time, scope, and conditions
- `evidence_refs`: Transcript spans and media timestamps for both claims
- `adjudication`: Final resolved label after two-annotator review (if disagreed)
