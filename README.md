# ARGUS — Temporal Multimodal Argument Consistency and Evidence Auditing System

> **Positioning:** ARGUS is an **evidence-grounded consistency analysis and human-in-the-loop auditing system** for long-form English parliamentary proceedings — **not** an automated lie detector.

---

## Architecture Overview

1. **Media Ingestion (`backend/app/ingestion/`)**: FFmpeg metadata probing, 16 kHz mono WAV extraction, dual timestamp tracking (`media_relative` / `session_relative`), and SHA-256 manifests.
2. **Speech & Diarization (`backend/app/speech/`)**: `faster-whisper` ASR + `pyannote.audio` diarization + metadata-verified speaker mapping (explicitly tracking `unknown` / `ambiguous` speaker identity).
3. **Claim Extraction & Normalisation (`backend/app/claims/`)**: Instruction-tuned LLM structured extraction with verbatim `source_span` verification, retry-on-validation-error, and conservative temporal/quantity/entity normalisation.
4. **Semantic Retrieval & Temporal Graph (`backend/app/retrieval/`, `backend/app/graph/`)**: `Sentence Transformers` + `FAISS` candidate retrieval paired with `Neo4j Community Edition` provenance-tracked claim graphs.
5. **Hybrid Reasoning (`backend/app/reasoning/`)**: `DeBERTa` NLI + contextual LLM reasoning across 5 labels: `CONTRADICTION` (shown as *Potential Contradiction* until human-confirmed), `REVISION`, `CONSISTENT`, `CLARIFICATION`, and `INSUFFICIENT_CONTEXT`.
6. **Evidence Clips & Optional Visual Events (`backend/app/evidence/`, `backend/app/vision/`)**: FFmpeg clip slicing preserving source timestamps, plus an optional narrow `MediaPipe` / `Qwen2.5-VL` observable-event detector kept strictly separate from claim reasoning.
7. **API & Human Review Dashboard (`backend/app/api/`, `frontend/`)**: `FastAPI` + `SQLite` metadata DB + `React + Vite` UI (`React Flow` graph, `Recharts` metrics, paired clip player, and reviewer controls).

---

## Setup Instructions (Windows)

### 1. Prerequisites
- **Python 3.11–3.14** (note: `faiss-cpu` on Windows may require the Microsoft Visual C++ Redistributable or Python 3.11/3.12)
- **Node.js 18+** & `npm`
- **FFmpeg** on `PATH`
- **Neo4j Community Edition** (Neo4j Desktop or Docker `neo4j:5-community`)

### 2. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` with your `NEO4J_PASSWORD`, `HF_TOKEN`, and `LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL`.

Start the FastAPI server:
```powershell
uvicorn backend.main:app --reload --port 8000
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 in your browser.

---

## Running Tests & Evaluations

### Unit & Integration Tests
```powershell
python -m pytest backend/tests -v
```

### Modular Evaluation & Ablations
```powershell
python -m evaluation.eval_asr_diarization <eval_input.json>
python -m evaluation.eval_retrieval <retrieval_eval.json>
python -m evaluation.eval_classification <predictions.json>
python -m evaluation.run_ablations data/annotations/benchmark_template.json
```

### End-to-End Demo Script
```powershell
python -m backend.scripts.run_demo_pipeline
```

---

## Ethical & Responsible-Use Statement
- ARGUS is an analytical aid for human reviewers, **not** a lie detector, legal decision-maker, or automated fact-checking authority.
- Facial expressions, head turns, pauses, or note exchanges are **never** used to infer deception, intent, guilt, or psychological state.
- Unconfirmed contradictions are labelled **Potential Contradiction**, and `REVISION` / `CLARIFICATION` / `INSUFFICIENT_CONTEXT` are preserved as distinct outcomes.
- Every displayed claim traces to a verbatim `source_span` and original media timestamp, and speaker identity uncertainty is surfaced explicitly.
