export interface SessionItem {
  session_id: string;
  source_name: string;
  session_date: string;
  status: string;
  manifest_path: string;
  transcript_path: string;
}

export interface ClaimItem {
  claim_id: string;
  session_id: string;
  speaker_id: string;
  speaker_name?: string | null;
  identity_status: "verified" | "unknown" | "ambiguous";
  identity_confidence: number;
  topic: string;
  claim_text: string;
  source_span: string;
  start_seconds: number;
  end_seconds: number;
  modality: string;
  time_reference?: string | null;
}

export interface FindingSummary {
  finding_id: string;
  claim_a_id: string;
  claim_b_id: string;
  relation_label: string;
  display_label: string;
  confidence: number;
  reviewer_status: string;
}

export interface EvidenceClip {
  claim_id: string;
  session_id: string;
  clip_path: string;
  media_type: "video" | "audio";
  source_start_seconds: number;
  source_end_seconds: number;
  clip_start_seconds: number;
  clip_end_seconds: number;
  source_span: string;
  source_timestamp_basis: string;
}

export interface VisualObservation {
  event_id: string;
  event_type: string;
  start_seconds: number;
  end_seconds: number;
  description: string;
  confidence: number;
  limitation_note: string;
}

export interface FindingEvidence {
  finding_id: string;
  relation_label: string;
  display_label: string;
  rationale: string;
  temporal_and_scope_check: string;
  confidence: number;
  nli_scores: {
    label: string;
    entailment: number;
    contradiction: number;
    neutral: number;
  };
  assumptions: string[];
  model_version: string;
  prompt_version: string;
  reviewer_status: string;
  claim_a: ClaimItem;
  claim_b: ClaimItem;
  clips: { clip_a: EvidenceClip; clip_b: EvidenceClip } | null;
  visual_observations: VisualObservation[];
  visual_disclaimer: string;
}

export interface GraphResponse {
  session_id: string;
  nodes: Array<{ id: string; type: string; label: string; start_seconds?: number }>;
  edges: Array<{
    source: string;
    target: string;
    type: string;
    finding_id?: string;
    reviewer_status?: string;
    confidence?: number;
  }>;
}

export interface EvaluationExperimentMetrics {
  total_examples: number;
  accuracy: number;
  macro_f1: number;
  false_positive_contradictions_on_compatible?: number;
  false_positive_pair_ids?: Array<string | number>;
}

export interface EvaluationReport {
  source: string;
  benchmark_size: number;
  experiments: Record<string, EvaluationExperimentMetrics>;
}
