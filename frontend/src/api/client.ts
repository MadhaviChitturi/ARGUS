import type { EvaluationReport, FindingEvidence, GraphResponse, SessionItem } from "../types";

const API_BASE = "/api";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API ${res.status}: ${errText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listSessions: () => request<SessionItem[]>("/sessions"),
  createSession: (body: {
    session_id: string;
    source_name: string;
    session_date: string;
    media_path?: string;
    media_offset_seconds?: number;
  }) => request<{ session_id: string; status: string }>("/sessions", { method: "POST", body: JSON.stringify(body) }),
  transcribeSession: (sessionId: string, existingTranscriptPath?: string) =>
    request(`/sessions/${sessionId}/transcribe`, {
      method: "POST",
      body: JSON.stringify({ existing_transcript_path: existingTranscriptPath || null }),
    }),
  diarizeSession: (sessionId: string, verifiedMapping: Record<string, string>) =>
    request(`/sessions/${sessionId}/diarize`, {
      method: "POST",
      body: JSON.stringify({ verified_mapping: verifiedMapping }),
    }),
  extractClaims: (sessionId: string) =>
    request(`/sessions/${sessionId}/extract-claims`, { method: "POST" }),
  getSpeakerTimeline: (speakerId: string, topic?: string) => {
    const q = topic ? `?topic=${encodeURIComponent(topic)}` : "";
    return request<{ speaker_id: string; claims: any[]; findings: any[] }>(
      `/speakers/${encodeURIComponent(speakerId)}/timeline${q}`
    );
  },
  compareClaims: (claimAId: string, claimBId: string) =>
    request<{ finding_id: string }>("/claims/compare", {
      method: "POST",
      body: JSON.stringify({ claim_a_id: claimAId, claim_b_id: claimBId }),
    }),
  getFindingEvidence: (findingId: string) =>
    request<FindingEvidence>(`/findings/${encodeURIComponent(findingId)}/evidence`),
  getSessionGraph: (sessionId: string) =>
    request<GraphResponse>(`/graph/${encodeURIComponent(sessionId)}`),
  submitReview: (
    findingId: string,
    decision: "confirm" | "reject" | "mark_as_revision" | "flag_insufficient_evidence",
    reviewerNotes?: string
  ) =>
    request(`/reviews/${encodeURIComponent(findingId)}`, {
      method: "POST",
      body: JSON.stringify({ decision, reviewer_notes: reviewerNotes || null }),
    }),
  getEvaluationReport: () => request<EvaluationReport>("/evaluation/report"),
};
