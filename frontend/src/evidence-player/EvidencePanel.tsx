import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { FindingEvidence } from "../types";

interface Props {
  findingId: string;
}

export function EvidencePanel({ findingId }: Props) {
  const [data, setData] = useState<FindingEvidence | null>(null);
  const [notes, setNotes] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const load = async () => {
    if (!findingId) return;
    try {
      const res = await api.getFindingEvidence(findingId);
      setData(res);
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  useEffect(() => {
    load();
  }, [findingId]);

  const handleReview = async (
    decision: "confirm" | "reject" | "mark_as_revision" | "flag_insufficient_evidence"
  ) => {
    if (!data) return;
    try {
      await api.submitReview(data.finding_id, decision, notes);
      setStatusMsg(`Saved reviewer decision: ${decision}`);
      await load();
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  if (!findingId) {
    return (
      <div className="card">
        <h2>Evidence &amp; Audit Panel</h2>
        <p>Select a finding from the Speaker Timeline to inspect paired clips and transcript spans.</p>
      </div>
    );
  }

  if (!data) return <div className="card">Loading evidence... {statusMsg}</div>;

  const displayLabel =
    data.relation_label === "CONTRADICTION" && data.reviewer_status !== "confirm"
      ? "Potential Contradiction"
      : data.display_label;

  return (
    <div>
      <h2>Evidence &amp; Audit Panel — {data.finding_id}</h2>
      <div className="card">
        <div style={{ display: "flex", gap: "0.6rem", alignItems: "center", flexWrap: "wrap" }}>
          <span className="badge potential-contradiction">{displayLabel}</span>
          <span className="badge">Confidence: {(data.confidence * 100).toFixed(0)}%</span>
          <span className="badge">Reviewer: {data.reviewer_status}</span>
          <span className="badge">
            NLI (C={data.nli_scores.contradiction.toFixed(2)}, E={data.nli_scores.entailment.toFixed(2)}, N={data.nli_scores.neutral.toFixed(2)})
          </span>
        </div>
        <p style={{ marginTop: "0.75rem" }}><strong>Rationale:</strong> {data.rationale}</p>
        <p><strong>Temporal &amp; Scope Check:</strong> {data.temporal_and_scope_check}</p>
        <p style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
          Model: {data.model_version} | Prompt: {data.prompt_version}
        </p>
      </div>

      <div className="grid-2">
        {[
          { title: "Earlier Statement (Claim A)", claim: data.claim_a, clip: data.clips?.clip_a },
          { title: "Later Statement (Claim B)", claim: data.claim_b, clip: data.clips?.clip_b },
        ].map(({ title, claim, clip }) => (
          <div className="card" key={claim.claim_id}>
            <h3>{title}</h3>
            <p style={{ fontSize: "0.85rem", color: "#94a3b8" }}>
              {claim.speaker_name || claim.speaker_id} ({claim.identity_status}) | {claim.session_id} @ {claim.start_seconds}s–{claim.end_seconds}s
            </p>
            <p>{claim.claim_text}</p>
            <div className="quote-box">“{claim.source_span}”</div>
            {clip && (
              <div style={{ marginTop: "0.6rem" }}>
                {clip.media_type === "video" ? (
                  <video controls width="100%" src={`/${clip.clip_path.replace(/^data\/manifests\//, "")}`} />
                ) : (
                  <audio controls style={{ width: "100%" }} src={`/${clip.clip_path.replace(/^data\/manifests\//, "")}`} />
                )}
                <p style={{ fontSize: "0.75rem", color: "#94a3b8" }}>
                  Source timestamps: {clip.source_start_seconds}s–{clip.source_end_seconds}s ({clip.source_timestamp_basis})
                </p>
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="card">
        <h3>Human Reviewer Controls</h3>
        <input
          className="input"
          style={{ width: "100%", marginBottom: "0.6rem" }}
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Optional reviewer notes..."
        />
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button className="btn success" onClick={() => handleReview("confirm")}>Confirm</button>
          <button className="btn danger" onClick={() => handleReview("reject")}>Reject</button>
          <button className="btn warn" onClick={() => handleReview("mark_as_revision")}>Mark as Revision</button>
          <button className="btn secondary" onClick={() => handleReview("flag_insufficient_evidence")}>Flag Insufficient Evidence</button>
        </div>
        {statusMsg && <p style={{ color: "#38bdf8", marginTop: "0.5rem" }}>{statusMsg}</p>}
        <p className="disclaimer">{data.visual_disclaimer}</p>
      </div>
    </div>
  );
}
