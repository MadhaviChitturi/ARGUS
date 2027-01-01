import { useState } from "react";
import { api } from "../api/client";
import type { ClaimItem, FindingSummary } from "../types";

interface Props {
  onSelectFinding: (findingId: string) => void;
}

export function SpeakerTimeline({ onSelectFinding }: Props) {
  const [speakerId, setSpeakerId] = useState("SPEAKER_00");
  const [topic, setTopic] = useState("");
  const [claims, setClaims] = useState<ClaimItem[]>([]);
  const [findings, setFindings] = useState<FindingSummary[]>([]);
  const [selectedA, setSelectedA] = useState("");
  const [selectedB, setSelectedB] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const loadTimeline = async () => {
    setStatusMsg("Loading timeline...");
    try {
      const res = await api.getSpeakerTimeline(speakerId, topic || undefined);
      setClaims(res.claims);
      setFindings(res.findings);
      setStatusMsg(`Loaded ${res.claims.length} claims and ${res.findings.length} findings.`);
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  const handleCompare = async () => {
    if (!selectedA || !selectedB || selectedA === selectedB) return;
    setStatusMsg("Running hybrid NLI + LLM comparison...");
    try {
      const res = await api.compareClaims(selectedA, selectedB);
      setStatusMsg(`Created finding ${res.finding_id}`);
      await loadTimeline();
      onSelectFinding(res.finding_id);
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  return (
    <div>
      <h2>Speaker Claim Timeline</h2>
      <div className="card" style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
        <input className="input" value={speakerId} onChange={(e) => setSpeakerId(e.target.value)} placeholder="Speaker ID (e.g. SPEAKER_00)" />
        <input className="input" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="Filter by Topic (optional)" />
        <button className="btn" onClick={loadTimeline}>Load Timeline</button>
        {selectedA && selectedB && (
          <button className="btn warn" onClick={handleCompare}>
            Compare {selectedA} vs {selectedB}
          </button>
        )}
        {statusMsg && <span style={{ color: "#38bdf8" }}>{statusMsg}</span>}
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Chronological Claims</h3>
          {claims.map((c) => (
            <div key={c.claim_id} style={{ padding: "0.7rem 0", borderBottom: "1px solid #334155" }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem", color: "#94a3b8" }}>
                <span>
                  <strong>{c.claim_id}</strong> | {c.session_id} @ {c.start_seconds}s–{c.end_seconds}s
                </span>
                <span className="badge">
                  {c.speaker_name || c.speaker_id} ({c.identity_status}, {(c.identity_confidence * 100).toFixed(0)}%)
                </span>
              </div>
              <p style={{ margin: "0.4rem 0" }}>{c.claim_text}</p>
              <div className="quote-box">“{c.source_span}”</div>
              <div style={{ display: "flex", gap: "0.4rem", marginTop: "0.4rem" }}>
                <span className="badge">{c.topic}</span>
                <span className="badge">{c.modality}</span>
                <button className="btn secondary" onClick={() => setSelectedA(c.claim_id)}>Set Claim A</button>
                <button className="btn secondary" onClick={() => setSelectedB(c.claim_id)}>Set Claim B</button>
              </div>
            </div>
          ))}
        </div>

        <div className="card">
          <h3>Detected Findings</h3>
          {findings.map((f) => {
            const label =
              f.relation_label === "CONTRADICTION" && f.reviewer_status !== "confirm"
                ? "Potential Contradiction"
                : f.display_label;
            const badgeClass =
              f.relation_label === "CONTRADICTION"
                ? "potential-contradiction"
                : f.relation_label === "REVISION"
                ? "revision"
                : "consistent";

            return (
              <div key={f.finding_id} style={{ padding: "0.7rem 0", borderBottom: "1px solid #334155" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className={`badge ${badgeClass}`}>{label}</span>
                  <span className="badge">Review: {f.reviewer_status}</span>
                </div>
                <p style={{ fontSize: "0.85rem", margin: "0.4rem 0" }}>
                  {f.claim_a_id} → {f.claim_b_id} (confidence: {(f.confidence * 100).toFixed(0)}%)
                </p>
                <button className="btn" onClick={() => onSelectFinding(f.finding_id)}>
                  Inspect Evidence
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
