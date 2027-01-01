import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { SessionItem } from "../types";

interface Props {
  onSelectSession: (sessionId: string) => void;
}

export function SessionsPage({ onSelectSession }: Props) {
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [sessionId, setSessionId] = useState("SESSION_01");
  const [sourceName, setSourceName] = useState("UK Parliament Live");
  const [sessionDate, setSessionDate] = useState("2025-02-10");
  const [mediaPath, setMediaPath] = useState("");
  const [transcriptPath, setTranscriptPath] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  const refresh = async () => {
    try {
      const list = await api.listSessions();
      setSessions(list);
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setStatusMsg("Creating session...");
    try {
      await api.createSession({
        session_id: sessionId,
        source_name: sourceName,
        session_date: sessionDate,
        media_path: mediaPath || undefined,
      });
      setStatusMsg(`Created ${sessionId}`);
      await refresh();
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  const runStage = async (id: string, stage: "transcribe" | "diarize" | "extract") => {
    setStatusMsg(`Running ${stage} for ${id}...`);
    try {
      if (stage === "transcribe") {
        await api.transcribeSession(id, transcriptPath || undefined);
      } else if (stage === "diarize") {
        await api.diarizeSession(id, {});
      } else {
        await api.extractClaims(id);
      }
      setStatusMsg(`Completed ${stage} for ${id}`);
      await refresh();
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  return (
    <div>
      <h2>Sessions &amp; Pipeline Ingestion</h2>
      <div className="card">
        <h3>Register Parliamentary Proceeding</h3>
        <form onSubmit={handleCreate} style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem" }}>
          <input className="input" value={sessionId} onChange={(e) => setSessionId(e.target.value)} placeholder="Session ID" required />
          <input className="input" value={sourceName} onChange={(e) => setSourceName(e.target.value)} placeholder="Source Name" required />
          <input className="input" value={sessionDate} onChange={(e) => setSessionDate(e.target.value)} placeholder="YYYY-MM-DD" required />
          <input className="input" style={{ minWidth: 240 }} value={mediaPath} onChange={(e) => setMediaPath(e.target.value)} placeholder="Optional Media Path (.mp4/.wav)" />
          <input className="input" style={{ minWidth: 240 }} value={transcriptPath} onChange={(e) => setTranscriptPath(e.target.value)} placeholder="Optional Aligned Transcript JSON" />
          <button className="btn" type="submit">Create Session</button>
        </form>
        {statusMsg && <p style={{ color: "#38bdf8", marginTop: "0.6rem" }}>{statusMsg}</p>}
      </div>

      <div className="card">
        <h3>Registered Sessions</h3>
        {sessions.length === 0 ? (
          <p>No sessions registered yet.</p>
        ) : (
          sessions.map((s) => (
            <div key={s.session_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "0.6rem 0", borderBottom: "1px solid #334155" }}>
              <div>
                <strong>{s.session_id}</strong> — {s.source_name} ({s.session_date}){" "}
                <span className="badge">{s.status}</span>
              </div>
              <div style={{ display: "flex", gap: "0.4rem" }}>
                <button className="btn secondary" onClick={() => runStage(s.session_id, "transcribe")}>Transcribe</button>
                <button className="btn secondary" onClick={() => runStage(s.session_id, "diarize")}>Diarize</button>
                <button className="btn secondary" onClick={() => runStage(s.session_id, "extract")}>Extract Claims</button>
                <button className="btn" onClick={() => onSelectSession(s.session_id)}>View Graph</button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
