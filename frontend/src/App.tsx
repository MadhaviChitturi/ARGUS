import { useState } from "react";
import { ArgumentGraph } from "./graph/ArgumentGraph";
import { EvidencePanel } from "./evidence-player/EvidencePanel";
import { EvaluationPage } from "./pages/EvaluationPage";
import { SessionsPage } from "./pages/SessionsPage";
import { SpeakerTimeline } from "./timeline/SpeakerTimeline";

type Tab = "sessions" | "timeline" | "evidence" | "graph" | "evaluation";

export function App() {
  const [tab, setTab] = useState<Tab>("sessions");
  const [activeSessionId, setActiveSessionId] = useState("SESSION_01");
  const [activeFindingId, setActiveFindingId] = useState("");

  return (
    <div className="app-shell">
      <header className="top-nav">
        <div className="brand">ARGUS — Evidence-Grounded Consistency Audit</div>
        <nav className="nav-tabs">
          {(
            [
              ["sessions", "Sessions"],
              ["timeline", "Speaker Timeline"],
              ["evidence", "Evidence Audit"],
              ["graph", "Argument Graph"],
              ["evaluation", "Evaluation"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              className={`nav-btn ${tab === key ? "active" : ""}`}
              onClick={() => setTab(key)}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="main-content">
        {tab === "sessions" && (
          <SessionsPage
            onSelectSession={(id) => {
              setActiveSessionId(id);
              setTab("graph");
            }}
          />
        )}
        {tab === "timeline" && (
          <SpeakerTimeline
            onSelectFinding={(fid) => {
              setActiveFindingId(fid);
              setTab("evidence");
            }}
          />
        )}
        {tab === "evidence" && <EvidencePanel findingId={activeFindingId} />}
        {tab === "graph" && <ArgumentGraph sessionId={activeSessionId} />}
        {tab === "evaluation" && <EvaluationPage />}
      </main>
    </div>
  );
}

export default App;
