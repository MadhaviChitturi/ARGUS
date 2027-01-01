import { useEffect, useState } from "react";
import ReactFlow, { Background, Controls, type Edge, type Node } from "reactflow";
import "reactflow/dist/style.css";
import { api } from "../api/client";

interface Props {
  sessionId: string;
}

export function ArgumentGraph({ sessionId }: Props) {
  const [inputSession, setInputSession] = useState(sessionId || "SESSION_01");
  const [nodes, setNodes] = useState<Node[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [errorMsg, setErrorMsg] = useState("");

  const loadGraph = async (id: string) => {
    setErrorMsg("");
    try {
      const data = await api.getSessionGraph(id);
      const rfNodes: Node[] = data.nodes.map((n, idx) => ({
        id: n.id,
        position: { x: (idx % 4) * 260, y: Math.floor(idx / 4) * 140 },
        data: { label: `[${n.type.toUpperCase()}] ${n.label.slice(0, 70)}` },
        style: {
          background: n.type === "speaker" ? "#0369a1" : n.type === "topic" ? "#4338ca" : "#1e293b",
          color: "#f8fafc",
          border: "1px solid #475569",
          borderRadius: 8,
          padding: 8,
          width: 220,
          fontSize: 12,
        },
      }));
      const rfEdges: Edge[] = data.edges.map((e, idx) => ({
        id: `e_${idx}`,
        source: e.source,
        target: e.target,
        label: e.type,
        animated: e.type === "CONTRADICTS" || e.type === "CONTRADICTION",
        style: {
          stroke:
            e.type === "CONTRADICTS" || e.type === "CONTRADICTION"
              ? "#ef4444"
              : e.type === "REVISED_BY" || e.type === "REVISION"
              ? "#f59e0b"
              : "#64748b",
        },
      }));
      setNodes(rfNodes);
      setEdges(rfEdges);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  useEffect(() => {
    if (sessionId) {
      setInputSession(sessionId);
      loadGraph(sessionId);
    }
  }, [sessionId]);

  return (
    <div>
      <h2>Temporal Argument Graph</h2>
      <div className="card" style={{ display: "flex", gap: "0.6rem", alignItems: "center" }}>
        <input className="input" value={inputSession} onChange={(e) => setInputSession(e.target.value)} placeholder="Session ID" />
        <button className="btn" onClick={() => loadGraph(inputSession)}>Load Graph</button>
        {errorMsg && <span style={{ color: "#f87171" }}>{errorMsg}</span>}
      </div>
      <div className="card" style={{ height: 520, padding: 0, overflow: "hidden" }}>
        <ReactFlow nodes={nodes} edges={edges} fitView>
          <Background />
          <Controls />
        </ReactFlow>
      </div>
    </div>
  );
}
