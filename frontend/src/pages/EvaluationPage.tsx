import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api/client";

interface ChartRow {
  experiment: string;
  MacroF1: number;
  Accuracy: number;
}

export function EvaluationPage() {
  const [rows, setRows] = useState<ChartRow[]>([]);
  const [source, setSource] = useState("loading");
  const [benchmarkSize, setBenchmarkSize] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getEvaluationReport()
      .then((res) => {
        setSource(res.source);
        setBenchmarkSize(res.benchmark_size);
        const mapped = Object.entries(res.experiments).map(([name, m]) => ({
          experiment: name,
          MacroF1: m.macro_f1,
          Accuracy: m.accuracy,
        }));
        setRows(mapped);
        setError(null);
      })
      .catch((err: unknown) => {
        setSource("error");
        setError(err instanceof Error ? err.message : "Failed to load evaluation report.");
      });
  }, []);

  return (
    <div>
      <h2>Evaluation &amp; Ablation Overview</h2>
      <div className="card">
        <div style={{ display: "flex", gap: "0.6rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <span className="badge">Source: {source}</span>
          <span className="badge">Benchmark Pairs: {benchmarkSize}</span>
        </div>
        {error && (
          <p style={{ color: "#f87171", marginTop: 0 }}>
            Could not load evaluation metrics: {error}
          </p>
        )}
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="experiment" stroke="#cbd5e1" />
              <YAxis domain={[0, 1]} stroke="#cbd5e1" />
              <Tooltip />
              <Legend />
              <Bar dataKey="MacroF1" fill="#38bdf8" />
              <Bar dataKey="Accuracy" fill="#22c55e" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
