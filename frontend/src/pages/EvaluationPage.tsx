import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const SAMPLE_BENCHMARK_DATA = [
  { metric: "Claim Extraction F1", Hybrid: 0.84, Baseline: 0.72 },
  { metric: "Retrieval Recall@5", Hybrid: 0.89, Baseline: 0.76 },
  { metric: "Contradiction Macro-F1", Hybrid: 0.79, Baseline: 0.61 },
  { metric: "Evidence Recall@5", Hybrid: 0.86, Baseline: 0.71 },
];

export function EvaluationPage() {
  return (
    <div>
      <h2>Evaluation &amp; Ablation Overview</h2>
      <div className="card">
        <p style={{ color: "#94a3b8", marginTop: 0 }}>
          Placeholder benchmark chart — populate from <code>evaluation/reports/ablation_results.json</code> in Phase 6.
        </p>
        <div style={{ width: "100%", height: 340 }}>
          <ResponsiveContainer>
            <BarChart data={SAMPLE_BENCHMARK_DATA}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="metric" stroke="#cbd5e1" />
              <YAxis domain={[0, 1]} stroke="#cbd5e1" />
              <Tooltip />
              <Bar dataKey="Hybrid" fill="#38bdf8" />
              <Bar dataKey="Baseline" fill="#64748b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
