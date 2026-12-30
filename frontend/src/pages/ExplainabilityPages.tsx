import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Brain, RefreshCw, Scale } from "lucide-react";
import { toast } from "sonner";
import { useDataset } from "@/hooks/useDataset";
import { api, getErrorMessage, mediaUrl } from "@/services/api";
import { PlotlyChart } from "@/charts/PlotlyChart";
import { ErrorState, PageHeader, SkeletonCard } from "@/components/ui/Primitives";
import { fmtPct } from "@/utils/format";

function useSampleCustomers(datasetId: string) {
  return useQuery({
    queryKey: ["sample-customers-xai", datasetId],
    queryFn: async () => (await api.get(`/customers?dataset_id=${datasetId}&page_size=25&sort_by=risk_desc`)).data.items || [],
  });
}

export const XaiDashboardPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [recomputing, setRecomputing] = useState(false);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["global-explain", datasetId],
    queryFn: async () => (await api.get(`/explain/global?dataset_id=${datasetId}`)).data,
  });

  const handleRecompute = async () => {
    setRecomputing(true);
    try {
      await api.get(`/explain/global?dataset_id=${datasetId}&recompute=true`);
      await refetch();
      toast.success("Global SHAP, Permutation Importance, and PDP/ICE recomputed");
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setRecomputing(false);
    }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  // Build Plotly beeswarm traces
  const beeswarmTraces = (data.beeswarm || []).slice(0, 10).reverse().map((item: { label: string; points: Array<{ shap: number; norm_value: number }> }) => ({
    type: "scatter",
    mode: "markers",
    name: item.label,
    x: item.points.map((p) => p.shap),
    y: item.points.map((_, idx) => `${item.label}`),
    marker: {
      size: 6,
      opacity: 0.78,
      color: item.points.map((p) => p.norm_value),
      colorscale: [
        [0, "#06B6D4"],
        [0.5, "#8B5CF6"],
        [1, "#EF4444"],
      ],
    },
    showlegend: false,
    hovertemplate: `${item.label}<br>SHAP: %{x:.4f}<extra></extra>`,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Explainable AI Dashboard"
        subtitle={`Global interpretability artifacts for ${datasetId} using ${data.explainer_type}. Output space: ${data.output_space}.`}
        badge={`n=${data.sample_size} background sample`}
        actions={
          <button onClick={handleRecompute} disabled={recomputing} className="ci-btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${recomputing ? "animate-spin" : ""}`} />
            {recomputing ? "Recomputing..." : "Recompute Global XAI"}
          </button>
        }
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="ci-card p-5">
          <h2 className="text-base font-semibold">Global SHAP Importance (mean |SHAP|)</h2>
          <p className="mb-3 text-xs ci-muted">Output space: {data.output_space}</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(data.global_importance || []).slice(0, 12)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10} width={150} />
                <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                <Bar dataKey="mean_abs_shap" fill="#3B82F6" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="ci-card p-5">
          <h2 className="text-base font-semibold">Permutation Feature Importance (ROC-AUC Drop)</h2>
          <p className="mb-3 text-xs ci-muted">Model-agnostic sensitivity check across 5 permutations</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(data.permutation_importance || []).slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10} width={150} />
                <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                <Bar dataKey="importance_mean" fill="#8B5CF6" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Interactive Plotly Beeswarm */}
      <div className="ci-card p-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">Interactive SHAP Beeswarm Summary</h2>
            <p className="text-xs ci-muted">Cyan = lower feature value, Red = higher feature value. Positive x-axis pushes toward churn.</p>
          </div>
        </div>
        <PlotlyChart
          data={beeswarmTraces}
          layout={{ xaxis: { title: `SHAP value (${data.output_space})` }, margin: { t: 16, r: 24, b: 48, l: 170 } }}
          height={380}
        />
      </div>

      {/* PDP + ICE Curves */}
      {(data.pdp_ice || []).length > 0 && (
        <div className="grid gap-6 lg:grid-cols-3">
          {data.pdp_ice.map((item: { feature: string; label: string; grid: number[]; pdp: number[]; ice_lines: number[][] }) => {
            const chartData = item.grid.map((g, i) => {
              const row: Record<string, number> = { grid: g, pdp: item.pdp[i] };
              item.ice_lines.slice(0, 6).forEach((ln, lIdx) => { row[`ice_${lIdx}`] = ln[i]; });
              return row;
            });
            return (
              <div key={item.feature} className="ci-card p-5">
                <h3 className="text-sm font-semibold">{item.label}</h3>
                <p className="mb-2 text-[11px] ci-muted">Partial Dependence (amber) &amp; ICE curves (blue)</p>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                      <XAxis dataKey="grid" stroke="#94A3B8" fontSize={10} />
                      <YAxis stroke="#94A3B8" fontSize={10} domain={["auto", "auto"]} />
                      <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                      {[0, 1, 2, 3, 4, 5].map((lIdx) => (
                        <Line key={lIdx} type="monotone" dataKey={`ice_${lIdx}`} stroke="#3B82F6" strokeOpacity={0.28} dot={false} strokeWidth={1.2} />
                      ))}
                      <Line type="monotone" dataKey="pdp" stroke="#F59E0B" dot={false} strokeWidth={2.5} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Generated High-Res Publication Plots */}
      <div className="ci-card p-5">
        <h2 className="mb-3 text-base font-semibold">Saved Explainability Visual Artifacts</h2>
        <div className="grid gap-4 md:grid-cols-3">
          {["shap_global_bar.png", "shap_beeswarm.png", "pdp_ice.png"].map((fn) => (
            <div key={fn} className="overflow-hidden rounded-xl border border-white/10 bg-[#0B1120] p-2">
              <img src={mediaUrl("explainability", datasetId, fn)} alt={fn} className="w-full rounded-lg object-contain" loading="lazy" />
              <div className="mt-2 text-center text-[11px] font-mono ci-muted">{fn}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export const ShapAnalysisPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data: customers = [] } = useSampleCustomers(datasetId);
  const [selectedCode, setSelectedCode] = useState("");
  const [shapRes, setShapRes] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (customers.length > 0 && !selectedCode) {
      setSelectedCode(customers[0].customer_code);
    }
  }, [customers, selectedCode]);

  useEffect(() => {
    setSelectedCode("");
    setShapRes(null);
  }, [datasetId]);

  const runExplain = async (code: string) => {
    if (!code) return;
    setLoading(true);
    try {
      const res = await api.post("/explain/shap", { dataset_id: datasetId, customer_id: code, top_k: 12 });
      setShapRes(res.data);
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="SHAP Individual Analysis"
        subtitle="Waterfall & force-style additive attributions powered by SHAP TreeExplainer / LinearExplainer."
      />

      <div className="ci-card flex flex-wrap items-end gap-3 p-5">
        <div className="flex-1 min-w-[220px]">
          <label className="mb-1 block text-xs font-medium ci-muted">Select Customer Record</label>
          <select value={selectedCode} onChange={(e) => setSelectedCode(e.target.value)} className="ci-input font-mono text-xs">
            {customers.map((c: { customer_code: string; churn_probability: number }) => (
              <option key={c.customer_code} value={c.customer_code}>
                {c.customer_code} (P={fmtPct(c.churn_probability)})
              </option>
            ))}
          </select>
        </div>
        <button onClick={() => runExplain(selectedCode)} disabled={loading || !selectedCode} className="ci-btn-primary text-xs">
          <Brain className="h-4 w-4" /> {loading ? "Computing..." : "Generate SHAP Waterfall"}
        </button>
      </div>

      {shapRes && (
        <div className="space-y-5">
          <div className="ci-card-glass p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold">
                {shapRes.explainer_type} · Predicted Prob: <span className="font-mono text-[#06B6D4]">{fmtPct(shapRes.predicted_probability)}</span>
              </div>
              <div className="font-mono text-[11px] ci-muted">
                Base: {shapRes.base_value} · Output space: {shapRes.output_space}
              </div>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">{shapRes.human_explanation}</p>
          </div>

          <div className="ci-card p-5">
            <h2 className="mb-2 text-base font-semibold">SHAP Waterfall Contribution Chart</h2>
            <PlotlyChart
              data={[
                {
                  type: "waterfall",
                  orientation: "h",
                  y: shapRes.waterfall.map((w: { label: string }) => w.label).reverse(),
                  x: shapRes.waterfall.map((w: { shap_value: number }) => w.shap_value).reverse(),
                  increasing: { marker: { color: "#EF4444" } },
                  decreasing: { marker: { color: "#10B981" } },
                  connector: { line: { color: "rgba(148,163,184,0.35)" } },
                },
              ]}
              layout={{ xaxis: { title: `Contribution (${shapRes.output_space})` }, margin: { t: 16, r: 24, b: 48, l: 175 } }}
              height={390}
            />
          </div>
        </div>
      )}
    </div>
  );
};

export const LimeAnalysisPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data: customers = [] } = useSampleCustomers(datasetId);
  const [selectedCode, setSelectedCode] = useState("");
  const [limeRes, setLimeRes] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (customers.length > 0 && !selectedCode) setSelectedCode(customers[0].customer_code);
  }, [customers, selectedCode]);

  useEffect(() => {
    setSelectedCode("");
    setLimeRes(null);
  }, [datasetId]);

  const runLime = async (code: string) => {
    if (!code) return;
    setLoading(true);
    try {
      const res = await api.post("/explain/lime", { dataset_id: datasetId, customer_id: code, top_k: 12, num_samples: 1000 });
      setLimeRes(res.data);
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="LIME Local Surrogate Analysis"
        subtitle="Local Interpretable Model-Agnostic Explanations built with the exact same preprocessing pipeline and predict_proba function."
      />
      <div className="ci-card flex flex-wrap items-end gap-3 p-5">
        <div className="flex-1 min-w-[220px]">
          <label className="mb-1 block text-xs font-medium ci-muted">Select Customer Record</label>
          <select value={selectedCode} onChange={(e) => setSelectedCode(e.target.value)} className="ci-input font-mono text-xs">
            {customers.map((c: { customer_code: string; churn_probability: number }) => (
              <option key={c.customer_code} value={c.customer_code}>
                {c.customer_code} (P={fmtPct(c.churn_probability)})
              </option>
            ))}
          </select>
        </div>
        <button onClick={() => runLime(selectedCode)} disabled={loading || !selectedCode} className="ci-btn-primary text-xs">
          <Brain className="h-4 w-4" /> {loading ? "Sampling Perturbations..." : "Run LIME Explanation"}
        </button>
      </div>

      {limeRes && (
        <div className="space-y-5">
          <div className="ci-card-glass grid gap-4 p-5 sm:grid-cols-4">
            <div><div className="text-[10px] uppercase ci-muted">Model Prob</div><div className="mt-1 text-2xl font-bold font-mono">{fmtPct(limeRes.predicted_probability)}</div></div>
            <div><div className="text-[10px] uppercase ci-muted">Local Surrogate</div><div className="mt-1 text-2xl font-bold font-mono text-[#8B5CF6]">{fmtPct(limeRes.local_surrogate_prediction)}</div></div>
            <div><div className="text-[10px] uppercase ci-muted">Fidelity (R²)</div><div className="mt-1 text-2xl font-bold font-mono text-[#06B6D4]">{Number(limeRes.fidelity_r2).toFixed(4)}</div></div>
            <div><div className="text-[10px] uppercase ci-muted">Intercept</div><div className="mt-1 text-2xl font-bold font-mono">{Number(limeRes.intercept).toFixed(4)}</div></div>
          </div>

          <div className="ci-card p-5">
            <p className="mb-3 text-xs ci-muted">{limeRes.human_explanation}</p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={limeRes.top_factors} layout="vertical" margin={{ left: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                  <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10} width={160} />
                  <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                  <Bar dataKey="weight" radius={[0, 4, 4, 0]}>
                    {limeRes.top_factors.map((f: { feature: string; weight: number }) => (
                      <Cell key={f.feature} fill={f.weight >= 0 ? "#F97316" : "#06B6D4"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export const ShapVsLimePage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data: customers = [] } = useSampleCustomers(datasetId);
  const [selectedCode, setSelectedCode] = useState("");
  const [data, setData] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (customers.length > 0 && !selectedCode) setSelectedCode(customers[0].customer_code);
  }, [customers, selectedCode]);

  useEffect(() => {
    setSelectedCode("");
    setData(null);
  }, [datasetId]);

  const compare = async () => {
    if (!selectedCode) return;
    setLoading(true);
    try {
      const res = await api.post("/explain/compare", { dataset_id: datasetId, customer_id: selectedCode, top_k: 10 });
      setData(res.data);
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="SHAP vs LIME Comparison"
        subtitle="Compare game-theoretic Shapley attributions against local linear surrogate weights for the exact same customer."
      />
      <div className="ci-card flex flex-wrap items-end gap-3 p-5">
        <div className="flex-1 min-w-[220px]">
          <label className="mb-1 block text-xs font-medium ci-muted">Customer Record</label>
          <select value={selectedCode} onChange={(e) => setSelectedCode(e.target.value)} className="ci-input font-mono text-xs">
            {customers.map((c: { customer_code: string; churn_probability: number }) => (
              <option key={c.customer_code} value={c.customer_code}>
                {c.customer_code} (P={fmtPct(c.churn_probability)})
              </option>
            ))}
          </select>
        </div>
        <button onClick={compare} disabled={loading || !selectedCode} className="ci-btn-primary text-xs">
          <Scale className="h-4 w-4" /> {loading ? "Comparing..." : "Compare SHAP & LIME"}
        </button>
      </div>

      {data && (
        <div className="space-y-5">
          <div className="ci-card-glass grid gap-4 p-5 sm:grid-cols-3">
            <div><div className="text-[10px] uppercase ci-muted">Overlapping Top Features</div><div className="mt-1 text-3xl font-extrabold font-mono text-[#10B981]">{data.comparison.common_feature_count}</div></div>
            <div><div className="text-[10px] uppercase ci-muted">Jaccard Agreement</div><div className="mt-1 text-3xl font-extrabold font-mono text-[#3B82F6]">{(data.comparison.jaccard_overlap * 100).toFixed(1)}%</div></div>
            <div><div className="text-[10px] uppercase ci-muted">LIME Local Fidelity (R²)</div><div className="mt-1 text-3xl font-extrabold font-mono text-[#8B5CF6]">{Number(data.lime.fidelity_r2).toFixed(3)}</div></div>
          </div>

          <div className="ci-card p-5">
            <h2 className="mb-3 text-base font-semibold">Feature Ranking &amp; Sign Agreement</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] ci-muted">
                    <th className="py-2 pr-3">Feature</th>
                    <th className="py-2 px-2 text-center">SHAP Rank</th>
                    <th className="py-2 px-2 text-right">SHAP Value</th>
                    <th className="py-2 px-2 text-center">LIME Rank</th>
                    <th className="py-2 px-2 text-right">LIME Weight</th>
                    <th className="py-2 pl-2 text-center">Agreement</th>
                  </tr>
                </thead>
                <tbody>
                  {data.comparison.comparison_table.map((row: { feature: string; label: string; shap_rank: number | null; shap_value: number; lime_rank: number | null; lime_weight: number; in_both: boolean; direction_agrees: boolean | null }) => (
                    <tr key={row.feature} className="border-b border-[var(--border-subtle)]/50">
                      <td className="py-2 pr-3 font-medium">{row.label}</td>
                      <td className="py-2 px-2 text-center font-mono">{row.shap_rank ?? "—"}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.shap_rank ? row.shap_value.toFixed(4) : "—"}</td>
                      <td className="py-2 px-2 text-center font-mono">{row.lime_rank ?? "—"}</td>
                      <td className="py-2 px-2 text-right font-mono">{row.lime_rank ? row.lime_weight.toFixed(4) : "—"}</td>
                      <td className="py-2 pl-2 text-center">
                        {!row.in_both ? (
                          <span className="rounded bg-slate-500/15 px-2 py-0.5 text-[10px] ci-muted">Single method</span>
                        ) : row.direction_agrees ? (
                          <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-400">Agree</span>
                        ) : (
                          <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-400">Sign differ</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-4 rounded-xl border border-white/10 bg-[var(--bg-elevated)] p-3 text-[11px] ci-muted">
              <strong>Limitations:</strong> {data.comparison.limitations_note}
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
