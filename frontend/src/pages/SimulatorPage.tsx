import React, { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, RotateCcw, Sliders } from "lucide-react";
import { toast } from "sonner";
import { useDataset } from "@/hooks/useDataset";
import { api, getErrorMessage } from "@/services/api";
import type { FeatureSchema } from "@/types";
import { ErrorState, PageHeader, RiskBadge, SkeletonCard } from "@/components/ui/Primitives";
import { fmtPct } from "@/utils/format";

export const SimulatorPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [searchParams] = useSearchParams();
  const customerParam = searchParams.get("customer");

  const [original, setOriginal] = useState<Record<string, string | number>>({});
  const [modified, setModified] = useState<Record<string, string | number>>({});
  const [running, setRunning] = useState(false);
  const [simResult, setSimResult] = useState<Record<string, any> | null>(null);

  const { data: schema, isLoading, error, refetch } = useQuery<FeatureSchema>({
    queryKey: ["sim-schema", datasetId],
    queryFn: async () => (await api.get(`/datasets/${datasetId}/schema`)).data,
  });

  useEffect(() => {
    if (!schema?.fields) return;
    if (customerParam) {
      api
        .get(`/customers/${customerParam}?dataset_id=${datasetId}`)
        .then((res) => {
          const feats = res.data.features || {};
          setOriginal(feats);
          setModified(feats);
        })
        .catch(() => {
          const defs: Record<string, string | number> = {};
          schema.fields.forEach((f) => { defs[f.name] = f.default; });
          setOriginal(defs);
          setModified(defs);
        });
    } else {
      const defs: Record<string, string | number> = {};
      schema.fields.forEach((f) => { defs[f.name] = f.default; });
      setOriginal(defs);
      setModified(defs);
    }
    setSimResult(null);
  }, [schema, datasetId, customerParam]);

  const editableFields = (schema?.fields || []).filter((f) => f.editable);

  const runSimulation = async () => {
    setRunning(true);
    try {
      const res = await api.post("/simulate", {
        dataset_id: datasetId,
        original_features: original,
        modified_features: modified,
        include_explanations: true,
      });
      setSimResult(res.data);
      toast.success("Scenario simulated using live model inference");
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setRunning(false);
    }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !schema) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  const delta = simResult ? Number(simResult.probability_delta) : 0;

  return (
    <div className="space-y-6">
      <PageHeader
        title="What-If Scenario Simulator"
        subtitle="Modify eligible plan, billing, and support parameters to inspect model-predicted churn sensitivity. Immutable and sensitive attributes are locked."
        actions={
          <button
            onClick={() => { setModified({ ...original }); setSimResult(null); }}
            className="ci-btn-secondary text-xs"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset Scenario
          </button>
        }
      />

      <div className="grid gap-6 xl:grid-cols-12">
        <div className="ci-card p-6 xl:col-span-6">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold">Editable Retention Levers</h2>
            {customerParam && <span className="font-mono text-xs text-[#06B6D4]">Loaded: {customerParam}</span>}
          </div>
          <div className="grid gap-3.5 sm:grid-cols-2">
            {editableFields.map((field) => {
              const changed = String(modified[field.name]) !== String(original[field.name]);
              return (
                <div
                  key={field.name}
                  className={`rounded-xl border p-3 transition ${
                    changed ? "border-[#06B6D4]/50 bg-[#06B6D4]/5" : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
                  }`}
                >
                  <label className="mb-1 flex items-center justify-between text-[11px] font-medium ci-muted">
                    <span>{field.label}</span>
                    {changed && <span className="text-[10px] text-[#06B6D4]">modified</span>}
                  </label>
                  {field.type === "categorical" ? (
                    <select
                      value={String(modified[field.name] ?? field.default)}
                      onChange={(e) => setModified((prev) => ({ ...prev, [field.name]: e.target.value }))}
                      className="ci-input py-1.5 text-xs"
                    >
                      {field.options.map((o) => <option key={o} value={o}>{o}</option>)}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
                      value={modified[field.name] ?? field.default}
                      onChange={(e) => setModified((prev) => ({ ...prev, [field.name]: Number(e.target.value) }))}
                      className="ci-input py-1.5 font-mono text-xs"
                    />
                  )}
                  <div className="mt-1 text-[10px] font-mono ci-muted">Original: {String(original[field.name] ?? "—")}</div>
                </div>
              );
            })}
          </div>
          <button onClick={runSimulation} disabled={running} className="ci-btn-primary mt-5 w-full">
            <Sliders className="h-4 w-4" />
            {running ? "Running Live Inference..." : "Simulate Scenario"}
          </button>
        </div>

        <div className="space-y-5 xl:col-span-6">
          {!simResult ? (
            <div className="ci-card-glass flex h-full min-h-[260px] flex-col items-center justify-center p-10 text-center">
              <Sliders className="h-10 w-10 text-[#06B6D4]/60" />
              <h3 className="mt-3 text-base font-semibold">Adjust Parameters &amp; Simulate</h3>
              <p className="mt-1 max-w-sm text-xs ci-muted">
                Every simulation invokes the real active model artifact and recalculates SHAP explanations.
              </p>
            </div>
          ) : (
            <>
              <div className="ci-card-glass p-6">
                <div className="grid items-center gap-4 sm:grid-cols-3">
                  <div>
                    <div className="text-[10px] uppercase ci-muted">Original</div>
                    <div className="mt-1 text-3xl font-extrabold font-mono">
                      {fmtPct(simResult.original.churn_probability)}
                    </div>
                    <div className="mt-1"><RiskBadge band={simResult.original.risk_band} /></div>
                  </div>
                  <div className="flex flex-col items-center text-center">
                    <ArrowRight className="h-5 w-5 ci-muted" />
                    <div className={`mt-1 text-lg font-bold font-mono ${delta <= 0 ? "text-[#10B981]" : "text-red-400"}`}>
                      {delta > 0 ? "+" : ""}{(delta * 100).toFixed(1)} pp
                    </div>
                    <div className="text-[10px] ci-muted">{delta <= 0 ? "Lower risk" : "Higher risk"}</div>
                  </div>
                  <div className="sm:text-right">
                    <div className="text-[10px] uppercase ci-muted">Simulated</div>
                    <div className="mt-1 text-3xl font-extrabold font-mono text-[#06B6D4]">
                      {fmtPct(simResult.simulated.churn_probability)}
                    </div>
                    <div className="mt-1"><RiskBadge band={simResult.simulated.risk_band} /></div>
                  </div>
                </div>
                <p className="mt-4 rounded-xl border border-amber-500/25 bg-amber-500/5 p-3 text-[11px] text-amber-200/90">
                  {simResult.disclaimer}
                </p>
              </div>

              {simResult.modified_features.length > 0 && (
                <div className="ci-card p-5">
                  <h3 className="mb-2 text-sm font-semibold">Modified Features</h3>
                  <div className="space-y-2 text-xs">
                    {simResult.modified_features.map((d: { feature: string; label: string; original: unknown; simulated: unknown }) => (
                      <div key={d.feature} className="flex items-center justify-between rounded-lg bg-[var(--bg-elevated)] px-3 py-2 font-mono">
                        <span className="font-sans font-medium">{d.label}</span>
                        <span>
                          <span className="ci-muted">{String(d.original)}</span> → <span className="text-[#06B6D4]">{String(d.simulated)}</span>
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {simResult.simulated_shap && (
                <div className="ci-card p-5">
                  <h3 className="mb-2 text-sm font-semibold">Updated Simulated SHAP Drivers</h3>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={simResult.simulated_shap.top_factors.slice(0, 8)} layout="vertical">
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                        <XAxis type="number" stroke="#94A3B8" fontSize={10} />
                        <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10} width={135} />
                        <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                        <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                          {simResult.simulated_shap.top_factors.slice(0, 8).map((f: { feature: string; shap_value: number }) => (
                            <Cell key={f.feature} fill={f.shap_value >= 0 ? "#EF4444" : "#10B981"} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
