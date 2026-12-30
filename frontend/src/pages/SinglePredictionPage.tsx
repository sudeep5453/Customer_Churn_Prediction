import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle, Brain, Download, Lightbulb, RotateCcw, ShieldCheck, Sliders, Sparkles, Wand2 } from "lucide-react";
import { toast } from "sonner";
import { useDataset } from "@/hooks/useDataset";
import { api, getErrorMessage } from "@/services/api";
import type { FeatureSchema, LimeResult, ShapResult } from "@/types";
import { ErrorState, PageHeader, RiskBadge, SkeletonCard } from "@/components/ui/Primitives";
import { downloadJson, fmtCurrency, fmtPct, riskColor } from "@/utils/format";

export const SinglePredictionPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [customerId, setCustomerId] = useState("");
  const [formValues, setFormValues] = useState<Record<string, string | number>>({});
  const [predicting, setPredicting] = useState(false);
  const [explainingShap, setExplainingShap] = useState(false);
  const [explainingLime, setExplainingLime] = useState(false);
  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [shap, setShap] = useState<ShapResult | null>(null);
  const [lime, setLime] = useState<LimeResult | null>(null);

  const { data: schema, isLoading, error, refetch } = useQuery<FeatureSchema>({
    queryKey: ["dataset-schema-v2", datasetId],
    queryFn: async () => (await api.get(`/datasets/${datasetId}/schema`)).data,
  });

  useEffect(() => {
    if (!schema?.fields) return;
    const defaults: Record<string, string | number> = {};
    schema.fields.forEach((f) => { defaults[f.name] = f.default; });
    setFormValues(defaults);
    setCustomerId(datasetId === "ibm_telco" ? "IBM-NEW-001" : "TEL-NEW-001");
    setResult(null); setShap(null); setLime(null);
  }, [schema, datasetId]);

  const groupedFields = useMemo(() => {
    const map: Record<string, Array<Record<string, any>>> = {};
    (schema?.fields || []).forEach((f: any) => {
      const grp = f.group || "Additional attributes";
      if (!map[grp]) map[grp] = [];
      map[grp].push(f);
    });
    return map;
  }, [schema]);

  const loadProfile = (mode: "median" | "high_risk") => {
    if (!schema?.fields) return;
    const vals: Record<string, string | number> = {};
    schema.fields.forEach((f) => { vals[f.name] = f.default; });
    if (mode === "high_risk") {
      if (datasetId === "ibm_telco") {
        Object.assign(vals, { contract: "Month-to-month", tenure: 2, internet_service: "Fiber optic", tech_support: "No", online_security: "No", payment_method: "Electronic check", monthly_charges: 98.5, total_charges: 197.0 });
        setCustomerId("SAMPLE-HIGH-RISK");
      } else {
        Object.assign(vals, { international_plan: "Yes", customer_service_calls: 5, total_day_minutes: 295, total_day_charge: 50.15, total_intl_minutes: 15.2, total_intl_charge: 4.10, voice_mail_plan: "No" });
        setCustomerId("SAMPLE-HIGH-RISK");
      }
      toast.info("Loaded high-risk example profile");
    } else {
      setCustomerId(datasetId === "ibm_telco" ? "IBM-MEDIAN-001" : "TEL-MEDIAN-001");
      toast.info("Loaded training median/mode profile");
    }
    setFormValues(vals); setResult(null); setShap(null); setLime(null);
  };

  const buildFeatures = () => {
    const out: Record<string, string | number> = {};
    schema?.fields.forEach((f) => { out[f.name] = f.type === "number" ? Number(formValues[f.name]) : String(formValues[f.name]); });
    return out;
  };

  const handlePredict = async (e: React.FormEvent, save = true) => {
    e.preventDefault();
    setPredicting(true); setShap(null); setLime(null);
    try {
      const res = await api.post("/predict", { dataset_id: datasetId, customer_id: customerId || undefined, features: buildFeatures(), save_prediction: save, include_shap: true, include_lime: false });
      setResult(res.data); setShap(res.data.shap || null);
      toast.success(save ? "Calibrated prediction saved" : "Prediction computed");
    } catch (err) { toast.error(getErrorMessage(err)); }
    finally { setPredicting(false); }
  };

  const runShap = async () => {
    setExplainingShap(true);
    try { const r = await api.post<ShapResult>("/explain/shap", { dataset_id: datasetId, features: buildFeatures() }); setShap(r.data); }
    catch (err) { toast.error(getErrorMessage(err)); }
    finally { setExplainingShap(false); }
  };

  const runLime = async () => {
    setExplainingLime(true);
    try { const r = await api.post<LimeResult>("/explain/lime", { dataset_id: datasetId, features: buildFeatures() }); setLime(r.data); }
    catch (err) { toast.error(getErrorMessage(err)); }
    finally { setExplainingLime(false); }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !schema) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  const prob = result ? Number(result.churn_probability) : 0;
  const gaugeStroke = riskColor(result?.risk_band);
  const circ = 2 * Math.PI * 52;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Single Customer Prediction"
        subtitle={`Dynamic schema-validated scoring with calibrated probabilities, bootstrap disagreement uncertainty, and OOD quality warnings (${schema.display_name}).`}
        actions={
          <>
            <button type="button" onClick={() => loadProfile("median")} className="ci-btn-secondary text-xs"><RotateCcw className="h-3.5 w-3.5" /> Reset / Median</button>
            <button type="button" onClick={() => loadProfile("high_risk")} className="ci-btn-secondary text-xs text-orange-400"><Wand2 className="h-3.5 w-3.5" /> Sample High-Risk</button>
            {result && <button type="button" onClick={() => downloadJson({ prediction: result, shap, lime }, `prediction_${result.customer_id}.json`)} className="ci-btn-secondary text-xs"><Download className="h-3.5 w-3.5" /> Export Report</button>}
          </>
        }
      />

      <div className="grid gap-6 xl:grid-cols-12">
        <form onSubmit={(e) => handlePredict(e, true)} className="ci-card p-6 xl:col-span-7 space-y-5">
          <div>
            <label className="mb-1 block text-xs font-medium ci-muted" htmlFor="pred-cust-id">Customer Identifier (excluded from ML features)</label>
            <input id="pred-cust-id" value={customerId} onChange={(e) => setCustomerId(e.target.value)} className="ci-input font-mono max-w-xs" placeholder="CUST-10042" />
          </div>

          {Object.entries(groupedFields).map(([groupName, fields]) => (
            <div key={groupName} className="space-y-3 border-t border-[var(--border-subtle)] pt-4">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#22D3EE]">{groupName}</div>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {fields.map((field) => (
                  <div key={field.name}>
                    <label className="mb-1 block text-[11px] font-medium ci-muted truncate" htmlFor={`f-${field.name}`} title={`${field.label}${field.min !== null ? ` (${field.min}–${field.max})` : ""}`}>
                      {field.label}
                    </label>
                    {field.type === "categorical" ? (
                      <select id={`f-${field.name}`} value={String(formValues[field.name] ?? field.default)} onChange={(e) => setFormValues((prev) => ({ ...prev, [field.name]: e.target.value }))} className="ci-input py-2 text-xs">
                        {field.options.map((opt: string) => <option key={opt} value={opt}>{opt}</option>)}
                      </select>
                    ) : (
                      <input id={`f-${field.name}`} type="number" step="any" value={formValues[field.name] ?? field.default} onChange={(e) => setFormValues((prev) => ({ ...prev, [field.name]: e.target.value }))} className="ci-input py-2 font-mono text-xs" />
                    )}
                  </div>
                ))}
              </div>
            </div>
          ))}

          <div className="flex flex-wrap gap-3 border-t border-[var(--border-subtle)] pt-4">
            <button type="submit" disabled={predicting} className="ci-btn-primary"><Sparkles className="h-4 w-4" />{predicting ? "Scoring..." : "Predict & Save"}</button>
            <button type="button" onClick={runShap} disabled={explainingShap} className="ci-btn-secondary"><Brain className="h-4 w-4 text-[#22D3EE]" />{explainingShap ? "Computing..." : "SHAP Explanation"}</button>
            <button type="button" onClick={runLime} disabled={explainingLime} className="ci-btn-secondary"><Brain className="h-4 w-4 text-[#8B5CF6]" />{explainingLime ? "Computing..." : "LIME Explanation"}</button>
          </div>
        </form>

        <div className="space-y-5 xl:col-span-5">
          {!result ? (
            <div className="ci-card-glass flex h-full min-h-[300px] flex-col items-center justify-center p-8 text-center">
              <Sparkles className="h-10 w-10 text-[#6366F1]/70" />
              <h3 className="mt-3 text-base font-semibold">Ready to Score Customer</h3>
              <p className="mt-1 max-w-xs text-xs ci-muted">Click <strong>Predict &amp; Save</strong> or load the <strong>Sample High-Risk</strong> profile to inspect calibrated probabilities, reliability diagnostics, SHAP attributions, and personalized retention plans.</p>
            </div>
          ) : (
            <>
              {/* Animated SVG Gauge Card */}
              <div className="ci-card-glass p-6">
                <div className="flex items-center gap-5">
                  <svg width="128" height="128" viewBox="0 0 128 128" className="shrink-0">
                    <circle cx="64" cy="64" r="52" fill="none" stroke="rgba(148,163,184,0.18)" strokeWidth="11" />
                    <circle cx="64" cy="64" r="52" fill="none" stroke={gaugeStroke} strokeWidth="11" strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={circ * (1 - prob)} transform="rotate(-90 64 64)" style={{ transition: "stroke-dashoffset 0.7s ease" }} />
                    <text x="64" y="62" textAnchor="middle" fill="#F8FAFC" fontSize="22" fontWeight="800" fontFamily="JetBrains Mono">{fmtPct(prob, 1)}</text>
                    <text x="64" y="80" textAnchor="middle" fill="#94A3B8" fontSize="10">CHURN PROB</text>
                  </svg>
                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="font-mono text-xs ci-muted">{result.customer_id}</div>
                    <div className="flex flex-wrap items-center gap-2"><span className="text-lg font-bold">{result.predicted_label}</span><RiskBadge band={result.risk_band} /></div>
                    <div className="text-xs ci-muted">Retain prob: <span className="font-mono text-emerald-400">{fmtPct(result.retention_probability, 1)}</span> · thr: <span className="font-mono">{fmtPct(result.decision_threshold, 1)}</span></div>
                    <div className="text-[11px] ci-muted">Calibration: <span className="font-mono text-[#22D3EE]">{result.calibration_method}</span></div>
                    {result.estimated_monthly_billing_exposure !== null && (
                      <div className="text-xs font-mono text-[#A5B4FC]">Billing exposure: {fmtCurrency(result.estimated_monthly_billing_exposure, result.currency, 2)}/mo</div>
                    )}
                  </div>
                </div>

                {/* Reliability & Uncertainty Banner */}
                <div className="mt-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3 text-[11px] space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 font-semibold"><ShieldCheck className="h-3.5 w-3.5 text-[#22D3EE]" /> Reliability: {result.reliability_status}</span>
                    {result.uncertainty?.available && <span className="font-mono ci-muted">Bootstrap σ={result.uncertainty.uncertainty_std} [{(result.uncertainty.disagreement_range[0]*100).toFixed(0)}–{(result.uncertainty.disagreement_range[1]*100).toFixed(0)}%]</span>}
                  </div>
                  {(result.reliability_warnings || []).map((w: string, i: number) => (
                    <div key={i} className="flex items-start gap-1.5 text-amber-300"><AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" /><span>{w}</span></div>
                  ))}
                  <div className="text-[10px] ci-muted font-mono">Model: {result.model_name} · v{result.model_version} · {result.latency_ms} ms</div>
                </div>

                <div className="mt-3 flex flex-wrap gap-2">
                  <Link to="/simulate" className="ci-btn-secondary py-1.5 text-xs"><Sliders className="h-3.5 w-3.5" /> What-If Simulator</Link>
                  <Link to="/explain/compare" className="ci-btn-secondary py-1.5 text-xs"><Brain className="h-3.5 w-3.5" /> SHAP vs LIME</Link>
                </div>
              </div>

              {shap && (
                <div className="ci-card p-5">
                  <div className="mb-1 flex items-center justify-between"><h3 className="text-sm font-semibold">SHAP Local Attributions</h3><span className="text-[10px] font-mono text-[#22D3EE]">{shap.output_space}</span></div>
                  <p className="mb-3 text-xs ci-muted">{shap.human_explanation}</p>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={shap.top_factors.slice(0, 8)} layout="vertical" margin={{ left: 10 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                        <XAxis type="number" stroke="#94A3B8" fontSize={10} />
                        <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10} width={135} />
                        <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                        <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>{shap.top_factors.slice(0, 8).map((item) => <Cell key={item.feature} fill={item.shap_value >= 0 ? "#EF4444" : "#10B981"} />)}</Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {result.recommendations?.length > 0 && (
                <div className="ci-card p-5">
                  <div className="mb-3 flex items-center gap-2"><Lightbulb className="h-4 w-4 text-amber-400" /><h3 className="text-sm font-semibold">Personalized Retention Action Plan</h3></div>
                  <div className="space-y-2.5">
                    {result.recommendations.slice(0, 4).map((r: any, idx: number) => (
                      <div key={idx} className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3 text-xs">
                        <div className="flex items-center justify-between gap-2"><span className="font-semibold">{r.title}</span><span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-400">{r.priority}</span></div>
                        <div className="mt-0.5 text-[10px] text-[#22D3EE]">{r.department} · {r.timeframe} · Est. cost: {fmtCurrency(r.estimated_cost, r.currency, 0)}</div>
                        <p className="mt-1 text-[11px] ci-muted">{r.rationale}</p>
                      </div>
                    ))}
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
