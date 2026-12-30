import React from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, BookOpen, Moon, RotateCcw, Shield, Sun } from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/hooks/useAuth";
import { useDataset } from "@/hooks/useDataset";
import { useTheme } from "@/hooks/useTheme";
import { api, API_BASE_URL, getErrorMessage } from "@/services/api";
import { ErrorState, KpiCard, PageHeader, SkeletonCard } from "@/components/ui/Primitives";
import { fmtPct } from "@/utils/format";

export const ModelMonitoringPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { isAdmin } = useAuth();
  const qc = useQueryClient();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["monitoring-v2", datasetId],
    queryFn: async () => (await api.get(`/monitoring?dataset_id=${datasetId}`)).data,
  });

  const handleRollback = async () => {
    try { await api.post(`/models/${datasetId}/rollback`); toast.success("Model rolled back to previous snapshot"); qc.invalidateQueries(); }
    catch (err) { toast.error(getErrorMessage(err)); }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  const pm = data.prediction_monitoring;
  const tel = data.api_telemetry || {};
  const fairness = data.fairness_evaluation || {};

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Monitoring & Responsible AI"
        subtitle="PSI & Jensen-Shannon drift, live API telemetry, fairness slice auditing, and rollback safety."
        badge={data.model_trained ? "Monitoring Active" : "Model not trained"}
        actions={isAdmin && data.rollback_available ? <button onClick={handleRollback} className="ci-btn-secondary text-xs"><RotateCcw className="h-3.5 w-3.5" /> Rollback Model</button> : undefined}
      />

      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Logged Predictions" value={pm.logged_predictions} sublabel="Live accuracy withheld (no ground truth)" icon={Activity} accent="#6366F1" />
        <KpiCard label="Avg API Latency" value={tel.avg_api_latency_ms !== null ? `${tel.avg_api_latency_ms} ms` : "—"} sublabel={`P95: ${tel.p95_api_latency_ms ?? "—"} ms`} icon={Activity} accent="#22D3EE" />
        <KpiCard label="API Requests / Err" value={`${tel.total_requests || 0}`} sublabel={`Error rate: ${tel.error_rate_pct || 0}%`} icon={Activity} accent="#10B981" />
        <KpiCard label="Avg Predicted Prob" value={pm.avg_predicted_probability !== null ? fmtPct(pm.avg_predicted_probability) : "—"} sublabel={`Pred latency: ${pm.avg_latency_ms ?? "—"} ms`} icon={Activity} accent="#8B5CF6" />
      </div>

      <div className="ci-card p-5 overflow-x-auto">
        <h2 className="text-sm font-semibold">Feature Distribution Drift (PSI · Jensen-Shannon Divergence · KS Test)</h2>
        <p className="mb-3 text-xs ci-muted">{data.drift_note}</p>
        {data.feature_drift.length === 0 ? (
          <p className="py-6 text-center text-xs ci-muted">Log at least 10 predictions to compute live distribution drift against training baseline.</p>
        ) : (
          <table className="w-full text-left text-xs">
            <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-3">Feature</th><th className="py-2 px-2 text-right">PSI</th><th className="py-2 px-2 text-right">JS Div</th><th className="py-2 px-2 text-right">KS Stat</th><th className="py-2 px-2 text-right">Ref Mean</th><th className="py-2 px-2 text-right">Cur Mean</th><th className="py-2 pl-2">Status</th></tr></thead>
            <tbody>{data.feature_drift.map((d: any) => (
              <tr key={d.feature} className="border-b border-[var(--border-subtle)]/40">
                <td className="py-2 pr-3 font-mono">{d.feature}</td>
                <td className="py-2 px-2 text-right font-mono">{d.psi.toFixed(4)}</td>
                <td className="py-2 px-2 text-right font-mono">{(d.js_divergence ?? 0).toFixed(4)}</td>
                <td className="py-2 px-2 text-right font-mono">{d.ks_stat.toFixed(3)}</td>
                <td className="py-2 px-2 text-right font-mono">{d.ref_mean ?? "—"}</td>
                <td className="py-2 px-2 text-right font-mono">{d.cur_mean ?? "—"}</td>
                <td className="py-2 pl-2"><span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${d.status === "stable" ? "bg-emerald-500/15 text-emerald-400" : d.status === "moderate_drift" ? "bg-amber-500/15 text-amber-400" : "bg-red-500/15 text-red-400"}`}>{d.status}</span></td>
              </tr>
            ))}</tbody>
          </table>
        )}
      </div>

      <div className="ci-card p-5">
        <div className="mb-3 flex items-center gap-2"><Shield className="h-4 w-4 text-emerald-400" /><h2 className="text-sm font-semibold">Demographic Fairness Audit (Untouched Test Set)</h2></div>
        <p className="mb-3 text-xs ci-muted">Excluded from deployed features by default: <span className="font-mono text-white">{(data.sensitive_attributes_excluded_by_default || []).join(", ") || "None present"}</span></p>
        {Object.keys(fairness).length === 0 ? (
          <p className="text-xs ci-muted">Switch to IBM Telco Churn to inspect gender, senior citizen, partner, and dependents slices.</p>
        ) : (
          <div className="grid gap-4 lg:grid-cols-2">
            {Object.entries(fairness).map(([attr, obj]: [string, any]) => (
              <div key={attr} className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-4">
                <div className="mb-2 flex items-center justify-between text-xs"><span className="font-semibold capitalize">{attr.replace(/_/g, " ")}</span>{obj.disparity_gaps?.recall_gap !== undefined && <span className="font-mono text-[10px] text-[#22D3EE]">Recall gap: {(obj.disparity_gaps.recall_gap * 100).toFixed(1)} pp · FPR gap: {(obj.disparity_gaps.fpr_gap * 100).toFixed(1)} pp</span>}</div>
                <table className="w-full text-left text-[11px]">
                  <thead><tr className="border-b border-white/10 ci-muted"><th className="py-1">Group</th><th className="py-1 text-right">n</th><th className="py-1 text-right">Recall</th><th className="py-1 text-right">FPR</th><th className="py-1 text-right">FNR</th></tr></thead>
                  <tbody>{(obj.groups || []).map((g: any) => <tr key={g.group} className="border-b border-white/5"><td className="py-1.5 font-medium">{g.group}</td><td className="py-1.5 text-right font-mono">{g.count}</td><td className="py-1.5 text-right font-mono">{g.skipped ? "—" : fmtPct(g.recall)}</td><td className="py-1.5 text-right font-mono">{g.skipped ? "—" : fmtPct(g.fpr)}</td><td className="py-1.5 text-right font-mono">{g.skipped ? "—" : fmtPct(g.fnr)}</td></tr>)}</tbody>
                </table>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export const SettingsPage: React.FC = () => {
  const { theme, toggleTheme } = useTheme();
  const { datasetId, setDatasetId } = useDataset();
  const { user } = useAuth();
  const { data: cfg, refetch } = useQuery({ queryKey: ["strategy-config"], queryFn: async () => (await api.get("/strategy/config")).data });
  const [saving, setSaving] = React.useState(false);
  const [form, setForm] = React.useState<any>(null);

  React.useEffect(() => { if (cfg) setForm(cfg); }, [cfg]);

  const saveConfig = async () => {
    setSaving(true);
    try { await api.put("/strategy/config", form); toast.success("Retention strategy & currency settings saved"); refetch(); }
    catch (err) { toast.error(getErrorMessage(err)); }
    finally { setSaving(false); }
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <PageHeader title="Application & Strategy Settings" subtitle="Theme, active dataset default, currency display, and retention budget assumptions." />
      <div className="ci-card p-6 space-y-5">
        <div className="flex items-center justify-between">
          <div><div className="text-sm font-semibold">Interface Theme</div><div className="text-xs ci-muted">Enterprise Dark (#060914) or Light Mode</div></div>
          <button onClick={toggleTheme} className="ci-btn-secondary text-xs">{theme === "dark" ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}{theme === "dark" ? "Light Mode" : "Dark Mode"}</button>
        </div>
        <div className="border-t border-[var(--border-subtle)] pt-4">
          <div className="mb-2 text-sm font-semibold">Default Active Dataset</div>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value as any)} className="ci-input max-w-sm text-xs">
            <option value="telecom">Telecom Churn (OpenML 40701)</option>
            <option value="ibm_telco">IBM Telco Customer Churn</option>
          </select>
        </div>
        {form && (
          <div className="border-t border-[var(--border-subtle)] pt-4 space-y-3">
            <div className="text-sm font-semibold">Retention Strategy & Budget Configuration {!user && <span className="text-xs font-normal text-amber-400">(Sign in to update)</span>}</div>
            <div className="grid gap-3 sm:grid-cols-2 text-xs">
              <div><label className="mb-1 block ci-muted">Display Currency</label><select value={form.currency} onChange={(e) => setForm({ ...form, currency: e.target.value })} className="ci-input py-1.5 font-mono text-xs">{["USD", "EUR", "GBP", "INR"].map((c) => <option key={c}>{c}</option>)}</select></div>
              <div><label className="mb-1 block ci-muted">Max Discount (%)</label><input type="number" value={form.max_discount_pct} onChange={(e) => setForm({ ...form, max_discount_pct: Number(e.target.value) })} className="ci-input py-1.5 font-mono text-xs" /></div>
              <div><label className="mb-1 block ci-muted">Default Contact Cost</label><input type="number" value={form.default_contact_cost} onChange={(e) => setForm({ ...form, default_contact_cost: Number(e.target.value) })} className="ci-input py-1.5 font-mono text-xs" /></div>
              <div><label className="mb-1 block ci-muted">Max Intervention Cost</label><input type="number" value={form.max_intervention_cost} onChange={(e) => setForm({ ...form, max_intervention_cost: Number(e.target.value) })} className="ci-input py-1.5 font-mono text-xs" /></div>
              <div><label className="mb-1 block ci-muted">Retention Budget</label><input type="number" value={form.retention_budget} onChange={(e) => setForm({ ...form, retention_budget: Number(e.target.value) })} className="ci-input py-1.5 font-mono text-xs" /></div>
              <div><label className="mb-1 block ci-muted">Assumed Effectiveness (%)</label><input type="number" value={form.assumed_effectiveness_pct} onChange={(e) => setForm({ ...form, assumed_effectiveness_pct: Number(e.target.value) })} className="ci-input py-1.5 font-mono text-xs" /></div>
            </div>
            <button onClick={saveConfig} disabled={!user || saving} className="ci-btn-primary text-xs">{saving ? "Saving..." : "Save Strategy Settings"}</button>
          </div>
        )}
        <div className="border-t border-[var(--border-subtle)] pt-4 text-xs ci-muted">Backend API: <code className="font-mono text-[#22D3EE]">{API_BASE_URL}</code></div>
      </div>
    </div>
  );
};

export const HelpDocsPage: React.FC = () => (
  <div className="space-y-6 max-w-4xl">
    <PageHeader title="Help Center & Scientific Transparency" subtitle="Predict Smarter. Explain Clearly. Retain Better." />
    <div className="ci-card p-6 space-y-2 text-xs leading-relaxed ci-muted">
      <div className="flex items-center gap-2 text-sm font-semibold text-white"><BookOpen className="h-4 w-4 text-[#22D3EE]" /> Key Methodological Guarantees</div>
      <p>• <strong>Zero-leakage training:</strong> Stratified 70/30 split prior to imputation, scaling, encoding, Optuna tuning, calibration, and threshold optimization.</p>
      <p>• <strong>Calibration & Reliability:</strong> Active models compare raw vs Platt (sigmoid) vs Isotonic calibration strictly in OOF validation using Brier score + ECE, paired with 5-member bootstrap ensemble disagreement and OOD bounds.</p>
      <p>• <strong>Revenue Risk Honesty:</strong> Clearly separates High/Critical customer MRR from probability-weighted monthly billing exposure, displays the horizon disclaimer, and never fabricates MRR for datasets lacking monthly charges.</p>
      <p>• <strong>Swagger API Explorer:</strong> <a href={`${API_BASE_URL.replace(/\/api$/, "")}/docs`} target="_blank" rel="noreferrer" className="text-[#A5B4FC] underline">Open /docs</a></p>
    </div>
  </div>
);
