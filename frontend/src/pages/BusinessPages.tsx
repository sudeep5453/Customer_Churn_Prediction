import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertCircle,
  Calculator,
  DollarSign,
  Download,
  FileSpreadsheet,
  Lightbulb,
  Megaphone,
  Plus,
  Search,
} from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/hooks/useAuth";
import { useDataset } from "@/hooks/useDataset";
import { api, API_BASE_URL, getErrorMessage } from "@/services/api";
import { ErrorState, KpiCard, PageHeader, RiskBadge, SkeletonCard } from "@/components/ui/Primitives";
import { downloadBlobUrl, fmtCurrency, fmtDate, fmtPct, riskColor } from "@/utils/format";

export const SegmentationPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["risk-analytics-v2", datasetId],
    queryFn: async () => (await api.get(`/analytics/risk?dataset_id=${datasetId}`)).data,
  });
  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;
  return (
    <div className="space-y-6">
      <PageHeader title="Business Analytics & Segmentation" subtitle="Churn probability histograms and observed historical churn rates across dataset-supported dimensions." />
      <div className="ci-card p-5">
        <h2 className="mb-3 text-sm font-semibold">Predicted Probability Histogram</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.probability_histogram}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
              <XAxis dataKey="range" stroke="#94A3B8" fontSize={11} />
              <YAxis stroke="#94A3B8" fontSize={11} />
              <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
              <Bar dataKey="count" fill="#8B5CF6" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="grid gap-6 lg:grid-cols-3">
        {Object.entries(data.dimension_breakdowns || {}).map(([dim, rows]: [string, any]) => (
          <div key={dim} className="ci-card p-5">
            <h3 className="mb-3 text-sm font-semibold capitalize">{dim.replace(/_/g, " ")}</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="group" stroke="#94A3B8" fontSize={10} />
                  <YAxis stroke="#94A3B8" fontSize={10} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                  <Tooltip formatter={(v: number) => fmtPct(v)} contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                  <Bar dataKey="observed_churn_rate" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

export const RecommendationsPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { user } = useAuth();
  const qc = useQueryClient();
  const [selectedCode, setSelectedCode] = useState("");

  const { data: hrData, isLoading, error, refetch } = useQuery({
    queryKey: ["high-risk-customers", datasetId],
    queryFn: async () => (await api.get(`/customers/high-risk?dataset_id=${datasetId}&limit=15`)).data,
  });

  const targetCode = selectedCode || hrData?.items?.[0]?.customer_code;
  const { data: recData, refetch: refetchRecs } = useQuery({
    queryKey: ["rec-detail-v2", datasetId, targetCode],
    queryFn: async () => (await api.get(`/recommendations/${targetCode}?dataset_id=${datasetId}&persist=true`)).data,
    enabled: !!targetCode,
  });

  const updateStatus = async (dbId: number, status: string) => {
    try {
      await api.patch(`/recommendations/${dbId}/status`, { status });
      toast.success(`Action moved to '${status.replace(/_/g, " ")}'`);
      refetchRecs();
      qc.invalidateQueries({ queryKey: ["dashboard-overview-v2"] });
    } catch (err) { toast.error(getErrorMessage(err)); }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Personalized Retention Action Plans"
        subtitle="Business-aware ranking powered by churn probability, billing exposure, SHAP attributions, and configurable intervention costs. All workflow states persist to DB."
      />
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="ci-card p-4 lg:col-span-4 space-y-2 max-h-[600px] overflow-y-auto">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider ci-muted">Top High-Risk Accounts</div>
          {(hrData?.items || []).map((c: any) => (
            <button
              key={c.customer_code}
              onClick={() => setSelectedCode(c.customer_code)}
              className={`w-full rounded-xl border p-3 text-left transition ${targetCode === c.customer_code ? "border-[#6366F1] bg-[#6366F1]/10" : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]"}`}
            >
              <div className="flex items-center justify-between text-xs"><span className="font-mono font-semibold">{c.customer_code}</span><RiskBadge band={c.risk_band} /></div>
              <div className="mt-1 flex justify-between text-[11px] ci-muted"><span className="truncate">{c.segment_label}</span><span className="font-mono text-red-400">{fmtPct(c.churn_probability)}</span></div>
            </button>
          ))}
        </div>

        <div className="ci-card p-6 lg:col-span-8">
          {!recData ? (
            <p className="text-sm ci-muted">Select an account to view its action plan.</p>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
                <div>
                  <h2 className="text-lg font-bold font-mono">{recData.customer_code}</h2>
                  <p className="text-xs ci-muted">Churn prob: {fmtPct(recData.churn_probability)} · Currency: {recData.currency}</p>
                </div>
                <div className="flex gap-2">
                  <button onClick={() => downloadBlobUrl(`${API_BASE_URL}/reports/pdf?dataset_id=${datasetId}&report_type=customer&customer_id=${recData.customer_code}`)} className="ci-btn-secondary py-1.5 text-xs"><Download className="h-3.5 w-3.5" /> PDF Plan</button>
                  <Link to={`/customers/${recData.customer_code}`} className="ci-btn-primary py-1.5 text-xs">Full Profile</Link>
                </div>
              </div>
              {recData.recommendations.map((r: any, i: number) => (
                <div key={i} className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-4 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2"><Lightbulb className="h-4 w-4 text-amber-400" /><span className="text-sm font-semibold">{r.title}</span></div>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded-full bg-[#6366F1]/15 px-2 py-0.5 text-[10px] font-semibold text-[#A5B4FC]">{r.priority}</span>
                      <span className="rounded-full bg-white/10 px-2 py-0.5 text-[10px] font-mono uppercase">{(r.status || "proposed").replace(/_/g, " ")}</span>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] ci-muted font-mono">
                    <span>Dept: <strong className="text-white font-sans">{r.department}</strong></span>
                    <span>ETA: <strong className="text-white font-sans">{r.timeframe}</strong></span>
                    <span>Cost: <strong className="text-[#22D3EE]">{fmtCurrency(r.estimated_cost, r.currency, 0)}</strong></span>
                    {r.supporting_shap_value !== null && r.supporting_shap_value !== undefined && <span>SHAP: <strong className="text-amber-300">{r.supporting_shap_value}</strong></span>}
                  </div>
                  <p className="text-xs leading-relaxed ci-muted">{r.rationale}</p>
                  <ul className="list-disc space-y-0.5 pl-5 text-xs">{r.action_steps.map((st: string, idx: number) => <li key={idx}>{st}</li>)}</ul>
                  {r.db_id && (
                    <div className="flex flex-wrap gap-1.5 pt-2 border-t border-white/5">
                      {["approved", "assigned", "in_progress", "completed", "follow_up_required", "rejected"].map((st) => (
                        <button key={st} disabled={!user || r.status === st} onClick={() => updateStatus(r.db_id, st)} className="ci-btn-secondary py-1 px-2 text-[10px] capitalize">
                          {st.replace(/_/g, " ")}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export const CampaignManagementPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { user } = useAuth();
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const [riskBand, setRiskBand] = useState("Critical");
  const [channel, setChannel] = useState("Email");
  const [budget, setBudget] = useState("5000");
  const [offer, setOffer] = useState("");

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["campaigns-v2", datasetId],
    queryFn: async () => (await api.get(`/campaigns?dataset_id=${datasetId}`)).data,
  });

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.post("/campaigns", { name, dataset_id: datasetId, target_risk_band: riskBand, channel, budget: Number(budget) || 0, offer_summary: offer, status: "draft" });
      setName(""); setOffer(""); qc.invalidateQueries({ queryKey: ["campaigns-v2"] });
      toast.success("Retention campaign created");
    } catch (err) { toast.error(getErrorMessage(err)); }
  };

  const setStatus = async (id: number, status: string) => {
    try { await api.patch(`/campaigns/${id}`, { status }); qc.invalidateQueries({ queryKey: ["campaigns-v2"] }); toast.success(`Status -> ${status}`); }
    catch (err) { toast.error(getErrorMessage(err)); }
  };

  if (isLoading) return <SkeletonCard className="h-72" />;
  if (error) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader title="Retention Campaigns" subtitle="Plan, budget, launch, and track retention outreach campaigns connected to database risk segments." />
      <form onSubmit={handleCreate} className="ci-card p-5 space-y-4">
        <div className="flex items-center gap-2 text-sm font-semibold"><Plus className="h-4 w-4 text-[#6366F1]" /> Create Campaign {!user && <span className="text-[11px] text-amber-400 font-normal">(Sign in required)</span>}</div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <input required value={name} onChange={(e) => setName(e.target.value)} placeholder="Campaign name..." className="ci-input text-xs" />
          <select value={riskBand} onChange={(e) => setRiskBand(e.target.value)} className="ci-input text-xs"><option value="Critical">Critical Risk</option><option value="High">High Risk</option><option value="Moderate">Moderate Risk</option></select>
          <select value={channel} onChange={(e) => setChannel(e.target.value)} className="ci-input text-xs"><option>Email</option><option>Phone Call</option><option>In-App</option><option>SMS</option></select>
          <input type="number" min="0" value={budget} onChange={(e) => setBudget(e.target.value)} placeholder="Budget" className="ci-input text-xs font-mono" />
          <input value={offer} onChange={(e) => setOffer(e.target.value)} placeholder="Offer summary..." className="ci-input text-xs" />
        </div>
        <button type="submit" disabled={!user} className="ci-btn-primary text-xs">Create Campaign</button>
      </form>

      <div className="grid gap-4 md:grid-cols-2">
        {(data?.campaigns || []).map((c: any) => (
          <div key={c.id} className="ci-card p-5 space-y-2">
            <div className="flex items-start justify-between"><div className="flex items-center gap-2"><Megaphone className="h-4 w-4 text-[#8B5CF6]" /><h3 className="text-sm font-semibold">{c.name}</h3></div><span className="rounded-full bg-[#6366F1]/15 px-2.5 py-0.5 text-[10px] font-semibold uppercase text-[#A5B4FC]">{c.status}</span></div>
            <div className="text-xs ci-muted">Target: <RiskBadge band={c.target_risk_band} /> · {c.channel} · Budget: <span className="font-mono text-white">{fmtCurrency(c.budget)}</span></div>
            {c.offer_summary && <p className="text-xs">{c.offer_summary}</p>}
            <div className="flex flex-wrap gap-2 pt-2">{["draft", "active", "paused", "completed"].map((st) => <button key={st} disabled={!user || c.status === st} onClick={() => setStatus(c.id, st)} className="ci-btn-secondary py-1 px-2.5 text-[10px] capitalize">{st}</button>)}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

export const RevenueRiskPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [currency, setCurrency] = useState("USD");
  const [simInput, setSimInput] = useState({ monthly_revenue: 85, baseline_churn_probability: 0.72, scenario_churn_probability: 0.42, intervention_cost: 20, targeted_customers: 200, campaign_budget: 15000, discount_amount: 0, period_months: 1, cost_type: "one_time", assumed_effectiveness_pct: 50 });
  const [simOut, setSimOut] = useState<Record<string, any> | null>(null);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["revenue-analytics-v2", datasetId, currency],
    queryFn: async () => (await api.get(`/analytics/revenue?dataset_id=${datasetId}&currency=${currency}`)).data,
  });

  const runFinSim = async () => {
    try {
      const res = await api.post("/revenue/simulate", { ...simInput, currency });
      setSimOut(res.data);
      toast.success("Financial scenario computed");
    } catch (err) { toast.error(getErrorMessage(err)); }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Revenue Risk & Financial Simulator"
        subtitle="Clearly distinguishes unweighted High/Critical customer MRR from probability-weighted monthly billing exposure."
        actions={
          <>
            <select value={currency} onChange={(e) => setCurrency(e.target.value)} className="ci-input w-24 py-1.5 text-xs font-mono" aria-label="Currency">
              {["USD", "EUR", "GBP", "INR"].map((c) => <option key={c}>{c}</option>)}
            </select>
            <button onClick={() => downloadBlobUrl(`${API_BASE_URL}/reports/pdf?dataset_id=${datasetId}&report_type=revenue`)} className="ci-btn-primary text-xs"><Download className="h-3.5 w-3.5" /> PDF Report</button>
          </>
        }
      />

      {!data.has_monthly_charges ? (
        <div className="ci-card border-amber-500/35 bg-amber-500/5 p-8">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 text-amber-400" />
            <div>
              <h2 className="text-base font-semibold text-amber-300">Monthly Recurring Revenue Unavailable for This Dataset</h2>
              <p className="mt-1 text-sm ci-muted">{data.message}</p>
              <p className="mt-2 text-xs ci-muted">Switch the dataset selector to <strong>IBM Telco Churn</strong> to analyze verified monthly charges. Financial values are never fabricated.</p>
            </div>
          </div>
        </div>
      ) : (
        <>
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-2.5 text-xs text-amber-200">
            <strong>Horizon Notice:</strong> {data.horizon_disclaimer} · Formula: <code className="font-mono">{data.formula}</code> (Currency display symbol only — no automatic FX conversion.)
          </div>

          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard label="Total Observed MRR" value={fmtCurrency(data.total_monthly_revenue, currency)} icon={DollarSign} accent="#10B981" />
            <KpiCard label="High-Risk Customer MRR" value={fmtCurrency(data.high_risk_mrr, currency)} sublabel="Unweighted billing of High-band" icon={DollarSign} accent="#F97316" />
            <KpiCard label="Critical-Risk MRR" value={fmtCurrency(data.critical_risk_mrr, currency)} sublabel="Unweighted billing of Critical-band" icon={DollarSign} accent="#EF4444" />
            <KpiCard label="Prob.-Weighted Exposure" value={fmtCurrency(data.estimated_monthly_revenue_exposure, currency)} sublabel={`${data.exposure_pct_of_mrr}% of MRR · ${data.at_risk_customers} at-risk`} icon={DollarSign} accent="#6366F1" />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="ci-card p-5">
              <h2 className="mb-3 text-sm font-semibold">Revenue Exposure by Risk Band</h2>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.exposure_by_risk_band}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="band" stroke="#94A3B8" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={10} tickFormatter={(v) => `${Math.round(v / 1000)}k`} />
                    <Tooltip formatter={(v: number) => fmtCurrency(v, currency)} contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                    <Bar dataKey="exposure" radius={[6, 6, 0, 0]}>{data.exposure_by_risk_band.map((e: any) => <Cell key={e.band} fill={riskColor(e.band)} />)}</Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="ci-card p-5">
              <h2 className="mb-3 text-sm font-semibold">Monthly Charges vs Churn Probability</h2>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis type="number" dataKey="monthly_charges" name="Monthly" stroke="#94A3B8" fontSize={10} />
                    <YAxis type="number" dataKey="churn_probability" name="Prob" stroke="#94A3B8" fontSize={10} domain={[0, 1]} />
                    <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                    <Scatter data={data.scatter_points} fill="#22D3EE" fillOpacity={0.55} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Top Revenue-Risk Customers */}
          <div className="ci-card p-5 overflow-x-auto">
            <h2 className="mb-3 text-sm font-semibold">Top Probability-Weighted Revenue Exposure Accounts</h2>
            <table className="w-full text-left text-xs">
              <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-2">Customer</th><th className="py-2 px-2">Contract</th><th className="py-2 px-2 text-right">Monthly</th><th className="py-2 px-2 text-right">Prob</th><th className="py-2 px-2 text-right">Exposure/mo</th><th className="py-2 pl-2">Risk</th></tr></thead>
              <tbody>
                {(data.top_revenue_risk_customers || []).slice(0, 10).map((c: any) => (
                  <tr key={c.customer_code} className="border-b border-[var(--border-subtle)]/40">
                    <td className="py-2 pr-2 font-mono font-semibold"><Link to={`/customers/${c.customer_code}`} className="text-[#A5B4FC] hover:underline">{c.customer_code}</Link></td>
                    <td className="py-2 px-2 ci-muted">{c.contract}</td>
                    <td className="py-2 px-2 text-right font-mono">{fmtCurrency(c.monthly_charges, currency, 2)}</td>
                    <td className="py-2 px-2 text-right font-mono">{fmtPct(c.churn_probability)}</td>
                    <td className="py-2 px-2 text-right font-mono text-red-400">{fmtCurrency(c.monthly_billing_exposure, currency, 2)}</td>
                    <td className="py-2 pl-2"><RiskBadge band={c.risk_band} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {/* Financial Retention ROI Simulator */}
      <div className="ci-card-glass p-6 space-y-4">
        <div className="flex items-center gap-2"><Calculator className="h-5 w-5 text-[#22D3EE]" /><h2 className="text-base font-semibold">Revenue Retention ROI Simulator (Non-Causal Scenario)</h2></div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5 text-xs">
          {[
            ["monthly_revenue", "Monthly Rev / Cust"],
            ["baseline_churn_probability", "Baseline Prob (0–1)"],
            ["scenario_churn_probability", "Scenario Prob (0–1)"],
            ["intervention_cost", "Cost / Cust"],
            ["targeted_customers", "Targeted Customers"],
            ["discount_amount", "Discount / Cust / Mo"],
            ["period_months", "Horizon (months)"],
            ["campaign_budget", "Campaign Budget"],
            ["assumed_effectiveness_pct", "Effectiveness (%)"],
          ].map(([k, lbl]) => (
            <div key={k}>
              <label className="mb-1 block text-[10px] uppercase ci-muted">{lbl}</label>
              <input type="number" step="any" value={(simInput as any)[k]} onChange={(e) => setSimInput((p) => ({ ...p, [k]: Number(e.target.value) }))} className="ci-input py-1.5 font-mono text-xs" />
            </div>
          ))}
          <div>
            <label className="mb-1 block text-[10px] uppercase ci-muted">Cost Type</label>
            <select value={simInput.cost_type} onChange={(e) => setSimInput((p) => ({ ...p, cost_type: e.target.value }))} className="ci-input py-1.5 text-xs">
              <option value="one_time">One-Time</option>
              <option value="recurring">Recurring / Mo</option>
            </select>
          </div>
        </div>
        <button onClick={runFinSim} className="ci-btn-primary text-xs">Calculate Financial Scenario</button>

        {simOut && (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 font-mono text-xs pt-2">
            <div className="rounded-xl border border-white/10 bg-[#0C1222] p-3"><div className="font-sans text-[10px] ci-muted">Potential Retained Rev</div><div className="mt-1 text-lg font-bold text-[#10B981]">{fmtCurrency(simOut.potential_retained_period, currency, 0)}</div></div>
            <div className="rounded-xl border border-white/10 bg-[#0C1222] p-3"><div className="font-sans text-[10px] ci-muted">Total Investment</div><div className="mt-1 text-lg font-bold">{fmtCurrency(simOut.total_investment, currency, 0)}</div><div className="text-[10px] ci-muted">{simOut.within_budget ? "Within budget" : "Exceeds budget"}</div></div>
            <div className="rounded-xl border border-white/10 bg-[#0C1222] p-3"><div className="font-sans text-[10px] ci-muted">Net Retention Benefit</div><div className={`mt-1 text-lg font-bold ${simOut.net_retention_benefit >= 0 ? "text-[#22D3EE]" : "text-red-400"}`}>{fmtCurrency(simOut.net_retention_benefit, currency, 0)}</div></div>
            <div className="rounded-xl border border-white/10 bg-[#0C1222] p-3"><div className="font-sans text-[10px] ci-muted">Scenario ROI</div><div className="mt-1 text-lg font-bold text-[#A5B4FC]">{simOut.scenario_roi_pct !== null ? `${simOut.scenario_roi_pct}%` : "N/A (0 cost)"}</div></div>
          </div>
        )}
      </div>
    </div>
  );
};

export const ReportsPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data: history, refetch } = useQuery({ queryKey: ["reports-history-v2"], queryFn: async () => (await api.get("/reports/history")).data });
  const exportCsv = (reportType: string, fmt: string) => { downloadBlobUrl(`${API_BASE_URL}/reports/export?dataset_id=${datasetId}&report_type=${reportType}&fmt=${fmt}`); setTimeout(() => refetch(), 1200); toast.success(`Exporting ${reportType}.${fmt}`); };
  const exportPdf = (pdfType: string) => { downloadBlobUrl(`${API_BASE_URL}/reports/pdf?dataset_id=${datasetId}&report_type=${pdfType}`); setTimeout(() => refetch(), 1200); toast.success(`Generating ${pdfType} PDF report`); };

  return (
    <div className="space-y-6">
      <PageHeader title="Premium Reporting System" subtitle="Download real-data Executive, Evaluation, Revenue Risk, and Customer reports in PDF, Excel, CSV, or JSON." />
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {[
          { title: "Executive Summary", desc: "KPIs, active model & top priority accounts.", pdf: "executive" },
          { title: "Model Evaluation", desc: "All 12 models, calibration, ECE & before/after.", pdf: "evaluation", csv: "model_comparison" },
          { title: "Revenue Exposure", desc: "MRR, weighted exposure & contract breakdowns.", pdf: "revenue" },
          { title: "Customer Portfolio", desc: `All scored records for ${datasetId}.`, csv: "customers" },
        ].map((r) => (
          <div key={r.title} className="ci-card p-5 flex flex-col justify-between">
            <div><h2 className="text-sm font-semibold">{r.title}</h2><p className="mt-1 text-xs ci-muted">{r.desc}</p></div>
            <div className="mt-4 flex flex-wrap gap-2">
              {r.pdf && <button onClick={() => exportPdf(r.pdf!)} className="ci-btn-primary py-1.5 px-3 text-xs"><Download className="h-3.5 w-3.5" /> PDF</button>}
              {r.csv && <button onClick={() => exportCsv(r.csv!, "csv")} className="ci-btn-secondary py-1.5 px-3 text-xs">CSV</button>}
              {r.csv && <button onClick={() => exportCsv(r.csv!, "xlsx")} className="ci-btn-secondary py-1.5 px-3 text-xs"><FileSpreadsheet className="h-3.5 w-3.5" /> XLSX</button>}
            </div>
          </div>
        ))}
      </div>
      <div className="ci-card p-5 overflow-x-auto">
        <h2 className="mb-3 text-sm font-semibold">Recent Export Audit Trail</h2>
        <table className="w-full text-left text-xs">
          <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-3">Report</th><th className="py-2 px-2">Dataset</th><th className="py-2 px-2 uppercase">Format</th><th className="py-2 px-2 text-right">Rows</th><th className="py-2 pl-2 text-right">Generated</th></tr></thead>
          <tbody>{(history?.reports || []).map((r: any) => <tr key={r.id} className="border-b border-[var(--border-subtle)]/40"><td className="py-2 pr-3 font-medium">{r.report_type}</td><td className="py-2 px-2 font-mono">{r.dataset_id}</td><td className="py-2 px-2 uppercase font-mono">{r.file_format}</td><td className="py-2 px-2 text-right font-mono">{r.row_count}</td><td className="py-2 pl-2 text-right ci-muted">{fmtDate(r.created_at)}</td></tr>)}</tbody>
        </table>
      </div>
    </div>
  );
};

export const PredictionHistoryPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [search, setSearch] = useState("");
  const [riskBand, setRiskBand] = useState("");
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["pred-history-v2", datasetId, search, riskBand],
    queryFn: async () => {
      const p = new URLSearchParams({ dataset_id: datasetId, page: "1", page_size: "40" });
      if (search.trim()) p.set("search", search.trim());
      if (riskBand) p.set("risk_band", riskBand);
      return (await api.get(`/predictions/history?${p.toString()}`)).data;
    },
  });
  if (isLoading) return <SkeletonCard className="h-72" />;
  if (error) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;
  return (
    <div className="space-y-6">
      <PageHeader title="Prediction History" subtitle="Immutable audit trail preserving original model versions on every historical prediction." />
      <div className="ci-card p-5">
        <div className="mb-4 flex flex-wrap gap-3">
          <div className="relative"><Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search customer ID..." className="ci-input py-2 pl-9 text-xs w-52" /></div>
          <select value={riskBand} onChange={(e) => setRiskBand(e.target.value)} className="ci-input w-36 py-2 text-xs"><option value="">All Risks</option><option>Critical</option><option>High</option><option>Moderate</option><option>Low</option></select>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-3">Customer ID</th><th className="py-2 px-2">Type</th><th className="py-2 px-2 text-right">Churn Prob</th><th className="py-2 px-2">Risk</th><th className="py-2 px-2">Model Version</th><th className="py-2 pl-2 text-right">Timestamp</th></tr></thead>
            <tbody>{(data?.items || []).map((p: any) => <tr key={p.id} className="border-b border-[var(--border-subtle)]/40"><td className="py-2 pr-3 font-mono font-semibold">{p.customer_code}</td><td className="py-2 px-2 capitalize">{p.prediction_type}</td><td className="py-2 px-2 text-right font-mono">{fmtPct(p.churn_probability)}</td><td className="py-2 px-2"><RiskBadge band={p.risk_band} /></td><td className="py-2 px-2 font-mono text-[10.5px] ci-muted">{p.model_version}</td><td className="py-2 pl-2 text-right ci-muted">{fmtDate(p.created_at)}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
