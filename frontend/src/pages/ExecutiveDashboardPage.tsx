import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  DollarSign,
  Download,
  Filter,
  Megaphone,
  ShieldCheck,
  TrendingDown,
  Users,
  X,
} from "lucide-react";
import { useDataset } from "@/hooks/useDataset";
import { api, API_BASE_URL, getErrorMessage } from "@/services/api";
import { AnimatedCounter, ErrorState, KpiCard, PageHeader, RiskBadge, SkeletonCard } from "@/components/ui/Primitives";
import { downloadBlobUrl, fmtCurrency, fmtDate, fmtPct, riskColor } from "@/utils/format";

export const ExecutiveDashboardPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [segment, setSegment] = useState("");
  const [riskBand, setRiskBand] = useState("");
  const [contract, setContract] = useState("");

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["dashboard-overview-v2", datasetId, segment, riskBand, contract],
    queryFn: async () => {
      const p = new URLSearchParams({ dataset_id: datasetId });
      if (segment) p.set("segment", segment);
      if (riskBand) p.set("risk_band", riskBand);
      if (contract) p.set("contract", contract);
      return (await api.get(`/dashboard/overview?${p.toString()}`)).data;
    },
  });

  if (isLoading) {
    return (
      <div className="space-y-6">
        <SkeletonCard className="h-16" />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{[1, 2, 3, 4, 5, 6, 7, 8].map((i) => <SkeletonCard key={i} className="h-28" />)}</div>
      </div>
    );
  }
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  const k = data.kpis;
  const active = data.active_model;
  const tm = active?.test_metrics || {};
  const cur = data.currency || "USD";
  const hasFilters = Boolean(segment || riskBand || contract);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Executive Customer Intelligence"
        subtitle={`Predict Smarter. Explain Clearly. Retain Better. · Live metrics backed by ${data.display_name}.`}
        badge={data.model_trained ? `Active: ${active?.model_name} (${active?.calibration_method || "raw"})` : "Model not trained"}
        actions={
          <>
            <button
              onClick={() => downloadBlobUrl(`${API_BASE_URL}/reports/pdf?dataset_id=${datasetId}&report_type=executive`)}
              className="ci-btn-secondary text-xs"
            >
              <Download className="h-3.5 w-3.5" /> Executive PDF
            </button>
            <Link to="/predict" className="ci-btn-primary text-xs">Score Customer</Link>
          </>
        }
      />

      {/* Interactive Filters Bar */}
      <div className="ci-card flex flex-wrap items-center gap-3 p-3.5">
        <div className="flex items-center gap-1.5 text-xs font-medium ci-muted"><Filter className="h-3.5 w-3.5 text-[#22D3EE]" /> Filters</div>
        <select value={segment} onChange={(e) => setSegment(e.target.value)} className="ci-input w-44 py-1.5 text-xs">
          <option value="">All Segments</option>
          {(data.filters_available?.segments || []).map((s: string) => <option key={s} value={s}>{s}</option>)}
        </select>
        <select value={riskBand} onChange={(e) => setRiskBand(e.target.value)} className="ci-input w-36 py-1.5 text-xs">
          <option value="">All Risk Bands</option>
          {["Low", "Moderate", "High", "Critical"].map((r) => <option key={r} value={r}>{r}</option>)}
        </select>
        {data.filters_available?.contracts?.length > 0 && (
          <select value={contract} onChange={(e) => setContract(e.target.value)} className="ci-input w-40 py-1.5 text-xs">
            <option value="">All Contracts</option>
            {data.filters_available.contracts.map((c: string) => <option key={c} value={c}>{c}</option>)}
          </select>
        )}
        {hasFilters && (
          <button onClick={() => { setSegment(""); setRiskBand(""); setContract(""); }} className="ci-btn-secondary py-1.5 px-2.5 text-xs text-red-400">
            <X className="h-3.5 w-3.5" /> Clear
          </button>
        )}
        <span className="ml-auto text-[11px] ci-muted">Snapshot dataset (no timestamp range filter available)</span>
      </div>

      {/* 12 Enterprise KPI Cards */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Total Customers" value={<AnimatedCounter value={k.total_customers} />} sublabel={`Observed churn: ${fmtPct(k.observed_churn_rate)}`} icon={Users} accent="#6366F1" />
        <KpiCard label="Predicted Churners" value={<AnimatedCounter value={k.predicted_churners} />} sublabel={`${fmtPct(k.predicted_churn_rate)} above thr=${active?.decision_threshold?.toFixed(3) ?? "—"}`} icon={TrendingDown} accent="#EF4444" />
        <KpiCard label="Likely to Remain" value={<AnimatedCounter value={k.predicted_retainers} />} sublabel="Below validated threshold" icon={CheckCircle2} accent="#10B981" />
        <KpiCard label="Critical Risk (≥80%)" value={<AnimatedCounter value={k.critical_risk_customers} />} sublabel="Immediate retention triage" icon={AlertTriangle} accent="#EF4444" />
        <KpiCard label="High Risk (60–79%)" value={<AnimatedCounter value={k.high_risk_customers_only} />} sublabel={`Total High+Crit: ${k.high_risk_customers}`} icon={AlertTriangle} accent="#F97316" />
        <KpiCard label="Avg Churn Probability" value={fmtPct(k.avg_churn_probability)} sublabel="Mean calibrated portfolio score" icon={Activity} accent="#22D3EE" />
        <KpiCard label="Est. Monthly Exposure" value={k.has_monthly_charges ? fmtCurrency(k.estimated_monthly_revenue_exposure, cur) : "N/A"} sublabel={k.has_monthly_charges ? "Σ(P_churn × monthly_charges)" : "No monthly fee field in dataset"} icon={DollarSign} accent="#8B5CF6" />
        <KpiCard label="Active Campaigns" value={<AnimatedCounter value={data.retention_summary.active_campaigns} />} sublabel={`${data.retention_summary.total_campaigns} total · ${data.retention_summary.tracked_recommendations} recs`} icon={Megaphone} accent="#F59E0B" />
        <KpiCard label="Validated Accuracy" value={tm.accuracy !== undefined ? fmtPct(tm.accuracy) : "—"} sublabel="Untouched 30% test split" icon={Cpu} accent="#6366F1" />
        <KpiCard label="Churn Recall" value={tm.recall !== undefined ? fmtPct(tm.recall) : "—"} sublabel="Share of actual churners caught" icon={ShieldCheck} accent="#22D3EE" />
        <KpiCard label="Churn F1-Score" value={tm.f1_score !== undefined ? fmtPct(tm.f1_score) : "—"} sublabel={`ROC-AUC: ${tm.roc_auc?.toFixed(3) ?? "—"}`} icon={TrendingDown} accent="#10B981" />
        <KpiCard label="Calibration (Brier / ECE)" value={tm.brier_score !== undefined ? tm.brier_score.toFixed(3) : "—"} sublabel={tm.ece !== undefined ? `ECE: ${tm.ece.toFixed(3)} · ${active?.calibration_method || "raw"}` : "Lower is better"} icon={ShieldCheck} accent="#8B5CF6" />
      </div>

      {/* Risk Donut + Probability Histogram + Segment Revenue/Risk */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="ci-card p-5">
          <h2 className="text-sm font-semibold">Risk Distribution Donut</h2>
          <p className="mb-2 text-[11px] ci-muted">Operational tiers separate from binary threshold</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data.risk_distribution} dataKey="count" nameKey="band" innerRadius={56} outerRadius={86} paddingAngle={3}>
                  {data.risk_distribution.map((e: { band: string }) => <Cell key={e.band} fill={riskColor(e.band)} />)}
                </Pie>
                <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-4 gap-1 text-center text-[10px] font-mono">
            {data.risk_distribution.map((e: { band: string; count: number }) => (
              <div key={e.band}><span style={{ color: riskColor(e.band) }}>●</span> {e.band}: {e.count}</div>
            ))}
          </div>
        </div>

        <div className="ci-card p-5 lg:col-span-2">
          <h2 className="text-sm font-semibold">Churn Probability Histogram</h2>
          <p className="mb-2 text-[11px] ci-muted">Distribution of predicted churn scores across filtered accounts</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.probability_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="range" stroke="#94A3B8" fontSize={10.5} />
                <YAxis stroke="#94A3B8" fontSize={11} />
                <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                <Bar dataKey="count" fill="#6366F1" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Contract / Plan / Tenure Risk Row */}
      <div className="grid gap-6 lg:grid-cols-3">
        {[
          { title: datasetId === "ibm_telco" ? "Contract-Wise Avg Churn Risk" : "Intl Plan Avg Churn Risk", data: data.contract_risk, color: "#8B5CF6" },
          { title: datasetId === "ibm_telco" ? "Internet Subscription Risk" : "Service Calls Cohort Risk", data: data.plan_risk, color: "#22D3EE" },
          { title: datasetId === "ibm_telco" ? "Tenure Cohort Risk" : "Account Length Cohort Risk", data: data.tenure_risk, color: "#F59E0B" },
        ].map((chart) => (
          <div key={chart.title} className="ci-card p-5">
            <h3 className="mb-3 text-sm font-semibold">{chart.title}</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart.data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="group" stroke="#94A3B8" fontSize={10} />
                  <YAxis stroke="#94A3B8" fontSize={10} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                  <Tooltip formatter={(v: number) => fmtPct(v)} contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                  <Bar dataKey="avg_prob" fill={chart.color} radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>

      {/* Top Factors + Segments + Model Overview */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="ci-card p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">Top Aggregated Churn-Associated Factors</h2>
            <Link to="/explain" className="text-xs text-[#22D3EE] hover:underline">Explore XAI →</Link>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.top_factors} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis type="number" stroke="#94A3B8" fontSize={10.5} />
                <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10.5} width={145} />
                <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                <Bar dataKey="mean_abs_shap" fill="#22D3EE" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="ci-card p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">Model Performance Snapshot</h2>
            <Link to="/models/comparison" className="text-xs text-[#A5B4FC] hover:underline">Full Comparison →</Link>
          </div>
          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-[#111827]">
                <tr className="border-b border-[var(--border-subtle)] ci-muted">
                  <th className="py-2 pr-2">Model</th>
                  <th className="py-2 px-1.5 text-right">Acc</th>
                  <th className="py-2 px-1.5 text-right">Rec</th>
                  <th className="py-2 px-1.5 text-right">F1</th>
                  <th className="py-2 pl-1.5 text-right">ROC</th>
                </tr>
              </thead>
              <tbody>
                {data.model_overview.map((m: { model_key: string; name: string; accuracy: number; recall: number; f1_score: number; roc_auc: number; is_selected: boolean }) => (
                  <tr key={m.model_key} className="border-b border-[var(--border-subtle)]/40">
                    <td className="py-2 pr-2 font-medium">{m.name} {m.is_selected && <span className="ml-1 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] font-semibold text-emerald-400">Active</span>}</td>
                    <td className="py-2 px-1.5 text-right font-mono">{fmtPct(m.accuracy)}</td>
                    <td className="py-2 px-1.5 text-right font-mono">{fmtPct(m.recall)}</td>
                    <td className="py-2 px-1.5 text-right font-mono text-[#22D3EE]">{fmtPct(m.f1_score)}</td>
                    <td className="py-2 pl-1.5 text-right font-mono">{m.roc_auc.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Priority Customers + Recent Activity */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="ci-card p-5 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">Priority High-Risk Customers</h2>
            <Link to="/customers/high-risk" className="text-xs text-[#22D3EE] hover:underline">All High-Risk →</Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] ci-muted">
                  <th className="py-2 pr-3">Customer ID</th>
                  <th className="py-2 px-2">Segment</th>
                  <th className="py-2 px-2 text-right">Churn Prob</th>
                  <th className="py-2 px-2">Risk</th>
                  <th className="py-2 pl-2 text-right">Profile</th>
                </tr>
              </thead>
              <tbody>
                {data.priority_customers.map((c: { id: number; customer_code: string; segment_label: string; churn_probability: number; risk_band: string }) => (
                  <tr key={c.id} className="border-b border-[var(--border-subtle)]/40 hover:bg-white/[0.02]">
                    <td className="py-2 pr-3 font-mono font-semibold">{c.customer_code}</td>
                    <td className="py-2 px-2 ci-muted">{c.segment_label}</td>
                    <td className="py-2 px-2 text-right font-mono font-semibold text-red-400">{fmtPct(c.churn_probability)}</td>
                    <td className="py-2 px-2"><RiskBadge band={c.risk_band} /></td>
                    <td className="py-2 pl-2 text-right">
                      <Link to={`/customers/${c.customer_code}`} className="inline-flex items-center gap-1 text-[#A5B4FC] hover:underline">Inspect <ArrowUpRight className="h-3 w-3" /></Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="ci-card p-5">
          <h2 className="mb-3 text-sm font-semibold">Recent Predictions</h2>
          <div className="space-y-2.5">
            {data.recent_activity.length === 0 ? (
              <p className="text-xs ci-muted">No interactive predictions recorded yet.</p>
            ) : (
              data.recent_activity.map((r: { id: number; customer_code: string; prediction_type: string; churn_probability: number; risk_band: string; created_at: string }) => (
                <div key={r.id} className="flex items-center justify-between text-xs border-b border-[var(--border-subtle)]/40 pb-2">
                  <div>
                    <div className="font-mono font-medium">{r.customer_code}</div>
                    <div className="text-[10px] ci-muted">{r.prediction_type} · {fmtDate(r.created_at)}</div>
                  </div>
                  <RiskBadge band={r.risk_band} />
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
