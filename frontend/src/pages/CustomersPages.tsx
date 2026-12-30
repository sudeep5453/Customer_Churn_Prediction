import React, { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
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
import { ArrowLeft, Brain, Lightbulb, MessageSquarePlus, Search, Sliders } from "lucide-react";
import { toast } from "sonner";
import { useDataset } from "@/hooks/useDataset";
import { api, getErrorMessage } from "@/services/api";
import { ErrorState, PageHeader, RiskBadge, SkeletonCard } from "@/components/ui/Primitives";
import { fmtCurrency, fmtDate, fmtPct } from "@/utils/format";

export const CustomerManagementPage: React.FC = () => {
  const { datasetId } = useDataset();
  const [search, setSearch] = useState("");
  const [riskBand, setRiskBand] = useState("");
  const [sortBy, setSortBy] = useState("risk_desc");
  const [page, setPage] = useState(1);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["customers", datasetId, search, riskBand, sortBy, page],
    queryFn: async () => {
      const params = new URLSearchParams({
        dataset_id: datasetId,
        sort_by: sortBy,
        page: String(page),
        page_size: "20",
      });
      if (search.trim()) params.set("search", search.trim());
      if (riskBand) params.set("risk_band", riskBand);
      return (await api.get(`/customers?${params.toString()}`)).data;
    },
  });

  const totalPages = Math.max(1, Math.ceil((data?.total || 0) / 20));

  return (
    <div className="space-y-6">
      <PageHeader
        title="Customer Management"
        subtitle="Search, filter, and inspect scored customer records with direct drill-downs into risk profiles and retention actions."
        badge={`${(data?.total || 0).toLocaleString()} records`}
      />

      <div className="ci-card p-5">
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              value={search}
              onChange={(e) => { setSearch(e.target.value); setPage(1); }}
              placeholder="Search by customer ID..."
              className="ci-input py-2 pl-9 text-xs"
            />
          </div>
          <select value={riskBand} onChange={(e) => { setRiskBand(e.target.value); setPage(1); }} className="ci-input w-40 py-2 text-xs">
            <option value="">All Risk Bands</option>
            <option value="Critical">Critical (≥80%)</option>
            <option value="High">High (60–79%)</option>
            <option value="Moderate">Moderate (30–59%)</option>
            <option value="Low">Low (&lt;30%)</option>
          </select>
          <select value={sortBy} onChange={(e) => { setSortBy(e.target.value); setPage(1); }} className="ci-input w-44 py-2 text-xs">
            <option value="risk_desc">Highest Risk First</option>
            <option value="risk_asc">Lowest Risk First</option>
            <option value="code_asc">Customer ID A–Z</option>
            {datasetId === "ibm_telco" && <option value="charges_desc">Highest Monthly Charge</option>}
          </select>
        </div>

        {isLoading ? (
          <SkeletonCard className="h-80" />
        ) : error ? (
          <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] ci-muted">
                    <th className="py-2 pr-3">Customer ID</th>
                    <th className="py-2 px-2">Segment</th>
                    <th className="py-2 px-2 text-right">Churn Prob</th>
                    <th className="py-2 px-2">Risk Band</th>
                    {datasetId === "ibm_telco" && <th className="py-2 px-2 text-right">Monthly Charges</th>}
                    <th className="py-2 px-2 text-center">Observed Label</th>
                    <th className="py-2 pl-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((c: { id: number; customer_code: string; segment_label: string; churn_probability: number; risk_band: string; monthly_charges?: number; actual_churn?: number }) => (
                    <tr key={c.id} className="border-b border-[var(--border-subtle)]/50 hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-3 font-mono font-semibold">{c.customer_code}</td>
                      <td className="py-2.5 px-2 ci-muted">{c.segment_label}</td>
                      <td className="py-2.5 px-2 text-right font-mono font-semibold">{fmtPct(c.churn_probability)}</td>
                      <td className="py-2.5 px-2"><RiskBadge band={c.risk_band} /></td>
                      {datasetId === "ibm_telco" && (
                        <td className="py-2.5 px-2 text-right font-mono">{fmtCurrency(c.monthly_charges)}</td>
                      )}
                      <td className="py-2.5 px-2 text-center">
                        <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${c.actual_churn === 1 ? "bg-red-500/15 text-red-400" : "bg-emerald-500/15 text-emerald-400"}`}>
                          {c.actual_churn === 1 ? "Churned" : "Retained"}
                        </span>
                      </td>
                      <td className="py-2.5 pl-2 text-right">
                        <Link to={`/customers/${c.customer_code}`} className="text-[#60A5FA] hover:underline font-medium">
                          View Profile
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-center justify-between text-xs ci-muted">
              <span>Page {page} of {totalPages} · {data.total.toLocaleString()} total</span>
              <div className="flex gap-2">
                <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="ci-btn-secondary py-1 px-3 text-xs">Prev</button>
                <button disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} className="ci-btn-secondary py-1 px-3 text-xs">Next</button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export const CustomerRiskProfilePage: React.FC = () => {
  const { customerId } = useParams<{ customerId: string }>();
  const { datasetId } = useDataset();
  const navigate = useNavigate();
  const [note, setNote] = useState("");
  const [shapData, setShapData] = useState<{ output_space: string; human_explanation: string; top_factors: Array<{ feature: string; label: string; shap_value: number }> } | null>(null);
  const [loadingShap, setLoadingShap] = useState(false);

  const { data: customer, isLoading, error, refetch } = useQuery({
    queryKey: ["customer-detail", customerId, datasetId],
    queryFn: async () => (await api.get(`/customers/${customerId}?dataset_id=${datasetId}`)).data,
  });

  const { data: recsData } = useQuery({
    queryKey: ["customer-recs", customerId, datasetId],
    queryFn: async () => (await api.get(`/recommendations/${customerId}?dataset_id=${datasetId}`)).data,
    enabled: !!customer,
  });

  const loadShap = async () => {
    setLoadingShap(true);
    try {
      const res = await api.post("/explain/shap", { dataset_id: customer.dataset_id, customer_id: customer.customer_code });
      setShapData(res.data);
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setLoadingShap(false);
    }
  };

  const addNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!note.trim()) return;
    try {
      await api.post(`/customers/${customer.id}/notes?dataset_id=${customer.dataset_id}`, { note });
      setNote("");
      refetch();
      toast.success("Customer note saved");
    } catch (err) {
      toast.error(getErrorMessage(err));
    }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !customer) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <button onClick={() => navigate(-1)} className="ci-btn-secondary py-1.5 px-3 text-xs">
          <ArrowLeft className="h-3.5 w-3.5" /> Back
        </button>
      </div>

      <PageHeader
        title={`Customer ${customer.customer_code}`}
        subtitle={`Segment: ${customer.segment_label} · Dataset: ${customer.dataset_id}`}
        actions={
          <>
            <button onClick={loadShap} disabled={loadingShap} className="ci-btn-secondary text-xs">
              <Brain className="h-3.5 w-3.5 text-[#06B6D4]" /> {loadingShap ? "Explaining..." : "Compute SHAP"}
            </button>
            <Link to={`/simulate?customer=${customer.customer_code}`} className="ci-btn-primary text-xs">
              <Sliders className="h-3.5 w-3.5" /> What-If Simulator
            </Link>
          </>
        }
      />

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="ci-card-glass p-6">
          <div className="text-xs uppercase ci-muted">Churn Probability</div>
          <div className="mt-2 flex items-center gap-3">
            <span className="text-4xl font-extrabold font-mono">{fmtPct(customer.churn_probability)}</span>
            <RiskBadge band={customer.risk_band} />
          </div>
          {customer.monthly_charges !== null && (
            <div className="mt-3 text-xs ci-muted">
              Monthly charges: <span className="font-mono font-semibold text-white">{fmtCurrency(customer.monthly_charges)}</span>
            </div>
          )}
          <div className="mt-4 border-t border-white/10 pt-3 text-xs ci-muted">
            Observed historical outcome:{" "}
            <strong className={customer.actual_churn === 1 ? "text-red-400" : "text-emerald-400"}>
              {customer.actual_churn === 1 ? "Churned" : "Retained"}
            </strong>
          </div>
        </div>

        <div className="ci-card p-6 lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold">Observed Customer Attributes</h2>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {Object.entries(customer.features || {}).map(([k, v]) => (
              <div key={k} className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider ci-muted">{k.replace(/_/g, " ")}</div>
                <div className="truncate font-mono text-xs font-medium">{String(v ?? "—")}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {shapData && (
        <div className="ci-card p-6">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-base font-semibold">SHAP Local Feature Contributions</h2>
            <span className="text-xs font-mono text-[#06B6D4]">{shapData.output_space}</span>
          </div>
          <p className="mb-4 text-xs ci-muted">{shapData.human_explanation}</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapData.top_factors.slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={10.5} width={150} />
                <Tooltip contentStyle={{ background: "#0F172A", border: "1px solid rgba(148,163,184,0.2)", borderRadius: 10 }} />
                <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                  {shapData.top_factors.slice(0, 10).map((f) => (
                    <Cell key={f.feature} fill={f.shap_value >= 0 ? "#EF4444" : "#10B981"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="ci-card p-6">
          <div className="mb-3 flex items-center gap-2">
            <Lightbulb className="h-4 w-4 text-amber-400" />
            <h2 className="text-base font-semibold">Retention Recommendations</h2>
          </div>
          <div className="space-y-3">
            {(recsData?.recommendations || []).map((r: { title: string; priority: string; rationale: string; action_steps: string[] }, idx: number) => (
              <div key={idx} className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold">{r.title}</span>
                  <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-400">{r.priority}</span>
                </div>
                <p className="mt-1 text-xs ci-muted">{r.rationale}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="ci-card p-6">
          <div className="mb-3 flex items-center gap-2">
            <MessageSquarePlus className="h-4 w-4 text-[#3B82F6]" />
            <h2 className="text-base font-semibold">Analyst Notes</h2>
          </div>
          <form onSubmit={addNote} className="mb-4 flex gap-2">
            <input
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Add follow-up note (requires sign-in)..."
              className="ci-input py-2 text-xs"
            />
            <button type="submit" className="ci-btn-primary py-2 text-xs">Save</button>
          </form>
          <div className="space-y-2.5">
            {(customer.notes || []).length === 0 ? (
              <p className="text-xs ci-muted">No analyst notes recorded yet.</p>
            ) : (
              customer.notes.map((n: { id: number; author_email: string; note: string; created_at: string }) => (
                <div key={n.id} className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3 text-xs">
                  <p>{n.note}</p>
                  <div className="mt-1 text-[10px] ci-muted">{n.author_email} · {fmtDate(n.created_at)}</div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
