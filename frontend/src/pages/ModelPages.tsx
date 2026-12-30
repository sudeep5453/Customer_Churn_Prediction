import React from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CheckCircle2, Download, RotateCcw, Trophy } from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/hooks/useAuth";
import { useDataset } from "@/hooks/useDataset";
import { api, API_BASE_URL, getErrorMessage, mediaUrl } from "@/services/api";
import { ErrorState, KpiCard, PageHeader, SkeletonCard } from "@/components/ui/Primitives";
import { downloadBlobUrl, fmtPct } from "@/utils/format";

export const ModelPerformancePage: React.FC = () => {
  const { datasetId } = useDataset();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ["model-metrics-v2", datasetId],
    queryFn: async () => (await api.get(`/models/metrics?dataset_id=${datasetId}`)).data,
  });

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !data) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;
  if (!data.model_trained) return <div className="ci-card p-10 text-center">Model not trained yet for {datasetId}.</div>;

  const selKey = data.selected_model_key;
  const sel = data.models[selKey];
  const tm = sel.test_metrics;
  const vm = sel.validation_metrics;
  const trm = sel.train_metrics;
  const cm = tm.confusion_matrix;
  const prev = data.previous_comparison;

  const trainVsValData = [
    { metric: "Accuracy", Train: trm.accuracy, Validation: vm.accuracy, Test: tm.accuracy },
    { metric: "Precision", Train: trm.precision, Validation: vm.precision, Test: tm.precision },
    { metric: "Recall", Train: trm.recall, Validation: vm.recall, Test: tm.recall },
    { metric: "F1", Train: trm.f1_score, Validation: vm.f1_score, Test: tm.f1_score },
    { metric: "ROC-AUC", Train: trm.roc_auc, Validation: vm.roc_auc, Test: tm.roc_auc },
    { metric: "PR-AUC", Train: trm.pr_auc, Validation: vm.pr_auc, Test: tm.pr_auc },
  ];

  const radarData = [
    { metric: "Accuracy", score: tm.accuracy },
    { metric: "Precision", score: tm.precision },
    { metric: "Recall", score: tm.recall },
    { metric: "F1", score: tm.f1_score },
    { metric: "ROC-AUC", score: tm.roc_auc },
    { metric: "Specificity", score: tm.specificity },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Advanced Model Performance"
        subtitle={`${sel.display_name} (${sel.calibration_method}) · Evaluated on untouched 30% test split (${data.split.test_rows.toLocaleString()} records).`}
        badge={`v${data.model_version}`}
        actions={
          <>
            <button onClick={() => downloadBlobUrl(`${API_BASE_URL}/reports/pdf?dataset_id=${datasetId}&report_type=evaluation`)} className="ci-btn-primary text-xs"><Download className="h-3.5 w-3.5" /> PDF Report</button>
            <button onClick={() => downloadBlobUrl(`${API_BASE_URL}/reports/export?dataset_id=${datasetId}&report_type=model_comparison&fmt=csv`)} className="ci-btn-secondary text-xs"><Download className="h-3.5 w-3.5" /> CSV Matrix</button>
          </>
        }
      />

      {/* Core Metric KPIs */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
        <KpiCard label="Accuracy" value={fmtPct(tm.accuracy)} sublabel={`Baseline: ${fmtPct(data.majority_class_baseline.accuracy)}`} icon={Trophy} accent="#6366F1" />
        <KpiCard label="Precision / Recall" value={`${fmtPct(tm.precision)} / ${fmtPct(tm.recall)}`} sublabel={`Thr: ${tm.threshold.toFixed(3)}`} icon={CheckCircle2} accent="#22D3EE" />
        <KpiCard label="F1 / Macro F1" value={`${fmtPct(tm.f1_score)}`} sublabel={`Macro: ${fmtPct(tm.macro_f1)} · Wtd: ${fmtPct(tm.weighted_f1)}`} icon={Trophy} accent="#10B981" />
        <KpiCard label="ROC-AUC / PR-AUC" value={`${tm.roc_auc.toFixed(3)}`} sublabel={`PR-AUC: ${tm.pr_auc.toFixed(3)} · Bal Acc: ${fmtPct(tm.balanced_accuracy)}`} icon={CheckCircle2} accent="#8B5CF6" />
        <KpiCard label="Brier / ECE" value={`${tm.brier_score.toFixed(3)}`} sublabel={`ECE: ${(tm.ece ?? 0).toFixed(3)} · LogLoss: ${tm.log_loss.toFixed(3)}`} icon={CheckCircle2} accent="#F59E0B" />
      </div>

      {/* Extended 22-Metric Strip */}
      <div className="ci-card grid gap-3 p-4 text-xs sm:grid-cols-3 lg:grid-cols-6 font-mono">
        <div><span className="ci-muted font-sans block text-[10px] uppercase">Specificity</span>{fmtPct(tm.specificity)}</div>
        <div><span className="ci-muted font-sans block text-[10px] uppercase">MCC / Kappa</span>{tm.mcc.toFixed(3)} / {(tm.cohens_kappa ?? 0).toFixed(3)}</div>
        <div><span className="ci-muted font-sans block text-[10px] uppercase">FPR / FNR</span>{fmtPct(tm.fpr ?? 0)} / {fmtPct(tm.fnr ?? 0)}</div>
        <div><span className="ci-muted font-sans block text-[10px] uppercase">CV F1 (5-fold)</span>{fmtPct(sel.cv_summary.f1_mean)} ± {fmtPct(sel.cv_summary.f1_std)}</div>
        <div><span className="ci-muted font-sans block text-[10px] uppercase">Train Duration</span>{sel.training_duration_s.toFixed(1)} s</div>
        <div><span className="ci-muted font-sans block text-[10px] uppercase">Latency / rec</span>{sel.prediction_latency_ms_per_record} ms</div>
      </div>

      {/* Before vs After Upgrade Comparison */}
      {prev && (
        <div className="ci-card border-[#6366F1]/35 bg-[#6366F1]/5 p-5">
          <h2 className="mb-3 text-sm font-semibold text-[#A5B4FC]">Before vs After Upgrade Comparison (Equivalent 70/30 Test Split)</h2>
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6 font-mono text-xs">
            {[
              ["Accuracy", fmtPct(prev.previous_test_metrics.accuracy), fmtPct(prev.new_test_metrics.accuracy), `${prev.delta_percentage_points.accuracy_pp >= 0 ? "+" : ""}${prev.delta_percentage_points.accuracy_pp} pp`],
              ["Precision", fmtPct(prev.previous_test_metrics.precision), fmtPct(prev.new_test_metrics.precision), `${prev.delta_percentage_points.precision_pp >= 0 ? "+" : ""}${prev.delta_percentage_points.precision_pp} pp`],
              ["Recall", fmtPct(prev.previous_test_metrics.recall), fmtPct(prev.new_test_metrics.recall), `${prev.delta_percentage_points.recall_pp >= 0 ? "+" : ""}${prev.delta_percentage_points.recall_pp} pp`],
              ["F1-Score", fmtPct(prev.previous_test_metrics.f1_score), fmtPct(prev.new_test_metrics.f1_score), `${prev.delta_percentage_points.f1_score_pp >= 0 ? "+" : ""}${prev.delta_percentage_points.f1_score_pp} pp`],
              ["ROC-AUC", prev.previous_test_metrics.roc_auc.toFixed(4), prev.new_test_metrics.roc_auc.toFixed(4), `${prev.delta_percentage_points.roc_auc_delta >= 0 ? "+" : ""}${prev.delta_percentage_points.roc_auc_delta}`],
              ["Brier", prev.previous_test_metrics.brier_score.toFixed(4), prev.new_test_metrics.brier_score.toFixed(4), `${prev.delta_percentage_points.brier_delta >= 0 ? "+" : ""}${prev.delta_percentage_points.brier_delta}`],
            ].map(([lbl, oldV, newV, d]) => (
              <div key={lbl} className="rounded-lg border border-white/10 bg-[#0C1222] p-3">
                <div className="font-sans text-[10px] ci-muted uppercase">{lbl}</div>
                <div className="mt-1 text-[11px] ci-muted">{oldV} → <strong className="text-white">{newV}</strong></div>
                <div className="mt-0.5 text-[#22D3EE]">{d}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Confusion Matrix + Radar + Threshold Sweep */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="ci-card p-5">
          <h2 className="mb-3 text-sm font-semibold">Confusion Matrix (Test Set)</h2>
          <div className="grid grid-cols-2 gap-2.5 text-center font-mono">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4"><div className="text-[10px] ci-muted">TN</div><div className="text-2xl font-bold text-emerald-400">{cm.tn}</div></div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4"><div className="text-[10px] ci-muted">FP</div><div className="text-2xl font-bold text-amber-400">{cm.fp}</div></div>
            <div className="rounded-xl border border-orange-500/30 bg-orange-500/10 p-4"><div className="text-[10px] ci-muted">FN</div><div className="text-2xl font-bold text-orange-400">{cm.fn}</div></div>
            <div className="rounded-xl border border-[#6366F1]/30 bg-[#6366F1]/10 p-4"><div className="text-[10px] ci-muted">TP</div><div className="text-2xl font-bold text-[#A5B4FC]">{cm.tp}</div></div>
          </div>
        </div>

        <div className="ci-card p-5">
          <h2 className="mb-2 text-sm font-semibold">Performance Radar Profile</h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(148,163,184,0.2)" />
                <PolarAngleAxis dataKey="metric" stroke="#94A3B8" fontSize={10.5} />
                <Radar dataKey="score" stroke="#22D3EE" fill="#6366F1" fillOpacity={0.35} />
                <Tooltip formatter={(v: number) => fmtPct(v)} contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="ci-card p-5">
          <h2 className="mb-2 text-sm font-semibold">Train vs Validation vs Test</h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={trainVsValData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="metric" stroke="#94A3B8" fontSize={9.5} />
                <YAxis stroke="#94A3B8" fontSize={10} domain={[0, 1]} />
                <Tooltip formatter={(v: number) => fmtPct(v)} contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Bar dataKey="Train" fill="#6366F1" />
                <Bar dataKey="Validation" fill="#22D3EE" />
                <Bar dataKey="Test" fill="#10B981" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Threshold Sweep Curve */}
      {sel.curves?.threshold_sweep?.length > 0 && (
        <div className="ci-card p-5">
          <h2 className="mb-2 text-sm font-semibold">Decision Threshold Performance Sweep (Test Diagnostics)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sel.curves.threshold_sweep}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="threshold" stroke="#94A3B8" fontSize={11} />
                <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 1]} />
                <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
                <Legend />
                <Line type="monotone" dataKey="precision" stroke="#6366F1" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="recall" stroke="#F59E0B" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="f1_score" stroke="#10B981" dot={false} strokeWidth={2.5} name="F1-Score" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Diagnostic Plots Gallery */}
      <div className="ci-card p-5">
        <h2 className="mb-3 text-sm font-semibold">Evaluation Plots Gallery</h2>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {["roc_curves.png", "pr_curves.png", "confusion_matrix.png", "calibration_curve.png", "learning_curve.png", "feature_importance.png"].map((fn) => (
            <div key={fn} className="overflow-hidden rounded-xl border border-white/10 bg-[#060914] p-2">
              <img src={mediaUrl("evaluation", datasetId, fn)} alt={fn} className="w-full rounded-lg object-contain" loading="lazy" />
              <div className="mt-1 text-center text-[10px] font-mono ci-muted">{fn}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export const ModelComparisonPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { isAdmin } = useAuth();
  const qc = useQueryClient();

  const { data: comp, isLoading, error, refetch } = useQuery({
    queryKey: ["models-comparison-v2", datasetId],
    queryFn: async () => (await api.get(`/models/comparison?dataset_id=${datasetId}`)).data,
  });

  const { data: dbModels } = useQuery({
    queryKey: ["db-models-v2", datasetId],
    queryFn: async () => (await api.get(`/models?dataset_id=${datasetId}`)).data.models || [],
  });

  const activate = async (modelKey: string) => {
    const rec = dbModels?.find((m: { model_key: string; id: number }) => m.model_key === modelKey);
    if (!rec) return toast.error("Model version ID not found");
    try { await api.post(`/models/${rec.id}/activate`); toast.success(`Activated ${modelKey}`); qc.invalidateQueries(); }
    catch (err) { toast.error(getErrorMessage(err)); }
  };

  const rollback = async () => {
    try { await api.post(`/models/${datasetId}/rollback`); toast.success("Rolled back to previous archived model"); qc.invalidateQueries(); }
    catch (err) { toast.error(getErrorMessage(err)); }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !comp) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;
  const ds = comp.datasets[datasetId];
  if (!ds?.model_trained) return <div className="ci-card p-10 text-center">Model not trained yet.</div>;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Comparison Matrix"
        subtitle={ds.selection_rationale}
        badge={`${ds.models.length} trained algorithms`}
        actions={isAdmin ? <button onClick={rollback} className="ci-btn-secondary text-xs"><RotateCcw className="h-3.5 w-3.5" /> Rollback Previous</button> : undefined}
      />

      <div className="ci-card p-5">
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={ds.models}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
              <XAxis dataKey="display_name" stroke="#94A3B8" fontSize={10} angle={-15} textAnchor="end" height={60} />
              <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 1]} />
              <Tooltip contentStyle={{ background: "#0C1222", border: "1px solid #243047", borderRadius: 10 }} />
              <Legend />
              <Bar dataKey="accuracy" name="Accuracy" fill="#6366F1" />
              <Bar dataKey="f1_score" name="F1" fill="#10B981" />
              <Bar dataKey="roc_auc" name="ROC-AUC" fill="#22D3EE" />
              <Bar dataKey="pr_auc" name="PR-AUC" fill="#8B5CF6" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="ci-card p-5 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] ci-muted">
              <th className="py-2 pr-3">Model</th><th className="py-2 px-1.5">Cal.</th><th className="py-2 px-1.5 text-right">Thr</th>
              <th className="py-2 px-1.5 text-right">Acc</th><th className="py-2 px-1.5 text-right">Prec</th><th className="py-2 px-1.5 text-right">Rec</th>
              <th className="py-2 px-1.5 text-right">F1</th><th className="py-2 px-1.5 text-right">ROC</th><th className="py-2 px-1.5 text-right">PR</th>
              <th className="py-2 px-1.5 text-right">Brier</th><th className="py-2 px-1.5 text-right">ECE</th>
              {isAdmin && <th className="py-2 pl-2 text-right">Action</th>}
            </tr>
          </thead>
          <tbody>
            {ds.models.map((m: Record<string, any>) => (
              <tr key={m.model_key} className="border-b border-[var(--border-subtle)]/40">
                <td className="py-2.5 pr-3 font-medium">{m.display_name} {m.is_selected && <span className="ml-1 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-400">Active</span>}</td>
                <td className="py-2.5 px-1.5 font-mono text-[10px] ci-muted">{m.calibration_method}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{m.threshold.toFixed(3)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{fmtPct(m.accuracy)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{fmtPct(m.precision)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{fmtPct(m.recall)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono text-[#10B981] font-semibold">{fmtPct(m.f1_score)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{m.roc_auc.toFixed(3)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{m.pr_auc.toFixed(3)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{m.brier_score.toFixed(3)}</td>
                <td className="py-2.5 px-1.5 text-right font-mono">{(m.ece ?? 0).toFixed(3)}</td>
                {isAdmin && (
                  <td className="py-2.5 pl-2 text-right">
                    {!m.is_selected && <button onClick={() => activate(m.model_key)} className="ci-btn-secondary py-1 px-2 text-[10px]">Activate</button>}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
