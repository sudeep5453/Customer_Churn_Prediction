import React, { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Cpu, Database, Download, Play, Square } from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/hooks/useAuth";
import { useDataset } from "@/hooks/useDataset";
import { api, API_BASE_URL, getErrorMessage, mediaUrl } from "@/services/api";
import { ErrorState, PageHeader, SkeletonCard } from "@/components/ui/Primitives";
import { downloadBlobUrl, fmtDate, fmtPct } from "@/utils/format";

export const DatasetManagementPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { isAdmin } = useAuth();
  const qc = useQueryClient();
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadName, setUploadName] = useState("");

  const { data: listData } = useQuery({
    queryKey: ["datasets"],
    queryFn: async () => (await api.get("/datasets")).data,
  });

  const { data: stats, isLoading, error, refetch } = useQuery({
    queryKey: ["dataset-stats", datasetId],
    queryFn: async () => (await api.get(`/datasets/${datasetId}/statistics`)).data,
  });

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile || !uploadName.trim()) return;
    try {
      const fd = new FormData();
      fd.append("file", uploadFile);
      fd.append("dataset_name", uploadName.trim());
      await api.post("/datasets/upload", fd);
      toast.success("Custom dataset uploaded and versioned");
      setUploadFile(null);
      setUploadName("");
      qc.invalidateQueries({ queryKey: ["datasets"] });
    } catch (err) {
      toast.error(getErrorMessage(err));
    }
  };

  if (isLoading) return <SkeletonCard className="h-96" />;
  if (error || !stats) return <ErrorState message={getErrorMessage(error)} onRetry={() => refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Dataset Management & EDA"
        subtitle="Verified provenance, SHA-256 checksums, quality validation, and exploratory visualizations."
        actions={
          <button
            onClick={() => downloadBlobUrl(`${API_BASE_URL}/datasets/${datasetId}/template`)}
            className="ci-btn-secondary text-xs"
          >
            <Download className="h-3.5 w-3.5" /> CSV Template
          </button>
        }
      />

      <div className="grid gap-4 md:grid-cols-2">
        {(listData?.datasets || []).map((d: Record<string, any>) => (
          <div key={d.id} className="ci-card p-5">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <Database className="h-5 w-5 text-[#06B6D4]" />
                <div>
                  <div className="text-sm font-semibold">{d.display_name}</div>
                  <div className="text-[11px] ci-muted">{d.source_name}</div>
                </div>
              </div>
              <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${d.model_trained ? "bg-emerald-500/15 text-emerald-400" : "bg-amber-500/15 text-amber-400"}`}>
                {d.model_trained ? "Model Ready" : "Not Trained"}
              </span>
            </div>
            {d.latest_version && (
              <div className="mt-3 grid grid-cols-3 gap-2 font-mono text-xs">
                <div><span className="text-[10px] ci-muted block">Rows</span>{d.latest_version.row_count.toLocaleString()}</div>
                <div><span className="text-[10px] ci-muted block">Cols</span>{d.latest_version.column_count}</div>
                <div><span className="text-[10px] ci-muted block">Churn Rate</span>{d.latest_version.churn_rate !== null ? fmtPct(d.latest_version.churn_rate) : "—"}</div>
              </div>
            )}
            {d.latest_version?.sha256 && (
              <div className="mt-2 truncate font-mono text-[10px] ci-muted">SHA-256: {d.latest_version.sha256}</div>
            )}
          </div>
        ))}
      </div>

      {/* Dataset Quality Dashboard */}
      {stats.quality && (
        <div className="ci-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold">Dataset Quality Dashboard — {datasetId}</h2>
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-mono text-emerald-400">
              Completeness: {stats.quality.completeness_pct}%
            </span>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5 font-mono text-xs">
            <div className="rounded-xl bg-[var(--bg-elevated)] p-3"><span className="ci-muted font-sans block text-[10px] uppercase">Records</span><div className="mt-1 text-lg font-bold">{stats.quality.row_count.toLocaleString()}</div></div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-3"><span className="ci-muted font-sans block text-[10px] uppercase">Features</span><div className="mt-1 text-lg font-bold">{stats.quality.column_count}</div></div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-3"><span className="ci-muted font-sans block text-[10px] uppercase">Missing %</span><div className="mt-1 text-lg font-bold text-amber-400">{stats.quality.missing_pct}%</div></div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-3"><span className="ci-muted font-sans block text-[10px] uppercase">Duplicates</span><div className="mt-1 text-lg font-bold">{stats.quality.duplicate_rows}</div></div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-3"><span className="ci-muted font-sans block text-[10px] uppercase">Churn Rate</span><div className="mt-1 text-lg font-bold text-[#22D3EE]">{stats.quality.churn_rate !== null ? fmtPct(stats.quality.churn_rate) : "—"}</div></div>
          </div>
          {stats.preprocessing_operations && (
            <div className="text-xs ci-muted">
              <strong className="text-white">Preprocessing pipeline steps:</strong> {stats.preprocessing_operations.join(" · ")}
            </div>
          )}
        </div>
      )}

      {/* EDA Plots Gallery */}
      {stats.eda?.plots && (
        <div className="ci-card p-5">
          <h2 className="mb-3 text-base font-semibold">Exploratory Data Analysis Plots — {stats.eda.display_name}</h2>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {stats.eda.plots.map((fn: string) => (
              <div key={fn} className="overflow-hidden rounded-xl border border-white/10 bg-[#0B1120] p-2">
                <img src={mediaUrl("eda", datasetId, fn)} alt={fn} className="w-full rounded-lg object-contain" loading="lazy" />
                <div className="mt-1.5 text-center text-[11px] font-mono ci-muted">{fn}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {isAdmin && (
        <form onSubmit={handleUpload} className="ci-card p-5">
          <h2 className="mb-3 text-sm font-semibold">Upload Labeled Dataset (Admin Only)</h2>
          <div className="flex flex-wrap gap-3">
            <input value={uploadName} onChange={(e) => setUploadName(e.target.value)} required placeholder="Dataset name..." className="ci-input max-w-xs text-xs" />
            <input type="file" accept=".csv,.xlsx" required onChange={(e) => setUploadFile(e.target.files?.[0] || null)} className="text-xs" />
            <button type="submit" className="ci-btn-primary text-xs">Upload &amp; Register</button>
          </div>
        </form>
      )}
    </div>
  );
};

export const TrainingCenterPage: React.FC = () => {
  const { datasetId } = useDataset();
  const { isAdmin } = useAuth();
  const qc = useQueryClient();

  const [mode, setMode] = useState<"fast" | "standard" | "extended">("fast");
  const [imbalance, setImbalance] = useState<"class_weight" | "random_oversample">("class_weight");
  const [selectedModels, setSelectedModels] = useState<string[]>([
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost_baseline",
    "xgboost_tuned",
  ]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  const { data: jobsData, refetch: refetchJobs } = useQuery({
    queryKey: ["training-jobs"],
    queryFn: async () => (await api.get("/training/jobs")).data,
    refetchInterval: 4000,
  });

  const { data: activeLogs } = useQuery({
    queryKey: ["training-logs", activeJobId],
    queryFn: async () => (await api.get(`/training/${activeJobId}/logs`)).data,
    enabled: !!activeJobId,
    refetchInterval: 3000,
  });

  useEffect(() => {
    const running = (jobsData?.jobs || []).find((j: { status: string }) => j.status === "running" || j.status === "queued");
    if (running && !activeJobId) setActiveJobId(running.job_id);
  }, [jobsData, activeJobId]);

  const toggleModel = (key: string) => {
    setSelectedModels((prev) => (prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]));
  };

  const startJob = async () => {
    if (selectedModels.length === 0) {
      toast.error("Select at least one algorithm");
      return;
    }
    try {
      const res = await api.post("/training/start", {
        dataset_id: datasetId,
        models: selectedModels,
        mode,
        imbalance_strategy: imbalance,
        cv_splits: 5,
        include_sensitive: false,
        include_engineered: true,
        random_state: 42,
      });
      setActiveJobId(res.data.job_id);
      refetchJobs();
      toast.success(`Background training job ${res.data.job_id} queued`);
    } catch (err) {
      toast.error(getErrorMessage(err));
    }
  };

  const cancelJob = async (jobId: string) => {
    try {
      await api.post(`/training/${jobId}/cancel`);
      toast.info("Cancellation signal sent");
      refetchJobs();
    } catch (err) {
      toast.error(getErrorMessage(err));
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Training Center"
        subtitle="Launch reproducible background training pipelines with Optuna optimization, stratified 5-fold CV, and live log streaming."
        actions={
          isAdmin ? (
            <button
              onClick={() => downloadBlobUrl(`${API_BASE_URL}/models/${datasetId}/download`)}
              className="ci-btn-secondary text-xs"
            >
              <Download className="h-3.5 w-3.5" /> Download Active Artifact
            </button>
          ) : undefined
        }
      />

      <div className="grid gap-6 xl:grid-cols-12">
        <div className="ci-card p-6 xl:col-span-5 space-y-4">
          <h2 className="text-sm font-semibold">Configure Training Run ({datasetId})</h2>
          {!isAdmin && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-300">
              Administrator sign-in is required to start/cancel training jobs.
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs ci-muted">Optimization Mode (Optuna Trials)</label>
            <select value={mode} onChange={(e) => setMode(e.target.value as "fast" | "standard" | "extended")} className="ci-input text-xs">
              <option value="fast">Fast (10 Optuna trials)</option>
              <option value="standard">Standard (30 Optuna trials)</option>
              <option value="extended">Extended (50 Optuna trials)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs ci-muted">Class Imbalance Strategy (Train Folds Only)</label>
            <select value={imbalance} onChange={(e) => setImbalance(e.target.value as "class_weight" | "random_oversample")} className="ci-input text-xs">
              <option value="class_weight">Class Weights / scale_pos_weight</option>
              <option value="random_oversample">RandomOverSampler (in-fold only)</option>
            </select>
          </div>

          <div>
            <div className="mb-1.5 text-xs ci-muted">Algorithms</div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              {[
                ["logistic_regression", "Logistic Regression"],
                ["decision_tree", "Decision Tree"],
                ["random_forest", "Random Forest"],
                ["xgboost_baseline", "XGBoost (Paper)"],
                ["xgboost_tuned", "XGBoost (Optuna)"],
                ["lightgbm", "LightGBM"],
                ["catboost", "CatBoost"],
                ["extra_trees", "Extra Trees"],
              ].map(([k, lbl]) => (
                <label key={k} className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-2 cursor-pointer">
                  <input type="checkbox" checked={selectedModels.includes(k)} onChange={() => toggleModel(k)} />
                  <span className="truncate">{lbl}</span>
                </label>
              ))}
            </div>
          </div>

          <button onClick={startJob} disabled={!isAdmin} className="ci-btn-primary w-full text-xs">
            <Play className="h-4 w-4" /> Start Background Training
          </button>
        </div>

        <div className="space-y-5 xl:col-span-7">
          <div className="ci-card p-5">
            <h2 className="mb-3 text-sm font-semibold">Recent Training Jobs</h2>
            {(jobsData?.jobs || []).length === 0 ? (
              <p className="text-xs ci-muted">No background UI jobs run yet. Baseline &amp; tuned models trained via CLI scripts are already active.</p>
            ) : (
              <div className="space-y-3">
                {jobsData.jobs.map((j: Record<string, any>) => (
                  <div
                    key={j.job_id}
                    onClick={() => setActiveJobId(j.job_id)}
                    className={`cursor-pointer rounded-xl border p-3.5 transition ${activeJobId === j.job_id ? "border-[#3B82F6]/60 bg-[#3B82F6]/5" : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]"}`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2 font-mono font-semibold">
                        <Cpu className="h-3.5 w-3.5 text-[#06B6D4]" /> {j.job_id} ({j.dataset_id})
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="uppercase text-[10px] font-semibold text-[#60A5FA]">{j.status}</span>
                        {(j.status === "running" || j.status === "queued") && isAdmin && (
                          <button
                            onClick={(e) => { e.stopPropagation(); cancelJob(j.job_id); }}
                            className="rounded bg-red-500/15 p-1 text-red-400 hover:bg-red-500/25"
                            title="Cancel job"
                          >
                            <Square className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                      <div className="h-full bg-gradient-to-r from-[#3B82F6] to-[#06B6D4] transition-all" style={{ width: `${Math.round((j.progress || 0) * 100)}%` }} />
                    </div>
                    <div className="mt-1.5 flex justify-between text-[11px] ci-muted">
                      <span className="truncate">{j.current_message}</span>
                      <span className="font-mono">{Math.round((j.progress || 0) * 100)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {activeLogs && (
            <div className="ci-card p-5">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider ci-muted">Live Logs · {activeJobId}</h3>
              <div className="max-h-60 overflow-y-auto rounded-xl bg-[#050811] p-3 font-mono text-[11px] leading-relaxed text-slate-300 space-y-1">
                {activeLogs.logs.map((lg: { id: number; level: string; message: string; created_at: string }) => (
                  <div key={lg.id}>
                    <span className="text-slate-500">[{fmtDate(lg.created_at)}]</span>{" "}
                    <span className={lg.level === "ERROR" ? "text-red-400" : lg.level === "WARN" ? "text-amber-400" : "text-[#06B6D4]"}>{lg.level}</span>{" "}
                    {lg.message}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
