import React, { useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Search, UploadCloud } from "lucide-react";
import { toast } from "sonner";
import { useDataset } from "@/hooks/useDataset";
import { api, API_BASE_URL, getErrorMessage } from "@/services/api";
import { PageHeader, RiskBadge } from "@/components/ui/Primitives";
import { downloadBlobUrl, fmtCurrency, fmtDate, fmtPct } from "@/utils/format";

export const BatchPredictionPage: React.FC = () => {
  const { datasetId } = useDataset();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewHeaders, setPreviewHeaders] = useState<string[]>([]);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [batchRes, setBatchRes] = useState<Record<string, any> | null>(null);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("ALL");
  const [page, setPage] = useState(1);
  const pageSize = 15;

  const { data: history, refetch: refetchHistory } = useQuery({
    queryKey: ["batch-history"],
    queryFn: async () => (await api.get("/predict/batch/history")).data,
  });

  const inspectFile = async (f: File) => {
    setFile(f); setBatchRes(null);
    if (f.name.toLowerCase().endsWith(".csv")) {
      const text = await f.slice(0, 4096).text();
      setPreviewHeaders((text.split(/\r?\n/)[0] || "").split(",").map((h) => h.replace(/"/g, "").trim()).filter(Boolean));
    } else {
      setPreviewHeaders([]);
    }
  };

  const handleSubmit = async () => {
    if (!file) return toast.error("Select a CSV or XLSX file first");
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("dataset_id", datasetId);
      const res = await api.post("/predict/batch", fd, { headers: { "Content-Type": "multipart/form-data" } });
      setBatchRes(res.data); setPage(1); refetchHistory();
      toast.success(`Processed ${res.data.summary.total_records} valid rows across ${res.data.summary.chunks_processed} chunks`);
    } catch (err) { toast.error(getErrorMessage(err)); }
    finally { setUploading(false); }
  };

  const filtered = useMemo(() => {
    if (!batchRes?.results) return [];
    return batchRes.results.filter((row: any) => {
      if (riskFilter !== "ALL" && String(row.risk_band || "") !== riskFilter) return false;
      if (search && !String(row.customer_id || "").toLowerCase().includes(search.toLowerCase())) return false;
      return true;
    });
  }, [batchRes, search, riskFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const slice = filtered.slice((page - 1) * pageSize, page * pageSize);
  const apiOrigin = API_BASE_URL.replace(/\/api$/, "");

  return (
    <div className="space-y-6">
      <PageHeader
        title="Batch Customer Prediction"
        subtitle="Drag-and-drop CSV/XLSX inference in 500-row chunks with partial-failure validation, incomplete final chunk handling, and 7 specialized export reports."
        actions={<button onClick={() => downloadBlobUrl(`${API_BASE_URL}/datasets/${datasetId}/template`)} className="ci-btn-secondary text-xs"><Download className="h-3.5 w-3.5" /> CSV Template</button>}
      />

      <div
        onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => { e.preventDefault(); setDragActive(false); const f = e.dataTransfer.files?.[0]; if (f) inspectFile(f); }}
        className={`ci-card flex flex-col items-center justify-center border-2 border-dashed p-10 text-center transition ${dragActive ? "border-[#6366F1] bg-[#6366F1]/10" : "border-[var(--border-subtle)]"}`}
      >
        <UploadCloud className="h-10 w-10 text-[#22D3EE]" />
        <p className="mt-3 text-sm font-semibold">{file ? file.name : "Drag & drop CSV or XLSX customer file"}</p>
        <p className="mt-1 text-xs ci-muted">Dataset mode: <span className="font-mono text-[#A5B4FC]">{datasetId}</span> · Chunk size: 500 rows · Invalid rows isolated automatically</p>
        <input ref={inputRef} type="file" accept=".csv,.xlsx" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) inspectFile(f); }} />
        <div className="mt-4 flex flex-wrap gap-3">
          <button type="button" onClick={() => inputRef.current?.click()} className="ci-btn-secondary text-xs">Choose File</button>
          <button type="button" disabled={!file || uploading} onClick={handleSubmit} className="ci-btn-primary text-xs">{uploading ? "Processing Chunks..." : "Run Batch Inference"}</button>
        </div>
        {previewHeaders.length > 0 && (
          <div className="mt-4 flex max-w-3xl flex-wrap justify-center gap-1.5">
            {previewHeaders.map((h) => <span key={h} className="rounded-lg border border-white/10 bg-white/5 px-2 py-0.5 font-mono text-[10px]">{h}</span>)}
          </div>
        )}
      </div>

      {batchRes && (
        <div className="space-y-5">
          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5 font-mono">
            <div className="ci-card p-4"><div className="font-sans text-[10px] uppercase ci-muted">Uploaded / Scored</div><div className="mt-1 text-xl font-bold">{batchRes.total_uploaded_rows} / {batchRes.summary.total_records}</div><div className="text-[10px] text-amber-400">{batchRes.invalid_rows_skipped} failed isolated</div></div>
            <div className="ci-card p-4"><div className="font-sans text-[10px] uppercase ci-muted">Chunks Processed</div><div className="mt-1 text-xl font-bold text-[#22D3EE]">{batchRes.summary.chunks_processed}</div><div className="text-[10px] ci-muted">Last chunk: {batchRes.summary.last_chunk_size} rows</div></div>
            <div className="ci-card p-4"><div className="font-sans text-[10px] uppercase ci-muted">Predicted Churners</div><div className="mt-1 text-xl font-bold text-red-400">{batchRes.summary.predicted_churners}</div><div className="text-[10px] ci-muted">Avg prob: {fmtPct(batchRes.summary.avg_churn_probability)}</div></div>
            <div className="ci-card p-4"><div className="font-sans text-[10px] uppercase ci-muted">Processing Time</div><div className="mt-1 text-xl font-bold">{batchRes.summary.inference_total_ms} ms</div><div className="text-[10px] ci-muted">Model: {batchRes.summary.model_key}</div></div>
            <div className="ci-card p-4"><div className="font-sans text-[10px] uppercase ci-muted">Monthly Exposure</div><div className="mt-1 text-xl font-bold text-[#A5B4FC]">{batchRes.summary.has_monthly_charges ? fmtCurrency(batchRes.summary.estimated_monthly_revenue_exposure) : "N/A"}</div><div className="text-[9.5px] font-sans ci-muted">Unlabeled: no accuracy computed</div></div>
          </div>

          {/* 7 Specialized Export Buttons */}
          <div className="ci-card p-4 flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold mr-2">Exports:</span>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.all_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs"><Download className="h-3 w-3" /> All Predictions</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.high_risk_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs text-orange-400">High-Risk</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.critical_risk_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs text-red-400">Critical-Risk</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.failed_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs text-amber-400">Failed ({batchRes.invalid_rows_skipped})</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.recommendations_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs text-[#22D3EE]">Recommendations</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.revenue_csv}`)} className="ci-btn-secondary py-1.5 px-2.5 text-xs">Revenue CSV</button>
            <button onClick={() => downloadBlobUrl(`${apiOrigin}${batchRes.exports.full_xlsx}`)} className="ci-btn-primary py-1.5 px-3 text-xs"><FileSpreadsheet className="h-3.5 w-3.5" /> Full Excel</button>
          </div>

          <div className="ci-card p-5">
            <div className="mb-3 flex flex-wrap gap-2">
              <div className="relative"><Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" /><input value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} placeholder="Search customer..." className="ci-input py-1.5 pl-8 text-xs w-48" /></div>
              <select value={riskFilter} onChange={(e) => { setRiskFilter(e.target.value); setPage(1); }} className="ci-input py-1.5 text-xs w-36"><option value="ALL">All Risks</option><option>Critical</option><option>High</option><option>Moderate</option><option>Low</option></select>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-3">Customer ID</th><th className="py-2 px-2 text-right">Churn Prob</th><th className="py-2 px-2 text-right">Retain Prob</th><th className="py-2 px-2">Label</th><th className="py-2 pl-2">Risk</th></tr></thead>
                <tbody>{slice.map((r: any, i: number) => <tr key={i} className="border-b border-[var(--border-subtle)]/40"><td className="py-2 pr-3 font-mono font-semibold">{String(r.customer_id)}</td><td className="py-2 px-2 text-right font-mono">{fmtPct(Number(r.churn_probability))}</td><td className="py-2 px-2 text-right font-mono text-emerald-400">{fmtPct(Number(r.retention_probability))}</td><td className="py-2 px-2">{String(r.predicted_label)}</td><td className="py-2 pl-2"><RiskBadge band={String(r.risk_band)} /></td></tr>)}</tbody>
              </table>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs ci-muted">
              <span>{slice.length} of {filtered.length} preview rows</span>
              <div className="flex items-center gap-2"><button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="ci-btn-secondary py-1 px-2.5 text-xs">Prev</button><span className="font-mono">{page}/{totalPages}</span><button disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} className="ci-btn-secondary py-1 px-2.5 text-xs">Next</button></div>
            </div>
          </div>
        </div>
      )}

      {(history?.jobs || []).length > 0 && (
        <div className="ci-card p-5 overflow-x-auto">
          <h2 className="mb-3 text-sm font-semibold">Recent Batch Job History</h2>
          <table className="w-full text-left text-xs">
            <thead><tr className="border-b border-[var(--border-subtle)] ci-muted"><th className="py-2 pr-2">Job ID</th><th className="py-2 px-2">File</th><th className="py-2 px-2 text-right">Rows</th><th className="py-2 px-2 text-right">Chunks</th><th className="py-2 px-2 text-right">Time (ms)</th><th className="py-2 pl-2">Status</th></tr></thead>
            <tbody>{history.jobs.slice(0, 8).map((j: any) => <tr key={j.batch_job_id} className="border-b border-[var(--border-subtle)]/40"><td className="py-2 pr-2 font-mono">{j.batch_job_id}</td><td className="py-2 px-2">{j.filename}</td><td className="py-2 px-2 text-right font-mono">{j.processed_records}/{j.total_records}</td><td className="py-2 px-2 text-right font-mono">{j.chunks_processed}</td><td className="py-2 px-2 text-right font-mono">{j.processing_ms}</td><td className="py-2 pl-2 text-[10px] uppercase text-[#22D3EE]">{j.status}</td></tr>)}</tbody>
          </table>
        </div>
      )}
    </div>
  );
};
