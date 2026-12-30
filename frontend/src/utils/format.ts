export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export function fmtNum(val: number | null | undefined, digits = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(val);
}

export function fmtCurrency(val: number | null | undefined, currency = "USD", digits = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  try {
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency,
      maximumFractionDigits: digits,
      minimumFractionDigits: digits,
    }).format(val);
  } catch {
    return `${currency} ${fmtNum(val, digits)}`;
  }
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function riskColor(band: string | null | undefined): string {
  switch ((band || "").toLowerCase()) {
    case "critical": return "#EF4444";
    case "high": return "#F97316";
    case "moderate": return "#F59E0B";
    case "low": return "#10B981";
    default: return "#94A3B8";
  }
}

export function riskBadgeClass(band: string | null | undefined): string {
  switch ((band || "").toLowerCase()) {
    case "critical": return "bg-red-500/15 text-red-400 border-red-500/35";
    case "high": return "bg-orange-500/15 text-orange-400 border-orange-500/35";
    case "moderate": return "bg-amber-500/15 text-amber-400 border-amber-500/35";
    case "low": return "bg-emerald-500/15 text-emerald-400 border-emerald-500/35";
    default: return "bg-slate-500/15 text-slate-400 border-slate-500/30";
  }
}

export function downloadBlobUrl(url: string, filename?: string): void {
  const a = document.createElement("a");
  a.href = url;
  if (filename) a.download = filename;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

export function downloadJson(data: unknown, filename: string): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  downloadBlobUrl(url, filename);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
