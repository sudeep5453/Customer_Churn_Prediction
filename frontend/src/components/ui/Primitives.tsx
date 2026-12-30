import React, { useEffect, useState } from "react";
import { AlertCircle, Inbox, LucideIcon } from "lucide-react";
import { riskBadgeClass } from "@/utils/format";

export const PageHeader: React.FC<{
  title: string;
  subtitle?: string;
  badge?: string;
  actions?: React.ReactNode;
}> = ({ title, subtitle, badge, actions }) => (
  <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
    <div>
      <div className="flex flex-wrap items-center gap-2.5">
        <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h1>
        {badge && (
          <span className="rounded-full border border-[#3B82F6]/30 bg-[#3B82F6]/10 px-2.5 py-0.5 text-xs font-medium text-[#60A5FA]">
            {badge}
          </span>
        )}
      </div>
      {subtitle && <p className="mt-1 text-sm ci-muted max-w-3xl">{subtitle}</p>}
    </div>
    {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
  </div>
);

export const RiskBadge: React.FC<{ band?: string | null; className?: string }> = ({
  band,
  className = "",
}) => (
  <span
    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${riskBadgeClass(band)} ${className}`}
  >
    <span className="h-1.5 w-1.5 rounded-full bg-current" />
    {band || "Unknown"}
  </span>
);

export const AnimatedCounter: React.FC<{
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
}> = ({ value, decimals = 0, prefix = "", suffix = "" }) => {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const start = performance.now();
    const duration = 650;
    let frame = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(value * eased);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);

  const formatted = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(display);

  return (
    <span>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
};

export const KpiCard: React.FC<{
  label: string;
  value: React.ReactNode;
  sublabel?: string;
  icon: LucideIcon;
  accent?: string;
}> = ({ label, value, sublabel, icon: Icon, accent = "#3B82F6" }) => (
  <div className="ci-card-glass relative overflow-hidden p-5 group">
    <div
      className="pointer-events-none absolute -right-6 -top-6 h-24 w-24 rounded-full opacity-15 blur-2xl transition-opacity group-hover:opacity-25"
      style={{ backgroundColor: accent }}
    />
    <div className="flex items-start justify-between">
      <p className="text-xs font-medium uppercase tracking-wider ci-muted">{label}</p>
      <div
        className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10"
        style={{ backgroundColor: `${accent}18`, color: accent }}
      >
        <Icon className="h-4.5 w-4.5" />
      </div>
    </div>
    <div className="mt-3 text-2xl font-bold tracking-tight sm:text-3xl font-mono">{value}</div>
    {sublabel && <p className="mt-1.5 text-xs ci-muted">{sublabel}</p>}
  </div>
);

export const SkeletonCard: React.FC<{ className?: string }> = ({ className = "h-32" }) => (
  <div className={`ci-card animate-pulse bg-slate-800/40 dark:bg-slate-800/40 ${className}`} />
);

export const EmptyState: React.FC<{
  title: string;
  description: string;
  action?: React.ReactNode;
}> = ({ title, description, action }) => (
  <div className="ci-card flex flex-col items-center justify-center p-12 text-center">
    <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#3B82F6]/10 text-[#3B82F6]">
      <Inbox className="h-6 w-6" />
    </div>
    <h3 className="mt-4 text-base font-semibold">{title}</h3>
    <p className="mt-1 max-w-md text-sm ci-muted">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
);

export const ErrorState: React.FC<{ message: string; onRetry?: () => void }> = ({
  message,
  onRetry,
}) => (
  <div className="ci-card border-red-500/30 bg-red-500/5 p-6">
    <div className="flex items-start gap-3">
      <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
      <div className="flex-1">
        <h3 className="text-sm font-semibold text-red-400">Unable to load data</h3>
        <p className="mt-1 text-xs ci-muted">{message}</p>
        {onRetry && (
          <button onClick={onRetry} className="ci-btn-secondary mt-3 py-1.5 text-xs">
            Retry
          </button>
        )}
      </div>
    </div>
  </div>
);

export const DataNetworkBackground: React.FC = () => (
  <svg
    className="pointer-events-none absolute inset-0 h-full w-full opacity-[0.18]"
    viewBox="0 0 1200 700"
    preserveAspectRatio="xMidYMid slice"
    aria-hidden="true"
  >
    <defs>
      <linearGradient id="netLine" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stopColor="#3B82F6" stopOpacity="0.6" />
        <stop offset="50%" stopColor="#8B5CF6" stopOpacity="0.4" />
        <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.6" />
      </linearGradient>
    </defs>
    <g stroke="url(#netLine)" strokeWidth="1" fill="none">
      <path d="M120 140 L310 210 L520 110 L760 220 L980 140 L1100 280" />
      <path d="M80 420 L260 360 L480 490 L700 390 L930 470 L1140 380" />
      <path d="M310 210 L260 360 M520 110 L480 490 M760 220 L700 390 M980 140 L930 470" opacity="0.55" />
      <path d="M120 140 L260 360 M520 110 L700 390 M760 220 L930 470" opacity="0.35" />
    </g>
    {[
      [120, 140, "#3B82F6"],
      [310, 210, "#06B6D4"],
      [520, 110, "#8B5CF6"],
      [760, 220, "#3B82F6"],
      [980, 140, "#06B6D4"],
      [1100, 280, "#8B5CF6"],
      [80, 420, "#06B6D4"],
      [260, 360, "#3B82F6"],
      [480, 490, "#8B5CF6"],
      [700, 390, "#06B6D4"],
      [930, 470, "#3B82F6"],
      [1140, 380, "#8B5CF6"],
    ].map(([cx, cy, fill], idx) => (
      <circle key={idx} cx={cx as number} cy={cy as number} r="4.5" fill={fill as string}>
        <animate attributeName="r" values="3.5;5.5;3.5" dur={`${3 + (idx % 4)}s`} repeatCount="indefinite" />
      </circle>
    ))}
  </svg>
);
