import React, { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bell,
  BookOpen,
  Brain,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  DollarSign,
  FileSpreadsheet,
  GitCompare,
  History,
  Layers,
  LayoutDashboard,
  Lightbulb,
  LogIn,
  LogOut,
  Megaphone,
  Menu,
  Moon,
  PieChart,
  Scale,
  Search,
  Settings,
  ShieldCheck,
  Sliders,
  Sparkles,
  Sun,
  TrendingUp,
  Upload,
  Users,
  X,
} from "lucide-react";
import { useAuth } from "@/hooks/useAuth";
import { useDataset } from "@/hooks/useDataset";
import { useTheme } from "@/hooks/useTheme";
import { api } from "@/services/api";
import type { DatasetId } from "@/types";

interface NavGroup {
  title: string;
  items: { to: string; label: string; icon: React.ComponentType<{ className?: string }> }[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    title: "Overview",
    items: [
      { to: "/dashboard", label: "Executive Dashboard", icon: LayoutDashboard },
      { to: "/customers", label: "Customer Intelligence", icon: Users },
      { to: "/segmentation", label: "Business Analytics", icon: PieChart },
    ],
  },
  {
    title: "Predictions",
    items: [
      { to: "/predict", label: "Single Prediction", icon: Sparkles },
      { to: "/batch", label: "Batch Prediction", icon: Upload },
      { to: "/history", label: "Prediction History", icon: History },
      { to: "/customers/high-risk", label: "Customer Risk Profiles", icon: AlertTriangle },
    ],
  },
  {
    title: "Explainable AI",
    items: [
      { to: "/explain/shap", label: "SHAP Analysis", icon: BarChart3 },
      { to: "/explain/lime", label: "LIME Analysis", icon: Layers },
      { to: "/explain", label: "Global Importance", icon: Brain },
      { to: "/explain/compare", label: "Explanation Comparison", icon: Scale },
      { to: "/simulate", label: "What-If Simulator", icon: Sliders },
    ],
  },
  {
    title: "Retention Intelligence",
    items: [
      { to: "/recommendations", label: "Recommendation Plans", icon: Lightbulb },
      { to: "/campaigns", label: "Retention Campaigns", icon: Megaphone },
      { to: "/revenue-risk", label: "Revenue Risk", icon: DollarSign },
    ],
  },
  {
    title: "Machine Learning",
    items: [
      { to: "/models/performance", label: "Model Performance", icon: TrendingUp },
      { to: "/models/comparison", label: "Model Comparison", icon: GitCompare },
      { to: "/training", label: "Training Center", icon: Cpu },
      { to: "/datasets", label: "Dataset Management", icon: Database },
      { to: "/monitoring", label: "Model Monitoring", icon: Activity },
    ],
  },
  {
    title: "System",
    items: [
      { to: "/reports", label: "Reports", icon: FileSpreadsheet },
      { to: "/settings", label: "Settings", icon: Settings },
      { to: "/help", label: "Help Center", icon: BookOpen },
    ],
  },
];

export const AppLayout: React.FC = () => {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [searchResults, setSearchResults] = useState<{ customers: Array<{ customer_code: string; dataset_id: string; risk_band: string }>; campaigns: Array<{ id: number; name: string; status: string }> } | null>(null);
  const [notifOpen, setNotifOpen] = useState(false);
  const { datasetId, setDatasetId } = useDataset();
  const { theme, toggleTheme } = useTheme();
  const { user, logout } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    const q = searchTerm.trim();
    if (q.length < 2) {
      setSearchResults(null);
      return;
    }
    const timer = setTimeout(() => {
      api.get(`/search?q=${encodeURIComponent(q)}`).then((r) => setSearchResults(r.data)).catch(() => setSearchResults(null));
    }, 240);
    return () => clearTimeout(timer);
  }, [searchTerm]);

  const crumbs = location.pathname.split("/").filter(Boolean);

  const renderSidebar = (isMobile = false) => (
    <div className="flex h-full flex-col">
      <div className="flex h-16 items-center justify-between border-b border-[var(--border-subtle)] px-4">
        <NavLink to="/" className="flex items-center gap-2.5 overflow-hidden" onClick={() => isMobile && setMobileOpen(false)}>
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#6366F1] via-[#8B5CF6] to-[#22D3EE] shadow-lg shadow-[#6366F1]/25">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          {(!collapsed || isMobile) && (
            <div className="truncate">
              <div className="text-sm font-bold tracking-tight">ChurnInsight AI</div>
              <div className="text-[9.5px] font-semibold tracking-wider uppercase text-[#22D3EE]">
                Predict · Explain · Retain
              </div>
            </div>
          )}
        </NavLink>
        {isMobile ? (
          <button onClick={() => setMobileOpen(false)} className="rounded-lg p-1.5 hover:bg-white/10" aria-label="Close navigation"><X className="h-5 w-5" /></button>
        ) : (
          <button onClick={() => setCollapsed((c) => !c)} className="hidden rounded-lg p-1.5 ci-muted hover:bg-white/10 hover:text-white lg:inline-flex" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}>
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        )}
      </div>

      <nav className="flex-1 overflow-y-auto px-2.5 py-4 space-y-5" aria-label="Primary navigation">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            {(!collapsed || isMobile) && (
              <div className="mb-1.5 px-2.5 text-[10px] font-semibold uppercase tracking-widest ci-muted">{group.title}</div>
            )}
            <ul className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                return (
                  <li key={item.to}>
                    <NavLink
                      to={item.to}
                      end={item.to === "/explain" || item.to === "/customers"}
                      onClick={() => isMobile && setMobileOpen(false)}
                      title={collapsed && !isMobile ? item.label : undefined}
                      className={({ isActive }) =>
                        `flex items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-medium transition-all ${
                          isActive
                            ? "bg-gradient-to-r from-[#6366F1]/25 to-[#8B5CF6]/15 text-[#A5B4FC] border border-[#6366F1]/40 shadow-sm"
                            : "ci-muted hover:bg-white/5 hover:text-[#F8FAFC] border border-transparent"
                        }`
                      }
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
                    </NavLink>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className="border-t border-[var(--border-subtle)] p-3">
        {user ? (
          <div className="flex items-center justify-between gap-2">
            {(!collapsed || isMobile) && (
              <div className="min-w-0">
                <div className="truncate text-xs font-semibold">{user.full_name}</div>
                <div className="truncate text-[10px] text-[#22D3EE] uppercase font-mono">{user.role}</div>
              </div>
            )}
            <button
              onClick={() => { logout(); navigate("/login"); }}
              className="rounded-lg p-2 ci-muted hover:bg-red-500/15 hover:text-red-400"
              title="Sign out" aria-label="Sign out"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <NavLink to="/login" onClick={() => isMobile && setMobileOpen(false)} className="ci-btn-secondary w-full py-2 text-xs">
            <LogIn className="h-3.5 w-3.5" />
            {(!collapsed || isMobile) && <span>Sign In</span>}
          </NavLink>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[var(--bg-primary)] text-[var(--text-primary)] ci-grid-bg">
      <aside className={`sticky top-0 hidden h-screen shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-secondary)]/95 backdrop-blur-xl transition-all duration-200 lg:block ${collapsed ? "w-[70px]" : "w-[254px]"}`}>
        {renderSidebar(false)}
      </aside>

      <AnimatePresence>
        {mobileOpen && (
          <>
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setMobileOpen(false)} className="fixed inset-0 z-40 bg-black/65 backdrop-blur-sm lg:hidden" />
            <motion.aside initial={{ x: -280 }} animate={{ x: 0 }} exit={{ x: -280 }} transition={{ type: "spring", stiffness: 320, damping: 32 }} className="fixed inset-y-0 left-0 z-50 w-[264px] border-r border-[var(--border-subtle)] bg-[var(--bg-secondary)] lg:hidden">
              {renderSidebar(true)}
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-primary)]/90 px-4 backdrop-blur-xl sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button onClick={() => setMobileOpen(true)} className="rounded-lg p-2 hover:bg-white/10 lg:hidden" aria-label="Open menu"><Menu className="h-5 w-5" /></button>

            {/* Dataset Switcher */}
            <div className="flex items-center gap-2 shrink-0">
              <Database className="hidden h-4 w-4 text-[#22D3EE] sm:inline" />
              <label htmlFor="dataset-selector" className="sr-only">Active dataset</label>
              <select
                id="dataset-selector"
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value as DatasetId)}
                className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium outline-none transition focus:border-[#6366F1]"
              >
                <option value="telecom">Telecom (OpenML 40701 · 5,000)</option>
                <option value="ibm_telco">IBM Telco (7,021 clean)</option>
              </select>
            </div>

            {/* Breadcrumbs */}
            <div className="hidden items-center gap-1.5 text-xs ci-muted xl:flex truncate">
              <span>Home</span>
              {crumbs.map((c, idx) => (
                <React.Fragment key={idx}>
                  <span>/</span>
                  <span className={idx === crumbs.length - 1 ? "font-semibold text-[#A5B4FC] capitalize" : "capitalize"}>
                    {c.replace(/-/g, " ")}
                  </span>
                </React.Fragment>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Global Search */}
            <div className="relative hidden md:block">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <input
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                onBlur={() => setTimeout(() => setSearchResults(null), 180)}
                placeholder="Search customer, campaign..."
                className="w-48 lg:w-60 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] py-1.5 pl-8 pr-3 text-xs outline-none focus:border-[#6366F1]"
              />
              {searchResults && (
                <div className="absolute right-0 top-10 z-50 w-72 rounded-xl border border-[var(--border-subtle)] bg-[#0C1222] p-2 shadow-2xl">
                  {searchResults.customers.length === 0 && searchResults.campaigns.length === 0 ? (
                    <div className="p-2 text-xs ci-muted">No matching records.</div>
                  ) : (
                    <div className="space-y-1 text-xs">
                      {searchResults.customers.map((c) => (
                        <button
                          key={`${c.dataset_id}-${c.customer_code}`}
                          onMouseDown={() => { setDatasetId(c.dataset_id as DatasetId); navigate(`/customers/${c.customer_code}`); setSearchTerm(""); }}
                          className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 hover:bg-white/10"
                        >
                          <span className="font-mono">{c.customer_code}</span>
                          <span className="text-[10px] ci-muted">{c.risk_band}</span>
                        </button>
                      ))}
                      {searchResults.campaigns.map((cp) => (
                        <button
                          key={cp.id}
                          onMouseDown={() => { navigate("/campaigns"); setSearchTerm(""); }}
                          className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 hover:bg-white/10"
                        >
                          <span className="truncate">{cp.name}</span>
                          <span className="text-[10px] text-[#22D3EE]">{cp.status}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Notifications popover */}
            <div className="relative">
              <button
                onClick={() => setNotifOpen((o) => !o)}
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] transition hover:border-[#6366F1]/60"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
              </button>
              {notifOpen && (
                <div className="absolute right-0 top-11 z-50 w-72 rounded-xl border border-[var(--border-subtle)] bg-[#0C1222] p-3 shadow-2xl text-xs">
                  <div className="mb-2 font-semibold">System Status</div>
                  <p className="ci-muted leading-relaxed">Active calibrated models loaded in memory for both <span className="font-mono text-white">telecom</span> and <span className="font-mono text-white">ibm_telco</span>.</p>
                  <button onClick={() => { setNotifOpen(false); navigate("/monitoring"); }} className="mt-2 text-[#22D3EE] hover:underline">Open Model Monitoring →</button>
                </div>
              )}
            </div>

            <button
              onClick={toggleTheme}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] transition hover:border-[#6366F1]/60"
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            >
              {theme === "dark" ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-slate-700" />}
            </button>

            <NavLink to="/predict" className="ci-btn-primary hidden py-1.5 text-xs sm:inline-flex">
              <Sparkles className="h-3.5 w-3.5" /> Predict
            </NavLink>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1480px] flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <AnimatePresence mode="wait">
            <motion.div
              key={location.pathname}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16 }}
            >
              <Outlet />
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
};
