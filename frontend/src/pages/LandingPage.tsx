import React from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowRight,
  Brain,
  CheckCircle2,
  Cpu,
  DollarSign,
  Layers,
  ShieldCheck,
  Sliders,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { DataNetworkBackground } from "@/components/ui/Primitives";
import { api } from "@/services/api";
import { fmtPct } from "@/utils/format";

export const LandingPage: React.FC = () => {
  const { data: overview } = useQuery({
    queryKey: ["landing-metrics"],
    queryFn: async () => (await api.get("/models/comparison")).data,
    retry: false,
  });

  const telecomSelected = overview?.datasets?.telecom?.models?.find((m: { is_selected: boolean }) => m.is_selected);
  const ibmSelected = overview?.datasets?.ibm_telco?.models?.find((m: { is_selected: boolean }) => m.is_selected);

  return (
    <div className="relative min-h-screen overflow-hidden bg-[#070B16] text-[#F8FAFC]">
      {/* Subtle Ambient Glows */}
      <div className="pointer-events-none absolute -left-32 -top-32 h-[520px] w-[520px] rounded-full bg-[#3B82F6]/20 blur-[140px]" />
      <div className="pointer-events-none absolute right-0 top-1/4 h-[460px] w-[460px] rounded-full bg-[#8B5CF6]/20 blur-[140px]" />
      <div className="pointer-events-none absolute bottom-0 left-1/3 h-[400px] w-[400px] rounded-full bg-[#06B6D4]/15 blur-[130px]" />
      <DataNetworkBackground />

      {/* Top Nav */}
      <header className="relative z-10 mx-auto flex h-20 max-w-7xl items-center justify-between px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#3B82F6] via-[#8B5CF6] to-[#06B6D4] shadow-lg shadow-[#3B82F6]/30">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="text-base font-bold tracking-tight">ChurnInsight AI</div>
            <div className="text-[10px] font-semibold uppercase tracking-widest text-[#22D3EE]">
              Predict Smarter · Explain Clearly · Retain Better
            </div>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <Link to="/login" className="text-sm font-medium text-slate-300 transition hover:text-white">
            Sign In
          </Link>
          <Link to="/dashboard" className="ci-btn-primary text-xs sm:text-sm">
            Launch Platform
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
      </header>

      {/* Hero */}
      <main className="relative z-10 mx-auto max-w-7xl px-6 pb-24 pt-12 sm:pt-20">
        <div className="grid items-center gap-12 lg:grid-cols-12">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="lg:col-span-7"
          >
            <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-[#3B82F6]/35 bg-[#3B82F6]/10 px-3.5 py-1.5 text-xs font-medium text-[#93C5FD]">
              <Sparkles className="h-3.5 w-3.5" />
              Explainable ML · Built on Maan &amp; Maan (2023) · OpenML &amp; IBM Telco
            </div>
            <h1 className="text-4xl font-extrabold leading-[1.1] tracking-tight sm:text-6xl">
              Turn Churn Risk Into{" "}
              <span className="bg-gradient-to-r from-[#3B82F6] via-[#06B6D4] to-[#8B5CF6] bg-clip-text text-transparent">
                Transparent Retention
              </span>
            </h1>
            <p className="mt-6 max-w-2xl text-base leading-relaxed text-slate-300 sm:text-lg">
              Predict customer churn probabilities with Optuna-tuned ensembles, uncover the exact
              statistical drivers behind every risk score using <strong className="text-white">SHAP</strong> and{" "}
              <strong className="text-white">LIME</strong>, simulate retention interventions live, and
              quantify revenue exposure across independent telecom benchmarks.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link to="/dashboard" className="ci-btn-primary px-6 py-3 text-sm">
                Open Executive Dashboard
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link to="/predict" className="ci-btn-secondary border-white/15 bg-white/5 px-6 py-3 text-sm text-white hover:bg-white/10">
                Score a Customer
              </Link>
              <Link to="/explain/compare" className="text-sm font-medium text-[#06B6D4] hover:underline">
                Compare SHAP vs LIME →
              </Link>
            </div>
            <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[#10B981]" /> Zero-Leakage 70/30 Stratified Split
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[#10B981]" /> Live Measured Metrics Only
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-[#10B981]" /> Fairness &amp; Drift Audited
              </span>
            </div>
          </motion.div>

          {/* Floating Live Metrics Card */}
          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.55, delay: 0.1 }}
            className="lg:col-span-5"
          >
            <div className="ci-card-glass animate-float-subtle space-y-5 p-6 shadow-2xl shadow-[#3B82F6]/10">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Live Evaluated Models
                </span>
                <span className="rounded-full bg-[#10B981]/15 px-2.5 py-0.5 text-[11px] font-medium text-[#10B981]">
                  Untouched Test Set
                </span>
              </div>

              <div className="space-y-3">
                <div className="rounded-xl border border-white/10 bg-[#070B16]/70 p-4">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-300">Telecom (OpenML 40701)</span>
                    <span className="text-[11px] text-[#06B6D4]">
                      {telecomSelected ? telecomSelected.display_name : "Pending training"}
                    </span>
                  </div>
                  <div className="mt-3 grid grid-cols-3 gap-2 font-mono">
                    <div>
                      <div className="text-[10px] text-slate-400">F1-Score</div>
                      <div className="text-lg font-bold text-[#10B981]">
                        {telecomSelected ? fmtPct(telecomSelected.f1_score) : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">ROC-AUC</div>
                      <div className="text-lg font-bold text-[#3B82F6]">
                        {telecomSelected ? telecomSelected.roc_auc.toFixed(3) : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">Accuracy</div>
                      <div className="text-lg font-bold text-white">
                        {telecomSelected ? fmtPct(telecomSelected.accuracy) : "—"}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-white/10 bg-[#070B16]/70 p-4">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-300">IBM Telco Churn</span>
                    <span className="text-[11px] text-[#8B5CF6]">
                      {ibmSelected ? ibmSelected.display_name : "Pending training"}
                    </span>
                  </div>
                  <div className="mt-3 grid grid-cols-3 gap-2 font-mono">
                    <div>
                      <div className="text-[10px] text-slate-400">F1-Score</div>
                      <div className="text-lg font-bold text-[#10B981]">
                        {ibmSelected ? fmtPct(ibmSelected.f1_score) : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">ROC-AUC</div>
                      <div className="text-lg font-bold text-[#3B82F6]">
                        {ibmSelected ? ibmSelected.roc_auc.toFixed(3) : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-slate-400">PR-AUC</div>
                      <div className="text-lg font-bold text-[#06B6D4]">
                        {ibmSelected ? ibmSelected.pr_auc.toFixed(3) : "—"}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between border-t border-white/10 pt-3 text-[11px] text-slate-400">
                <span>SHAP TreeExplainer + LIME Surrogate</span>
                <span className="font-mono text-[#60A5FA]">v1.0.0</span>
              </div>
            </div>
          </motion.div>
        </div>

        {/* Capabilities Grid */}
        <section className="mt-24 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {[
            {
              icon: Cpu,
              accent: "#3B82F6",
              title: "Multi-Algorithm Benchmarks",
              desc: "Logistic Regression, Decision Tree, Random Forest, XGBoost (paper baseline & Optuna tuned), LightGBM, CatBoost, Gradient Boosting, and Extra Trees.",
            },
            {
              icon: Brain,
              accent: "#8B5CF6",
              title: "Dual XAI: SHAP & LIME",
              desc: "Inspect exact TreeExplainer waterfalls, beeswarms, dependence plots, permutation importance, PDP/ICE curves, and LIME local fidelity side by side.",
            },
            {
              icon: Sliders,
              accent: "#06B6D4",
              title: "Interactive What-If Simulator",
              desc: "Adjust editable plan, billing, and support parameters to run live inference and compare original vs simulated churn probability and SHAP drivers.",
            },
            {
              icon: Layers,
              accent: "#10B981",
              title: "Batch Scoring & Exports",
              desc: "Drag-and-drop CSV/Excel scoring in chunks with column mapping, schema validation, risk sorting, and instant CSV/Excel report downloads.",
            },
            {
              icon: DollarSign,
              accent: "#F59E0B",
              title: "Revenue Risk Intelligence",
              desc: "Transparent monthly revenue exposure modeling for datasets containing contractual monthly charges, with clear assumptions and segment rollups.",
            },
            {
              icon: TrendingUp,
              accent: "#EF4444",
              title: "Monitoring & Responsible AI",
              desc: "PSI/KS feature drift detection, prediction latency tracking, sensitive-attribute exclusion by default, and fairness slice auditing across demographics.",
            },
          ].map((feat) => {
            const Icon = feat.icon;
            return (
              <div key={feat.title} className="ci-card-glass p-6 transition hover:border-white/25">
                <div
                  className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl"
                  style={{ backgroundColor: `${feat.accent}20`, color: feat.accent }}
                >
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-base font-semibold">{feat.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">{feat.desc}</p>
              </div>
            );
          })}
        </section>

        {/* Academic Attribution */}
        <footer className="mt-20 border-t border-white/10 pt-8 text-center text-xs text-slate-400">
          <p>
            ChurnInsight AI · Based on{" "}
            <span className="text-slate-200">
              Maan &amp; Maan (2023), “Customer Churn Prediction Model using Explainable Machine learning”, IJCST 11(1), arXiv:2303.00960v1
            </span>
          </p>
          <p className="mt-1">
            Department of AI &amp; Data Science · Vasireddy Venkatadri Institute of Technology (Batch A01)
          </p>
        </footer>
      </main>
    </div>
  );
};
