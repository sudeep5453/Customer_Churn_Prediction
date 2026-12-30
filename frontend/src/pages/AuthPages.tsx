import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ShieldCheck, Lock, Mail, User as UserIcon, ArrowRight } from "lucide-react";
import { toast } from "sonner";
import { useAuth } from "@/hooks/useAuth";
import { getErrorMessage } from "@/services/api";
import { DataNetworkBackground } from "@/components/ui/Primitives";

export const LoginPage: React.FC = () => {
  const [email, setEmail] = useState("admin@churninsight.ai");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const { login } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      await login(email, password);
      toast.success("Welcome back to ChurnInsight AI");
      navigate("/dashboard");
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-[#070B16] px-4 text-[#F8FAFC]">
      <DataNetworkBackground />
      <div className="ci-card-glass relative z-10 w-full max-w-md p-8 shadow-2xl">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#3B82F6] to-[#8B5CF6]">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold">Sign in to ChurnInsight AI</h1>
            <p className="text-xs ci-muted">Predict. Explain. Retain.</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium ci-muted" htmlFor="login-email">
              Email address
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="login-email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="ci-input pl-9"
                placeholder="you@company.com"
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium ci-muted" htmlFor="login-password">
              Password
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="login-password"
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="ci-input pl-9"
                placeholder="Enter your password"
              />
            </div>
          </div>

          <button type="submit" disabled={submitting} className="ci-btn-primary w-full">
            {submitting ? "Signing in..." : "Sign In"}
            <ArrowRight className="h-4 w-4" />
          </button>
        </form>

        <div className="mt-5 rounded-xl border border-[#3B82F6]/20 bg-[#3B82F6]/5 p-3 text-[11px] text-slate-300">
          <div className="font-semibold text-[#60A5FA]">Local Dev Seeded Accounts (change in production)</div>
          <div className="mt-1 font-mono">Admin: admin@churninsight.ai / ChangeMe!Admin2026</div>
          <div className="font-mono">Analyst: analyst@churninsight.ai / ChangeMe!Analyst2026</div>
        </div>

        <p className="mt-5 text-center text-xs ci-muted">
          New here?{" "}
          <Link to="/register" className="font-medium text-[#60A5FA] hover:underline">
            Create an analyst account
          </Link>{" "}
          ·{" "}
          <Link to="/dashboard" className="font-medium text-slate-300 hover:underline">
            Explore dashboard
          </Link>
        </p>
      </div>
    </div>
  );
};

export const RegisterPage: React.FC = () => {
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const { register } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      await register(fullName, email, password);
      toast.success("Account created successfully");
      navigate("/dashboard");
    } catch (err) {
      toast.error(getErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center bg-[#070B16] px-4 text-[#F8FAFC]">
      <DataNetworkBackground />
      <div className="ci-card-glass relative z-10 w-full max-w-md p-8 shadow-2xl">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#3B82F6] to-[#06B6D4]">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold">Create Account</h1>
            <p className="text-xs ci-muted">Argon2-hashed analyst access</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="mb-1.5 block text-xs font-medium ci-muted" htmlFor="reg-name">
              Full Name
            </label>
            <div className="relative">
              <UserIcon className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="reg-name"
                type="text"
                required
                minLength={2}
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="ci-input pl-9"
                placeholder="Jane Doe"
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium ci-muted" htmlFor="reg-email">
              Email address
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="reg-email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="ci-input pl-9"
                placeholder="analyst@company.com"
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium ci-muted" htmlFor="reg-password">
              Password (8+ characters)
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
              <input
                id="reg-password"
                type="password"
                required
                minLength={8}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="ci-input pl-9"
                placeholder="Strong password"
              />
            </div>
          </div>

          <button type="submit" disabled={submitting} className="ci-btn-primary w-full">
            {submitting ? "Creating account..." : "Register Account"}
          </button>
        </form>

        <p className="mt-5 text-center text-xs ci-muted">
          Already registered?{" "}
          <Link to="/login" className="font-medium text-[#60A5FA] hover:underline">
            Sign in
          </Link>
        </p>
      </div>
    </div>
  );
};
