import React, { createContext, useContext, useEffect, useState } from "react";
import { api } from "@/services/api";
import type { User } from "@/types";

interface AuthContextValue {
  user: User | null;
  token: string | null;
  loading: boolean;
  isAdmin: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (fullName: string, email: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => localStorage.getItem("ci_access_token"));
  const [user, setUser] = useState<User | null>(() => {
    const raw = localStorage.getItem("ci_user");
    if (!raw) return null;
    try {
      return JSON.parse(raw) as User;
    } catch {
      return null;
    }
  });
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!token) return;
    setLoading(true);
    api
      .get<User>("/auth/me")
      .then((res) => {
        setUser(res.data);
        localStorage.setItem("ci_user", JSON.stringify(res.data));
      })
      .catch(() => {
        setToken(null);
        setUser(null);
        localStorage.removeItem("ci_access_token");
        localStorage.removeItem("ci_user");
      })
      .finally(() => setLoading(false));
  }, [token]);

  const login = async (email: string, password: string) => {
    const res = await api.post("/auth/login", { email, password });
    const { access_token, user: u } = res.data;
    localStorage.setItem("ci_access_token", access_token);
    localStorage.setItem("ci_user", JSON.stringify(u));
    setToken(access_token);
    setUser(u);
  };

  const register = async (fullName: string, email: string, password: string) => {
    const res = await api.post("/auth/register", { full_name: fullName, email, password });
    const { access_token, user: u } = res.data;
    localStorage.setItem("ci_access_token", access_token);
    localStorage.setItem("ci_user", JSON.stringify(u));
    setToken(access_token);
    setUser(u);
  };

  const logout = () => {
    localStorage.removeItem("ci_access_token");
    localStorage.removeItem("ci_user");
    setToken(null);
    setUser(null);
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        loading,
        isAdmin: user?.role?.toLowerCase() === "admin",
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
