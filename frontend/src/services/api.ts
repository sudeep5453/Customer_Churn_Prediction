import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api";

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem("ci_access_token");
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err?.response?.status === 401 && localStorage.getItem("ci_access_token")) {
      localStorage.removeItem("ci_access_token");
      localStorage.removeItem("ci_user");
    }
    return Promise.reject(err);
  }
);

export function getErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => d.msg || String(d)).join("; ");
    return err.message || "Request failed";
  }
  if (err instanceof Error) return err.message;
  return "Unexpected error occurred";
}

export function mediaUrl(category: "eda" | "evaluation" | "explainability", datasetId: string, filename: string): string {
  return `${API_BASE_URL}/reports/media/${category}/${datasetId}/${filename}`;
}
