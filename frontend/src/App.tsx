import React, { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import { AuthProvider } from "@/hooks/useAuth";
import { DatasetProvider } from "@/hooks/useDataset";
import { ThemeProvider } from "@/hooks/useTheme";
import { AppLayout } from "@/layouts/AppLayout";
import { SkeletonCard } from "@/components/ui/Primitives";

// Route-based lazy loading for snappy initial load & code splitting
const LandingPage = lazy(() => import("@/pages/LandingPage").then((m) => ({ default: m.LandingPage })));
const LoginPage = lazy(() => import("@/pages/AuthPages").then((m) => ({ default: m.LoginPage })));
const RegisterPage = lazy(() => import("@/pages/AuthPages").then((m) => ({ default: m.RegisterPage })));
const ExecutiveDashboardPage = lazy(() => import("@/pages/ExecutiveDashboardPage").then((m) => ({ default: m.ExecutiveDashboardPage })));
const SinglePredictionPage = lazy(() => import("@/pages/SinglePredictionPage").then((m) => ({ default: m.SinglePredictionPage })));
const BatchPredictionPage = lazy(() => import("@/pages/BatchPredictionPage").then((m) => ({ default: m.BatchPredictionPage })));
const CustomerManagementPage = lazy(() => import("@/pages/CustomersPages").then((m) => ({ default: m.CustomerManagementPage })));
const CustomerRiskProfilePage = lazy(() => import("@/pages/CustomersPages").then((m) => ({ default: m.CustomerRiskProfilePage })));
const SimulatorPage = lazy(() => import("@/pages/SimulatorPage").then((m) => ({ default: m.SimulatorPage })));
const XaiDashboardPage = lazy(() => import("@/pages/ExplainabilityPages").then((m) => ({ default: m.XaiDashboardPage })));
const ShapAnalysisPage = lazy(() => import("@/pages/ExplainabilityPages").then((m) => ({ default: m.ShapAnalysisPage })));
const LimeAnalysisPage = lazy(() => import("@/pages/ExplainabilityPages").then((m) => ({ default: m.LimeAnalysisPage })));
const ShapVsLimePage = lazy(() => import("@/pages/ExplainabilityPages").then((m) => ({ default: m.ShapVsLimePage })));
const ModelPerformancePage = lazy(() => import("@/pages/ModelPages").then((m) => ({ default: m.ModelPerformancePage })));
const ModelComparisonPage = lazy(() => import("@/pages/ModelPages").then((m) => ({ default: m.ModelComparisonPage })));
const DatasetManagementPage = lazy(() => import("@/pages/DatasetAndTrainingPages").then((m) => ({ default: m.DatasetManagementPage })));
const TrainingCenterPage = lazy(() => import("@/pages/DatasetAndTrainingPages").then((m) => ({ default: m.TrainingCenterPage })));
const SegmentationPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.SegmentationPage })));
const RecommendationsPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.RecommendationsPage })));
const CampaignManagementPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.CampaignManagementPage })));
const RevenueRiskPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.RevenueRiskPage })));
const ReportsPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.ReportsPage })));
const PredictionHistoryPage = lazy(() => import("@/pages/BusinessPages").then((m) => ({ default: m.PredictionHistoryPage })));
const ModelMonitoringPage = lazy(() => import("@/pages/SystemPages").then((m) => ({ default: m.ModelMonitoringPage })));
const SettingsPage = lazy(() => import("@/pages/SystemPages").then((m) => ({ default: m.SettingsPage })));
const HelpDocsPage = lazy(() => import("@/pages/SystemPages").then((m) => ({ default: m.HelpDocsPage })));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

const PageFallback: React.FC = () => (
  <div className="space-y-4 p-4">
    <SkeletonCard className="h-14" />
    <SkeletonCard className="h-64" />
  </div>
);

export const App: React.FC = () => (
  <QueryClientProvider client={queryClient}>
    <ThemeProvider>
      <AuthProvider>
        <DatasetProvider>
          <BrowserRouter>
            <Suspense fallback={<PageFallback />}>
              <Routes>
                <Route path="/" element={<LandingPage />} />
                <Route path="/login" element={<LoginPage />} />
                <Route path="/register" element={<RegisterPage />} />

                <Route element={<AppLayout />}>
                  <Route path="/dashboard" element={<ExecutiveDashboardPage />} />
                  <Route path="/predict" element={<SinglePredictionPage />} />
                  <Route path="/batch" element={<BatchPredictionPage />} />
                  <Route path="/customers" element={<CustomerManagementPage />} />
                  <Route path="/customers/high-risk" element={<CustomerManagementPage />} />
                  <Route path="/customers/:customerId" element={<CustomerRiskProfilePage />} />
                  <Route path="/explain" element={<XaiDashboardPage />} />
                  <Route path="/explain/shap" element={<ShapAnalysisPage />} />
                  <Route path="/explain/lime" element={<LimeAnalysisPage />} />
                  <Route path="/explain/compare" element={<ShapVsLimePage />} />
                  <Route path="/simulate" element={<SimulatorPage />} />
                  <Route path="/models/performance" element={<ModelPerformancePage />} />
                  <Route path="/models/comparison" element={<ModelComparisonPage />} />
                  <Route path="/datasets" element={<DatasetManagementPage />} />
                  <Route path="/training" element={<TrainingCenterPage />} />
                  <Route path="/segmentation" element={<SegmentationPage />} />
                  <Route path="/recommendations" element={<RecommendationsPage />} />
                  <Route path="/campaigns" element={<CampaignManagementPage />} />
                  <Route path="/revenue-risk" element={<RevenueRiskPage />} />
                  <Route path="/reports" element={<ReportsPage />} />
                  <Route path="/history" element={<PredictionHistoryPage />} />
                  <Route path="/monitoring" element={<ModelMonitoringPage />} />
                  <Route path="/settings" element={<SettingsPage />} />
                  <Route path="/help" element={<HelpDocsPage />} />
                </Route>

                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Suspense>
          </BrowserRouter>
          <Toaster richColors position="top-right" theme="dark" />
        </DatasetProvider>
      </AuthProvider>
    </ThemeProvider>
  </QueryClientProvider>
);

export default App;
