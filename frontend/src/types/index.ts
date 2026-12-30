export type DatasetId = "telecom" | "ibm_telco";

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
}

export interface SchemaField {
  name: string;
  label: string;
  type: "number" | "categorical";
  required: boolean;
  editable: boolean;
  sensitive: boolean;
  min?: number | null;
  max?: number | null;
  median?: number | null;
  mean?: number | null;
  default: number | string;
  options: string[];
}

export interface FeatureSchema {
  dataset_id: DatasetId;
  display_name: string;
  raw_input_columns: string[];
  engineered_columns?: string[];
  sensitive_excluded?: string[];
  has_monthly_charges?: boolean;
  monthly_charge_note?: string;
  fields: SchemaField[];
  model_trained?: boolean;
}

export interface RetentionRecommendation {
  db_id?: number;
  title: string;
  category: string;
  priority: "Critical" | "High" | "Medium" | "Low" | string;
  trigger_feature: string;
  rationale: string;
  action_steps: string[];
  caveat?: string;
  status?: string;
  outcome_note?: string | null;
}

export interface ShapFactor {
  feature: string;
  label: string;
  shap_value: number;
  abs_shap: number;
  scaled_value: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface ShapResult {
  dataset_id: DatasetId;
  explainer_type: string;
  output_space: string;
  base_value: number;
  predicted_probability: number;
  sum_of_shap_plus_base: number;
  top_factors: ShapFactor[];
  positive_factors: ShapFactor[];
  negative_factors: ShapFactor[];
  waterfall: Array<{
    feature: string;
    label: string;
    shap_value: number;
    start: number;
    end: number;
    direction: string;
  }>;
  human_explanation: string;
  model_key?: string;
  model_version?: string;
}

export interface LimeFactor {
  feature: string;
  label: string;
  condition: string;
  weight: number;
  abs_weight: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface LimeResult {
  dataset_id: DatasetId;
  explainer_type: string;
  output_space: string;
  predicted_probability: number;
  local_surrogate_prediction: number;
  intercept: number;
  fidelity_r2: number;
  top_factors: LimeFactor[];
  positive_factors: LimeFactor[];
  negative_factors: LimeFactor[];
  human_explanation: string;
  model_key?: string;
  model_version?: string;
}

export interface PredictionResult {
  dataset_id: DatasetId;
  customer_id: string;
  prediction_id?: number | null;
  churn_probability: number;
  retention_probability: number;
  predicted_class: number;
  predicted_label: string;
  risk_band: "Low" | "Moderate" | "High" | "Critical" | string;
  decision_threshold: number;
  model_key: string;
  model_name: string;
  model_version: string;
  prediction_timestamp: string;
  latency_ms: number;
  shap?: ShapResult | null;
  lime?: LimeResult | null;
  recommendations?: RetentionRecommendation[];
}
