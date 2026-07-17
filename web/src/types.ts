export interface Prediction {
  label: string;
  probability: number;
}

export interface AnalyseResponse {
  request_id: string;
  is_skin: boolean;
  p_skin: number;
  abstained: boolean;
  reason: string | null;
  urgency: Urgency | null;
  predictions: Prediction[];
  guidance: string | null;
  citations: string[];
  disclaimer: string;
  timings_ms: Record<string, number>;
}

export type Urgency = "urgent" | "see-clinician" | "monitor" | "routine";

export interface HealthResponse {
  status: string;
  cascade: string;
  retriever: string;
  llm: string;
}

export interface ExplainResponse {
  request_id: string;
  label: string;
  overlay: string; // data: URI
  note: string;
}

export interface MetricsResponse {
  counters: Record<string, number>;
  latency_seconds: Record<string, { count: number; p50: number | null; p95: number | null; p99: number | null }>;
  predictions: Record<string, number>;
  recent: { label: string; prob: number; urgency: string | null; ts: number }[];
  rates: { gate_reject_rate: number; abstain_rate: number; error_rate: number };
}
