import type { AnalyseResponse, HealthResponse, MetricsResponse } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export async function analyse(
  image: File,
  symptoms: string,
  explain: boolean,
): Promise<AnalyseResponse> {
  const form = new FormData();
  form.append("image", image);
  form.append("symptoms", symptoms);
  form.append("explain", String(explain));

  const res = await fetch(`${BASE}/analyse`, { method: "POST", body: form });
  if (!res.ok) {
    // FastAPI puts the useful part in `detail`; surface it instead of a bare status.
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function explain(image: File, label: string): Promise<import("./types").ExplainResponse> {
  const form = new FormData();
  form.append("image", image);
  form.append("label", label);
  const res = await fetch(`${BASE}/explain`, { method: "POST", body: form });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* */ }
    throw new Error(detail);
  }
  return res.json();
}

export async function health(): Promise<HealthResponse> {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error("health check failed");
  return res.json();
}

export async function metrics(): Promise<MetricsResponse> {
  const res = await fetch(`${BASE}/metrics.json`);
  if (!res.ok) throw new Error("metrics unavailable");
  return res.json();
}
