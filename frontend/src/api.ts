const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";
const TOKEN_KEY = "alztrack_token";

export type User = { id: number; email: string; full_name: string; role: string };
export type Patient = {
  id: number; mrn: string; first_name: string; last_name: string;
  date_of_birth: string | null; sex: string; education_years: number;
  notes: string | null; created_at: string;
};
export type Visit = {
  id: number; patient_id: number; visit_date: string; status: string;
  error: string | null; scan_filename: string | null; has_features: boolean; created_at: string;
};
export type Review = { id: number; decision: string; notes: string | null; created_at: string };
export type VisitFeatures = {
  volume_source: string; hippocampus_mm3: number; ventricles_mm3: number; entorhinal_mm3: number;
  icv_mm3: number | null; mask_vol_mm3: number | null; mmse: number; age_at_visit: number;
  overlay_path: string | null; overlay_error: string | null; extraction_seconds: number | null;
};
export type ShapItem = {
  label: string; value: number; feature: string; direction: string; contribution: number;
};
export type ShapBlock = {
  available?: boolean; top?: ShapItem[]; method?: string; space?: string;
  base_value?: number; contributions?: Record<string, number>;
  predicted_class?: string; predicted_probability?: number;
};
export type ShapChange = ShapBlock & { direction?: string; log_hazard_change?: number };
export type Prediction = {
  stage_label: string;
  stage_probabilities: Record<string, number>;
  risk: {
    available: boolean; reason?: string; horizons_years?: number[];
    probability?: Record<string, number>; display?: Record<string, string>;
  };
  interval_progression: {
    available: boolean; reason?: string; probability?: number; percent?: number;
    threshold?: number; decision?: string; interval_years?: number; definition?: string;
  } | null;
  progression: Record<string, any> | null;
  explanation: {
    stage?: ShapBlock; risk?: ShapBlock; change?: ShapChange | null; visit_kind?: string;
  } | null;
  review_status: string;
  flags: { level?: string; code?: string; message?: string }[];
  icv_mm3: number | null;
  icv_source: string | null;
  model_versions: Record<string, any>;
  created_at: string;
};
export type VisitDetail = Visit & {
  features: VisitFeatures | null;
  prediction: Prediction | null;
  reviews: Review[];
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (token: string | null) => {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
};

const TIMEOUT_MS = 20_000;

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");

  // A dead or restarting API must surface as an error, not an endless spinner.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, { ...init, headers, signal: controller.signal });
  } catch (err) {
    if ((err as Error).name === "AbortError") {
      throw new ApiError(0, `the API did not answer within ${TIMEOUT_MS / 1000}s — check that it is running`);
    }
    throw new ApiError(0, `cannot reach the API at ${BASE} — is it running?`);
  } finally {
    clearTimeout(timer);
  }
  if (response.status === 401) setToken(null);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep the status line */
    }
    throw new ApiError(response.status, message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  login: (email: string, password: string) =>
    request<{ access_token: string }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  register: (email: string, password: string, full_name: string) =>
    request<User>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, full_name }),
    }),
  me: () => request<User>("/auth/me"),

  patients: () => request<Patient[]>("/patients"),
  patient: (id: number) => request<Patient>(`/patients/${id}`),
  createPatient: (payload: Record<string, unknown>) =>
    request<Patient>("/patients", { method: "POST", body: JSON.stringify(payload) }),

  visits: (patientId: number) => request<Visit[]>(`/patients/${patientId}/visits`),
  createVisit: (patientId: number, payload: Record<string, unknown>) =>
    request<Visit>(`/patients/${patientId}/visits`, { method: "POST", body: JSON.stringify(payload) }),
  visit: (visitId: number) => request<VisitDetail>(`/visits/${visitId}`),
  reanalyze: (visitId: number) => request<Visit>(`/visits/${visitId}/analyze`, { method: "POST" }),

  review: (visitId: number, decision: string, notes: string) =>
    request<Review>(`/visits/${visitId}/review`, {
      method: "POST",
      body: JSON.stringify({ decision, notes: notes || null }),
    }),

  overlayUrl: async (visitId: number) => {
    const token = getToken();
    const response = await fetch(`${BASE}/visits/${visitId}/overlay`, {
      headers: token ? { Authorization: `Bearer ${token}` } : undefined,
    });
    if (!response.ok) throw new ApiError(response.status, "no overlay for this visit");
    return URL.createObjectURL(await response.blob());
  },
};
