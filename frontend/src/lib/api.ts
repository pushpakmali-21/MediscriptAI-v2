import type { AuthUserInfo, UserProfile } from "@/store/useUserStore";

export interface ExtractedMedication {
  medicine_name?: string;
  dosage?: string;
  frequency?: string;
  duration?: string;
  instructions?: string;
  rag_context?: string;
  confidence?: number;
  safety?: {
    tier?: string;
    explain?: string;
    inform?: { text?: string; citations?: string[] };
    alerts?: Array<{
      severity: string;
      type: string;
      medications: string[];
      message: string;
      citation?: string;
    }>;
  };
}

export interface PrescriptionExtraction {
  document_id?: string | null;
  status: string;
  source?: string;
  medications: ExtractedMedication[];
  diagnoses?: string[];
  general_notes?: string;
  extracted_text?: string;
}

export type DocumentCategory =
  | "pathology_biopsy"
  | "lab_report"
  | "radiology"
  | "prescription"
  | "general_clinical";

export type SafetyTier =
  | "explanation"
  | "information"
  | "safety_guidance_redirect";

export interface GlossaryTermExplanation {
  term: string;
  domain: string;
  plain_explanation: string;
  context_in_report?: string | null;
  source_title: string;
  source_url?: string | null;
  relevance_score: number;
}

export interface RetrievedSourceChunk {
  chunk_id: string;
  source_title: string;
  source_url?: string | null;
  content: string;
  relevance_score: number;
}

export interface SafetyAlertItem {
  severity: string;
  type: string;
  medications?: string[];
  message: string;
  citation?: string;
}

export interface ReportExplainResult {
  status: string;
  document_id?: string | null;
  source: string;
  model: string;
  document_type: DocumentCategory;
  extraction_method: string;
  page_count: number;
  text_preview: string;
  extracted_text: string;
  explanation: string;
  glossary_terms: GlossaryTermExplanation[];
  retrieved_sources: RetrievedSourceChunk[];
  medications: ExtractedMedication[];
  diagnoses: string[];
  safety_alerts: SafetyAlertItem[];
  disclaimer: string;
}

export interface ReportChatMessage {
  role: "user" | "assistant";
  content: string;
  safetyTier?: SafetyTier;
  sources?: RetrievedSourceChunk[];
}

export interface ReportChatResult {
  status: string;
  model: string;
  safety_tier: SafetyTier;
  answer: string;
  retrieved_sources: RetrievedSourceChunk[];
  medical_disclaimer: string;
}

export interface BackendHealthStatus {
  service: string;
  status: string;
  ollama?: {
    available: boolean;
    model: string;
    vlm_model?: string;
    installed_models?: string[];
  };
}

export interface DocumentSummaryItem {
  id: string;
  document_type: DocumentCategory;
  extraction_method: string;
  page_count: number;
  text_preview: string;
  medications_count: number;
  created_at: string;
  expires_at: string;
}

export interface DocumentDetailResponse {
  document: {
    id: string;
    document_type: DocumentCategory;
    extraction_method: string;
    page_count: number;
    text_preview: string;
    extracted_text: string;
    explanation: string;
    medications: ExtractedMedication[];
    diagnoses: string[];
    safety_alerts: SafetyAlertItem[];
    glossary_terms: GlossaryTermExplanation[];
    retrieved_sources: RetrievedSourceChunk[];
    created_at: string;
    expires_at: string;
  };
  chat_history: Array<{
    id: string;
    role: "user" | "assistant";
    content: string;
    safety_tier?: SafetyTier;
    retrieved_sources?: RetrievedSourceChunk[];
  }>;
}

export interface AuthSessionPayload {
  user: AuthUserInfo;
  profile: UserProfile;
}

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api"
).replace(/\/+$/, "");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isExtractedMedication(value: unknown): value is ExtractedMedication {
  if (!isRecord(value)) return false;
  return (
    [
      "medicine_name",
      "dosage",
      "frequency",
      "duration",
      "instructions",
      "rag_context",
    ].every((key) => value[key] === undefined || typeof value[key] === "string") &&
    (value.confidence === undefined || typeof value.confidence === "number")
  );
}

function isPrescriptionExtraction(
  value: unknown,
): value is PrescriptionExtraction {
  return (
    isRecord(value) &&
    typeof value.status === "string" &&
    Array.isArray(value.medications) &&
    value.medications.every(isExtractedMedication) &&
    (value.source === undefined || typeof value.source === "string") &&
    (value.diagnoses === undefined ||
      (Array.isArray(value.diagnoses) &&
        value.diagnoses.every((diagnosis) => typeof diagnosis === "string"))) &&
    (value.general_notes === undefined ||
      typeof value.general_notes === "string")
  );
}

function mapApiProfileToStore(raw: unknown): UserProfile {
  const obj = isRecord(raw) ? raw : {};
  return {
    name: typeof obj.name === "string" ? obj.name : "",
    age: typeof obj.age === "string" ? obj.age : "",
    weight: typeof obj.weight === "string" ? obj.weight : "",
    allergies: Array.isArray(obj.allergies) ? obj.allergies.map(String) : [],
    chronicConditions: Array.isArray(obj.chronic_conditions)
      ? obj.chronic_conditions.map(String)
      : [],
    currentMedicines: Array.isArray(obj.current_medications)
      ? obj.current_medications.map(String)
      : [],
    pregnancyFlag: Boolean(obj.pregnancy_flag),
  };
}

const fetchWithTimeout = async (
  url: string,
  options: RequestInit,
  timeoutMs = 120000,
) => {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      ...options,
      credentials: "include",
      signal: controller.signal,
    });
    clearTimeout(id);
    return response;
  } catch (error: unknown) {
    clearTimeout(id);
    if (error instanceof Error && error.name === "AbortError") {
      throw new Error(`Request timed out after ${timeoutMs / 1000} seconds`);
    }
    throw error;
  }
};

async function fetchWithAuthRetry(
  url: string,
  options: RequestInit,
  timeoutMs = 120000,
): Promise<Response> {
  const first = await fetchWithTimeout(url, options, timeoutMs);
  if (first.status !== 401) {
    return first;
  }
  const refreshed = await fetchWithTimeout(
    `${API_BASE_URL}/v1/auth/refresh`,
    { method: "POST" },
    10000,
  ).catch(() => null);
  if (refreshed && refreshed.ok) {
    return fetchWithTimeout(url, options, timeoutMs);
  }
  return first;
}

async function extractErrorDetail(
  response: Response,
  fallback: string,
): Promise<string> {
  const errorBody: unknown = await response.json().catch(() => null);
  if (isRecord(errorBody)) {
    if (typeof errorBody.detail === "string") return errorBody.detail;
    if (typeof errorBody.error === "string") return errorBody.error;
  }
  return `${fallback} (${response.status})`;
}

// ── Authentication & Profile APIs ─────────────────────────────
export async function registerUser(params: {
  name: string;
  email: string;
  password: string;
}): Promise<AuthUserInfo> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/v1/auth/register`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    15000,
  );
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response, "Registration failed"));
  }
  const data = (await response.json()) as { user: AuthUserInfo };
  return data.user;
}

export async function loginUser(params: {
  email: string;
  password: string;
}): Promise<AuthUserInfo> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/v1/auth/login`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    15000,
  );
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response, "Login failed"));
  }
  const data = (await response.json()) as { user: AuthUserInfo };
  return data.user;
}

export async function logoutUser(): Promise<void> {
  await fetchWithTimeout(
    `${API_BASE_URL}/v1/auth/logout`,
    { method: "POST" },
    10000,
  ).catch(() => null);
}

export async function fetchCurrentUser(): Promise<AuthSessionPayload | null> {
  try {
    const response = await fetchWithAuthRetry(
      `${API_BASE_URL}/v1/auth/me`,
      { method: "GET" },
      10000,
    );
    if (!response.ok) return null;
    const body = (await response.json()) as {
      user: AuthUserInfo;
      profile?: unknown;
    };
    return {
      user: body.user,
      profile: mapApiProfileToStore(body.profile),
    };
  } catch {
    return null;
  }
}

export async function updateMedicalProfile(
  profile: UserProfile,
): Promise<UserProfile> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/profile`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: profile.name,
        age: profile.age,
        weight: profile.weight,
        allergies: profile.allergies,
        chronic_conditions: profile.chronicConditions,
        current_medications: profile.currentMedicines,
        pregnancy_flag: Boolean(profile.pregnancyFlag),
      }),
    },
    15000,
  );
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response, "Failed to save profile"));
  }
  const data = (await response.json()) as { profile: unknown };
  return mapApiProfileToStore(data.profile);
}

export async function fetchDocumentHistory(): Promise<DocumentSummaryItem[]> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/documents`,
    { method: "GET" },
    15000,
  );
  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Failed to load document history"),
    );
  }
  const data = (await response.json()) as { documents?: DocumentSummaryItem[] };
  return data.documents ?? [];
}

export async function fetchDocumentDetail(
  docId: string,
): Promise<DocumentDetailResponse> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/documents/${encodeURIComponent(docId)}`,
    { method: "GET" },
    15000,
  );
  if (!response.ok) {
    throw new Error(await extractErrorDetail(response, "Failed to load document"));
  }
  return (await response.json()) as DocumentDetailResponse;
}

export async function deleteDocument(docId: string): Promise<void> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
    15000,
  );
  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Failed to delete document"),
    );
  }
}

export async function deleteAccount(): Promise<void> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/me`,
    { method: "DELETE" },
    15000,
  );
  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Failed to delete account"),
    );
  }
}

// ── Document Analysis & Chat APIs ─────────────────────────────
export async function extractPrescription(
  file: File,
  useVlm = true,
  geminiConsent = false,
): Promise<PrescriptionExtraction> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("use_vlm", String(useVlm));
  formData.append("gemini_consent", String(geminiConsent));

  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/extract`,
    {
      method: "POST",
      body: formData,
    },
    180000,
  );

  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Prescription extraction failed"),
    );
  }

  const result: unknown = await response.json();
  if (!isPrescriptionExtraction(result)) {
    throw new Error("The extraction API returned an invalid response schema.");
  }
  return result;
}

export async function explainMedicalDocument(params: {
  file?: File | null;
  reportText?: string;
  docType?: string;
  useVlm?: boolean;
}): Promise<ReportExplainResult> {
  const formData = new FormData();
  if (params.file) {
    formData.append("file", params.file);
  }
  if (params.reportText && params.reportText.trim()) {
    formData.append("report_text", params.reportText.trim());
  }
  if (params.docType && params.docType !== "auto") {
    formData.append("doc_type", params.docType);
  }
  formData.append("use_vlm", String(params.useVlm ?? true));

  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/explain-report`,
    {
      method: "POST",
      body: formData,
    },
    180000,
  );

  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Medical document explanation failed"),
    );
  }

  const result: unknown = await response.json();
  if (!isRecord(result) || typeof result.explanation !== "string") {
    throw new Error("The report explanation API returned an invalid response.");
  }
  return result as unknown as ReportExplainResult;
}

export async function askReportFollowup(params: {
  question: string;
  reportText: string;
  documentType: string;
  documentId?: string | null;
  history: ReportChatMessage[];
}): Promise<ReportChatResult> {
  const response = await fetchWithAuthRetry(
    `${API_BASE_URL}/v1/chat`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: params.question,
        report_text: params.reportText,
        document_type: params.documentType,
        document_id: params.documentId ?? null,
        history: params.history.map((m) => ({
          role: m.role,
          content: m.content,
        })),
      }),
    },
    180000,
  );

  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Follow-up chat request failed"),
    );
  }

  const result: unknown = await response.json();
  if (!isRecord(result) || typeof result.answer !== "string") {
    throw new Error("The chat API returned an invalid response.");
  }
  return result as unknown as ReportChatResult;
}

export async function checkBackendHealth(): Promise<BackendHealthStatus | null> {
  const rootUrl = API_BASE_URL.replace(/\/api$/, "");
  try {
    const resp = await fetchWithTimeout(
      `${rootUrl}/health`,
      { method: "GET" },
      3000,
    );
    if (!resp.ok) return null;
    return (await resp.json()) as BackendHealthStatus;
  } catch {
    return null;
  }
}
