import { useUserStore, type AuthUserInfo, type UserProfile } from "@/store/useUserStore";

export interface SourceSpan {
  page: number;
  start_char?: number | null;
  end_char?: number | null;
  snippet: string;
  confidence?: number | null;
  extraction_source?: string | null;
  vlm_derived?: boolean;
}

export interface ReportStatement {
  statement: string;
  source_label: "from_report" | "from_verified_sources" | "not_available";
  source_span?: SourceSpan | null;
  chunk_id?: string | null;
}

export interface CitedContextStatement {
  statement: string;
  source_label: "from_verified_sources";
  chunk_id: string;
  source_title?: string | null;
  source_url?: string | null;
}

export interface ExtractedValueTrace {
  field_type: "medication" | "strength" | "frequency" | "date" | "lab_value";
  name: string;
  value: string;
  unit?: string | null;
  raw_text: string;
  source_span: SourceSpan;
  confidence: number;
  extraction_source: string;
  vlm_derived: boolean;
  needs_verification: boolean;
  verification_prompt?: string | null;
}

export interface SafetyMetadata {
  prompt_version: string;
  ocr_verify_threshold: number;
  interaction_db: {
    interactions_count: number;
    allergy_classes_count: number;
    total_rules: number;
  };
  is_exhaustive: boolean;
}

export interface ExtractedMedication {
  medicine_name?: string;
  generic_name?: string;
  dosage?: string;
  frequency?: string;
  duration?: string;
  instructions?: string;
  rag_context?: string;
  confidence?: number;
  source_span?: SourceSpan | null;
  extraction_source?: string;
  vlm_derived?: boolean;
  needs_review?: boolean;
  needs_verification?: boolean;
  verification_prompt?: string | null;
  excluded_from_interactions?: boolean;
  manually_verified?: boolean;
  safety?: {
    tier?: string;
    explain?: string;
    inform?: { text?: string; citations?: string[] };
    excluded_from_interactions?: boolean;
    verification_required?: boolean;
    verification_message?: string;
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
  extracted_traces?: ExtractedValueTrace[];
  ocr_confidence?: number | null;
  vlm_used?: boolean;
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
  chunk_id?: string | null;
  term: string;
  domain: string;
  plain_explanation: string;
  context_in_report?: string | null;
  source_title: string;
  publisher?: string | null;
  source_url?: string | null;
  source_version?: string | null;
  retrieved_at?: string | null;
  kb_version?: string | null;
  relevance_score: number;
}

export interface RetrievedSourceChunk {
  chunk_id: string;
  source_id?: string | null;
  source_title: string;
  publisher?: string | null;
  source_url?: string | null;
  source_version?: string | null;
  retrieved_at?: string | null;
  kb_version?: string | null;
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
  kb_version?: string | null;
  prompt_version?: string;
  source: string;
  model: string;
  document_type: DocumentCategory;
  extraction_method: string;
  page_count: number;
  ocr_confidence?: number | null;
  vlm_used?: boolean;
  text_preview: string;
  extracted_text: string;
  explanation: string;
  report_says?: ReportStatement[];
  general_context?: CitedContextStatement[];
  not_found_in_sources?: string[];
  uncertainties?: string[];
  questions_for_doctor?: string[];
  extracted_traces?: ExtractedValueTrace[];
  numeric_cross_check_warnings?: string[];
  injection_detected?: boolean;
  output_contract_error?: boolean;
  glossary_terms: GlossaryTermExplanation[];
  retrieved_sources: RetrievedSourceChunk[];
  medications: ExtractedMedication[];
  diagnoses: string[];
  safety_alerts: SafetyAlertItem[];
  citation_integrity_downgraded?: boolean;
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
  kb_version?: string | null;
  safety_tier: SafetyTier;
  answer: string;
  retrieved_sources: RetrievedSourceChunk[];
  citation_integrity_downgraded?: boolean;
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

const CONFIGURED_API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api"
).replace(/\/+$/, "");

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1"]);

/**
 * Keep loopback API requests on the same hostname as the browser page
 * (`localhost` vs `127.0.0.1`) so `SameSite=Lax` auth cookies are sent.
 */
export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    try {
      const parsed = new URL(CONFIGURED_API_BASE_URL);
      const pageHost = window.location.hostname;
      if (
        LOOPBACK_HOSTS.has(parsed.hostname) &&
        LOOPBACK_HOSTS.has(pageHost) &&
        parsed.hostname !== pageHost
      ) {
        parsed.hostname = pageHost;
        return parsed.toString().replace(/\/+$/, "");
      }
    } catch {
      // Keep configured URL if relative or non-standard.
    }
  }
  return CONFIGURED_API_BASE_URL;
}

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
    lactationFlag: Boolean(obj.lactation_flag),
    updatedAt: typeof obj.updated_at === "string" ? obj.updated_at : null,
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

let inflightRefresh: Promise<boolean> | null = null;
let inflightCurrentUser: Promise<AuthSessionPayload | null> | null = null;

async function refreshAuthSession(): Promise<boolean> {
  if (!inflightRefresh) {
    inflightRefresh = fetchWithTimeout(
      `${getApiBaseUrl()}/v1/auth/refresh`,
      { method: "POST" },
      10000,
    )
      .then((res) => {
        if (res.ok) return true;
        if (res.status === 401) {
          useUserStore.getState().logout();
        }
        return false;
      })
      .catch(() => false)
      .finally(() => {
        inflightRefresh = null;
      });
  }
  return inflightRefresh;
}

async function fetchWithAuthRetry(
  url: string,
  options: RequestInit,
  timeoutMs = 120000,
): Promise<Response> {
  const first = await fetchWithTimeout(url, options, timeoutMs);
  if (first.status !== 401) {
    return first;
  }
  const refreshed = await refreshAuthSession();
  if (refreshed) {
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
    `${getApiBaseUrl()}/v1/auth/register`,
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
    `${getApiBaseUrl()}/v1/auth/login`,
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
    `${getApiBaseUrl()}/v1/auth/logout`,
    { method: "POST" },
    10000,
  ).catch(() => null);
}

export async function fetchCurrentUser(): Promise<AuthSessionPayload | null> {
  if (!inflightCurrentUser) {
    inflightCurrentUser = (async () => {
      try {
        const response = await fetchWithAuthRetry(
          `${getApiBaseUrl()}/v1/auth/me`,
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
      } finally {
        inflightCurrentUser = null;
      }
    })();
  }
  return inflightCurrentUser;
}

export async function updateMedicalProfile(
  profile: UserProfile,
): Promise<UserProfile> {
  const response = await fetchWithAuthRetry(
    `${getApiBaseUrl()}/v1/profile`,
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
        lactation_flag: Boolean(profile.lactationFlag),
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
    `${getApiBaseUrl()}/v1/documents`,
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
    `${getApiBaseUrl()}/v1/documents/${encodeURIComponent(docId)}`,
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
    `${getApiBaseUrl()}/v1/documents/${encodeURIComponent(docId)}`,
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
    `${getApiBaseUrl()}/v1/me`,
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
    `${getApiBaseUrl()}/v1/extract`,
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
    `${getApiBaseUrl()}/v1/explain-report`,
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
    `${getApiBaseUrl()}/v1/chat`,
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
  const rootUrl = getApiBaseUrl().replace(/\/api$/, "");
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

export async function fetchSafetyMetadata(): Promise<SafetyMetadata | null> {
  try {
    const resp = await fetchWithTimeout(
      `${getApiBaseUrl()}/v1/safety-metadata`,
      { method: "GET" },
      4000,
    );
    if (!resp.ok) return null;
    return (await resp.json()) as SafetyMetadata;
  } catch {
    return null;
  }
}

export async function verifyExtractedMedication(params: {
  documentId: string;
  index: number;
  medicineName?: string;
  dosage?: string;
  frequency?: string;
}): Promise<{
  medications: ExtractedMedication[];
  safety_alerts: SafetyAlertItem[];
}> {
  const response = await fetchWithAuthRetry(
    `${getApiBaseUrl()}/v1/documents/${encodeURIComponent(params.documentId)}/verify-medication`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        index: params.index,
        medicine_name: params.medicineName,
        dosage: params.dosage,
        frequency: params.frequency,
      }),
    },
    15000,
  );
  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Failed to verify medication"),
    );
  }
  return (await response.json()) as {
    medications: ExtractedMedication[];
    safety_alerts: SafetyAlertItem[];
  };
}

export async function recheckDocumentSafety(docId: string): Promise<{
  medications: ExtractedMedication[];
  safety_alerts: SafetyAlertItem[];
}> {
  const response = await fetchWithAuthRetry(
    `${getApiBaseUrl()}/v1/documents/${encodeURIComponent(docId)}/recheck-safety`,
    {
      method: "POST",
    },
    15000,
  );
  if (!response.ok) {
    throw new Error(
      await extractErrorDetail(response, "Failed to re-check safety alerts"),
    );
  }
  return (await response.json()) as {
    medications: ExtractedMedication[];
    safety_alerts: SafetyAlertItem[];
  };
}
