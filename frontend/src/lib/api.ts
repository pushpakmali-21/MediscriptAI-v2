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

export async function extractPrescription(
  file: File,
  useVlm = true,
): Promise<PrescriptionExtraction> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("use_vlm", String(useVlm));

  const response = await fetchWithTimeout(
    `${API_BASE_URL}/v1/extract`,
    {
      method: "POST",
      body: formData,
    },
    120000,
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

  const response = await fetchWithTimeout(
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
  history: ReportChatMessage[];
}): Promise<ReportChatResult> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/v1/chat`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: params.question,
        report_text: params.reportText,
        document_type: params.documentType,
        history: params.history.map((m) => ({
          role: m.role,
          content: m.content,
        })),
      }),
    },
    120000,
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
