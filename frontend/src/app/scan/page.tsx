"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "framer-motion";
import {
  checkBackendHealth,
  explainMedicalDocument,
  type BackendHealthStatus,
} from "@/lib/api";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";
import { useUserStore } from "@/store/useUserStore";
import { Button } from "@/components/ui/Button";
import { CapabilitiesPanel } from "@/components/scanner/CapabilitiesPanel";

const MAX_FILE_SIZE_MB = 15;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const ALLOWED_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "application/pdf",
  "text/plain",
];

type DocMode = "auto" | "pathology_biopsy" | "lab_report" | "radiology" | "prescription";
type InputMode = "file" | "text";

const DOC_MODE_OPTIONS: Array<{ value: DocMode; label: string; hint: string }> = [
  { value: "auto", label: "Auto-Detect", hint: "Reports & Prescriptions" },
  { value: "pathology_biopsy", label: "Biopsy / Cancer", hint: "Pathology reports" },
  { value: "lab_report", label: "Lab Results", hint: "Blood, CBC, PSA, HbA1c" },
  { value: "radiology", label: "Scan / Imaging", hint: "CT, MRI, X-ray, USG" },
  { value: "prescription", label: "Prescription", hint: "Handwritten or printed Rx" },
];

export default function ScanPage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [pastedText, setPastedText] = useState("");
  const [inputMode, setInputMode] = useState<InputMode>("file");
  const [docMode, setDocMode] = useState<DocMode>("auto");
  const [useVlm, setUseVlm] = useState(true);
  const [isDragging, setIsDragging] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingError, setProcessingError] = useState<string | null>(null);
  const [health, setHealth] = useState<BackendHealthStatus | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const previewTransferredRef = useRef(false);
  const router = useRouter();
  const setReportResult = usePrescriptionStore((state) => state.setReportResult);
  const { isAuthenticated, isAuthChecked, profile } = useUserStore();

  const activeProfileChecks: string[] = [];
  if (profile?.allergies?.length) {
    activeProfileChecks.push(
      `${profile.allergies.length} ${profile.allergies.length === 1 ? "allergy" : "allergies"}`,
    );
  }
  if (profile?.currentMedicines?.length) {
    activeProfileChecks.push(
      `${profile.currentMedicines.length} current ${profile.currentMedicines.length === 1 ? "med" : "meds"}`,
    );
  }
  if (profile?.chronicConditions?.length) {
    activeProfileChecks.push(
      `${profile.chronicConditions.length} ${profile.chronicConditions.length === 1 ? "condition" : "conditions"}`,
    );
  }
  if (profile?.pregnancyFlag) activeProfileChecks.push("Pregnancy");
  if (profile?.lactationFlag) activeProfileChecks.push("Lactation");
  const ageNum = profile?.age ? Number(profile.age) : NaN;
  if (Number.isFinite(ageNum) && ageNum < 18) activeProfileChecks.push("Pediatric age");
  if (Number.isFinite(ageNum) && ageNum >= 65) activeProfileChecks.push("Age 65+");

  useEffect(() => {
    checkBackendHealth().then((info) => {
      if (info) setHealth(info);
    });
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl && !previewTransferredRef.current) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSetFile(e.dataTransfer.files[0]);
    }
  };

  const validateAndSetFile = (selectedFile: File) => {
    setProcessingError(null);
    const lowerName = selectedFile.name.toLowerCase();
    const validExtension = /\.(jpg|jpeg|png|webp|pdf|txt|md)$/.test(lowerName);

    if (!ALLOWED_TYPES.includes(selectedFile.type) && !validExtension) {
      setProcessingError(
        "Please upload a valid JPG, PNG, PDF, or TXT medical document.",
      );
      return;
    }

    if (selectedFile.size > MAX_FILE_SIZE_BYTES) {
      setProcessingError(
        `File is too large. Maximum size is ${MAX_FILE_SIZE_MB}MB.`,
      );
      return;
    }

    setFile(selectedFile);
    previewTransferredRef.current = false;
    setPreviewUrl(URL.createObjectURL(selectedFile));
  };

  const clearSelection = () => {
    setFile(null);
    setPreviewUrl(null);
    setProcessingError(null);
  };

  const startAnalysis = async () => {
    if (inputMode === "file" && !file) return;
    if (inputMode === "text" && !pastedText.trim()) {
      setProcessingError("Please paste medical report or prescription text first.");
      return;
    }

    setIsProcessing(true);
    setProcessingError(null);

    try {
      const result = await explainMedicalDocument({
        file: inputMode === "file" ? file : null,
        reportText: inputMode === "text" ? pastedText : undefined,
        docType: docMode,
        useVlm,
      });

      previewTransferredRef.current = true;
      setReportResult(
        result,
        inputMode === "file" ? file : null,
        inputMode === "file" ? previewUrl : null,
      );
      router.push(`/results/${result.document_id || crypto.randomUUID()}`);
    } catch (error) {
      setProcessingError(
        error instanceof Error
          ? error.message
          : "Local medical analysis failed. Ensure backend and Ollama are running.",
      );
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <div className="flex-1 bg-paper">
      <div className="container mx-auto px-4 py-10 max-w-3xl">
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-2 rounded-full border border-border bg-white px-3 py-1 text-xs font-medium text-ink-light mb-4">
            <span
              className={`h-2 w-2 rounded-full ${
                health?.ollama?.available ? "bg-success" : "bg-ink-muted"
              }`}
              aria-hidden="true"
            />
            {health?.ollama?.available
              ? `100% Local Offline AI Ready (${health.ollama.model} + ${health.ollama.vlm_model ?? "qwen3.5:4b"})`
              : "100% Local Offline AI (Ollama Gemma + Medical RAG)"}
          </div>

          <h1 className="font-display text-3xl sm:text-4xl font-bold text-ink mb-3">
            Upload Prescription or Medical Report
          </h1>
          <p className="text-ink-light max-w-xl mx-auto text-sm sm:text-base">
            Upload a biopsy/cancer report, blood test, imaging scan, or handwritten
            prescription. All processing runs locally on your machine using Ollama and
            verified medical references.
          </p>
          {isAuthChecked && !isAuthenticated && (
            <div className="mt-4 mx-auto max-w-xl rounded-lg border border-brand/30 bg-brand-light px-4 py-3 text-xs text-brand-dark">
              Sign in required to analyze documents.{" "}
              <Link href="/login" className="font-semibold underline">
                Sign in
              </Link>{" "}
              or{" "}
              <Link href="/register" className="font-semibold underline">
                create an account
              </Link>
              .
            </div>
          )}
          {isAuthChecked && isAuthenticated && (
            <div
              data-testid="scan-profile-status"
              className="mt-4 mx-auto max-w-xl rounded-lg border border-border bg-white px-4 py-2.5 text-xs text-ink-light flex flex-wrap items-center justify-between gap-2"
            >
              <span>
                {activeProfileChecks.length > 0 ? (
                  <>
                    <strong className="text-ink">Profile safety checks active:</strong>{" "}
                    {activeProfileChecks.join(" · ")}
                  </>
                ) : (
                  "No medical profile details saved yet — only document drug-drug checks will run."
                )}
              </span>
              <Link
                href="/profile"
                className="font-semibold text-brand hover:underline shrink-0"
              >
                {activeProfileChecks.length > 0 ? "Edit Profile" : "Complete Medical Profile"}
              </Link>
            </div>
          )}
        </div>

        {/* Document Type Selector */}
        <div className="mb-5 flex flex-wrap justify-center gap-2" role="group" aria-label="Document type">
          {DOC_MODE_OPTIONS.map((opt) => {
            const active = docMode === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => setDocMode(opt.value)}
                className={`rounded-lg border px-3 py-1.5 text-left transition-colors ${
                  active
                    ? "border-brand bg-brand-light text-brand-dark"
                    : "border-border bg-white text-ink-light hover:border-brand/50"
                }`}
              >
                <span className="block text-xs font-semibold">{opt.label}</span>
                <span className="block text-[11px] opacity-80">{opt.hint}</span>
              </button>
            );
          })}
        </div>

        <div className="bg-white rounded-2xl shadow-sm border border-border p-6 md:p-8 relative">
          {/* Input Mode Switch */}
          <div className="mb-6 flex items-center justify-between flex-wrap gap-3 border-b border-border-light pb-4">
            <div className="inline-flex rounded-lg bg-paper-warm p-1 border border-border-light">
              <button
                type="button"
                onClick={() => {
                  setInputMode("file");
                  setProcessingError(null);
                }}
                className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                  inputMode === "file"
                    ? "bg-white text-ink shadow-xs"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                Upload PDF / Image
              </button>
              <button
                type="button"
                onClick={() => {
                  setInputMode("text");
                  setProcessingError(null);
                }}
                className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                  inputMode === "text"
                    ? "bg-white text-ink shadow-xs"
                    : "text-ink-muted hover:text-ink"
                }`}
              >
                Paste Report Text
              </button>
            </div>

            <label className="flex items-center gap-2 text-xs text-ink-light cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useVlm}
                onChange={(e) => setUseVlm(e.target.checked)}
                className="rounded border-border text-brand focus:ring-brand"
              />
              Use local Vision AI (qwen3.5:4b) for handwriting &amp; scans
            </label>
          </div>

          {processingError && !file && inputMode === "file" && (
            <div
              className="mb-6 p-4 rounded-lg bg-signal-light border border-signal text-signal-dark text-sm"
              role="alert"
            >
              {processingError}
            </div>
          )}

          {inputMode === "text" ? (
            <div className="space-y-4">
              <label htmlFor="paste-report-textarea" className="block text-sm font-medium text-ink">
                Paste biopsy, pathology, lab, or prescription text
              </label>
              <textarea
                id="paste-report-textarea"
                rows={9}
                value={pastedText}
                onChange={(e) => setPastedText(e.target.value)}
                placeholder="Paste your medical report text here (e.g., Surgical Pathology Report, CBC results, MRI impression, or prescription notes)..."
                className="w-full rounded-xl border border-border bg-paper p-4 text-sm text-ink placeholder:text-ink-muted focus:border-brand focus:outline-none font-mono"
                disabled={isProcessing}
              />

              {processingError && (
                <div
                  className="p-4 rounded-lg bg-signal-light border border-signal text-signal-dark text-sm"
                  role="alert"
                >
                  {processingError}
                </div>
              )}

              {isProcessing ? (
                <div className="py-4 flex flex-col items-center text-center">
                  <div className="w-9 h-9 border-4 border-border border-t-brand rounded-full animate-spin mb-3" />
                  <p className="text-sm font-semibold text-ink">
                    Simplifying with local Gemma 7B &amp; medical glossary...
                  </p>
                </div>
              ) : (
                <Button
                  onClick={startAnalysis}
                  variant="primary"
                  className="w-full"
                  disabled={!pastedText.trim()}
                >
                  Explain Document Locally
                </Button>
              )}
            </div>
          ) : (
            <AnimatePresence mode="wait">
              {!file ? (
                <motion.div
                  key="upload-zone"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className={`relative border-2 border-dashed rounded-xl p-12 flex flex-col items-center justify-center transition-colors ${
                    isDragging
                      ? "border-brand bg-brand-light"
                      : "border-border bg-paper hover:bg-paper-warm cursor-pointer"
                  }`}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  aria-label="Drag and drop or click to upload file"
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      fileInputRef.current?.click();
                    }
                  }}
                >
                  <div className="w-14 h-14 bg-brand-light text-brand rounded-full flex items-center justify-center mb-6">
                    <svg
                      width="24"
                      height="24"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="17 8 12 3 7 8" />
                      <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                  </div>
                  <h3 className="text-lg font-semibold text-ink mb-2">
                    Drag &amp; Drop your medical document here
                  </h3>
                  <p className="text-ink-muted mb-6 text-center max-w-sm text-sm">
                    Supports PDF reports, JPG/PNG photos of handwritten prescriptions, or
                    TXT files up to {MAX_FILE_SIZE_MB}MB.
                  </p>

                  <Button
                    variant="secondary"
                    onClick={(e) => {
                      e.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    Browse Files
                  </Button>

                  <input
                    type="file"
                    ref={fileInputRef}
                    className="hidden"
                    accept="image/jpeg,image/png,image/webp,application/pdf,text/plain,.txt,.md"
                    onChange={(e) => {
                      if (e.target.files && e.target.files[0]) {
                        validateAndSetFile(e.target.files[0]);
                      }
                    }}
                    aria-hidden="true"
                  />
                </motion.div>
              ) : (
                <motion.div
                  key="preview-zone"
                  initial={{ opacity: 0, scale: 0.98 }}
                  animate={{ opacity: 1, scale: 1 }}
                  className="flex flex-col items-center"
                >
                  <div className="relative w-full max-w-md aspect-[3/4] bg-paper-warm rounded-xl overflow-hidden border border-border mb-6 shadow-sm">
                    {previewUrl && file.type.startsWith("image/") ? (
                      /* eslint-disable-next-line @next/next/no-img-element */
                      <img
                        src={previewUrl}
                        alt="Document preview"
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <div className="w-full h-full flex flex-col items-center justify-center text-ink-muted bg-white p-6">
                        <svg
                          width="48"
                          height="48"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.5"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          className="mb-4"
                        >
                          <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z" />
                          <polyline points="14 2 14 8 20 8" />
                        </svg>
                        <span className="font-medium text-ink px-4 text-center break-all">
                          {file.name}
                        </span>
                        <span className="text-sm mt-1">
                          {(file.size / 1024 / 1024).toFixed(2)} MB
                        </span>
                      </div>
                    )}

                    {!isProcessing && (
                      <button
                        onClick={clearSelection}
                        aria-label="Remove selected file"
                        className="absolute top-4 right-4 p-2 bg-ink/70 hover:bg-ink text-white rounded-full backdrop-blur-md transition-colors"
                      >
                        <svg
                          width="18"
                          height="18"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        >
                          <line x1="18" y1="6" x2="6" y2="18" />
                          <line x1="6" y1="6" x2="18" y2="18" />
                        </svg>
                      </button>
                    )}
                  </div>

                  {isProcessing ? (
                    <div className="w-full max-w-md flex flex-col items-center text-center">
                      <div className="w-10 h-10 border-4 border-border border-t-brand rounded-full animate-spin mb-4" />
                      <h3 className="text-lg font-semibold text-ink mb-1">
                        Analyzing Document Locally
                      </h3>
                      <p className="text-ink-light text-sm animate-pulse">
                        Extracting text, retrieving medical definitions, and generating
                        plain-English explanation with Gemma 7B...
                      </p>
                    </div>
                  ) : (
                    <>
                      {processingError && (
                        <div
                          className="mb-6 w-full max-w-md p-4 rounded-lg bg-signal-light border border-signal text-signal-dark text-sm flex gap-2 text-left"
                          role="alert"
                        >
                          <span>{processingError}</span>
                        </div>
                      )}
                      <div className="flex gap-4 w-full max-w-md">
                        <Button
                          onClick={clearSelection}
                          variant="ghost"
                          className="flex-1"
                        >
                          Cancel
                        </Button>
                        <Button
                          onClick={startAnalysis}
                          variant="primary"
                          className="flex-1"
                        >
                          Begin Local Analysis
                        </Button>
                      </div>
                    </>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          )}
        </div>

        <div className="mt-6 text-sm text-ink-muted text-center max-w-xl mx-auto">
          <p>
            <strong>100% Offline Privacy:</strong> Your medical reports and
            prescriptions stay entirely on your local device. Nothing is sent to
            external cloud LLM APIs.
          </p>
        </div>

        <div className="mt-6">
          <CapabilitiesPanel />
        </div>
      </div>
    </div>
  );
}
