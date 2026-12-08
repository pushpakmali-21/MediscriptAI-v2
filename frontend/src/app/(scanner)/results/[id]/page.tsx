"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ExtractedRow } from "@/components/ui/ExtractedRow";
import { ButtonLink } from "@/components/ui/Button";
import { MarkdownReportView } from "@/components/scanner/MarkdownReportView";
import { GlossaryCardList } from "@/components/scanner/GlossaryCardList";
import { ReportChatPanel } from "@/components/scanner/ReportChatPanel";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";

type ResultTab = "explanation" | "glossary" | "medications" | "chat";

const DOC_CATEGORY_LABELS: Record<string, string> = {
  pathology_biopsy: "Pathology & Biopsy Report",
  lab_report: "Laboratory Report",
  radiology: "Radiology / Imaging Report",
  prescription: "Medical Prescription",
  general_clinical: "Clinical Document",
};

export default function ResultsPage() {
  const reportResult = usePrescriptionStore((state) => state.reportResult);
  const extraction = usePrescriptionStore((state) => state.extraction);
  const chatHistory = usePrescriptionStore((state) => state.chatHistory);
  const appendChatMessage = usePrescriptionStore(
    (state) => state.appendChatMessage,
  );
  const uploadedFile = usePrescriptionStore((state) => state.uploadedFile);
  const previewUrl = usePrescriptionStore((state) => state.previewUrl);

  const [activeTab, setActiveTab] = useState<ResultTab>("explanation");
  const [showExtractedText, setShowExtractedText] = useState(false);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  if (!reportResult && !extraction) {
    return (
      <main className="flex-1 bg-paper flex flex-col items-center justify-center px-4 py-16">
        <div className="mx-auto max-w-lg rounded-xl border border-border bg-white p-8 text-center shadow-sm">
          <h1 className="text-xl font-bold text-ink mb-2">
            No document analysis results found
          </h1>
          <p className="text-ink-light mb-6">
            Upload a medical report or prescription to view its plain-English
            explanation and verified glossary.
          </p>
          <ButtonLink href="/scan" variant="primary">
            Upload Document
          </ButtonLink>
        </div>
      </main>
    );
  }

  const medications = reportResult?.medications ?? extraction?.medications ?? [];
  const diagnoses = reportResult?.diagnoses ?? extraction?.diagnoses ?? [];
  const glossaryTerms = reportResult?.glossary_terms ?? [];
  const safetyAlerts = reportResult?.safety_alerts ?? [];
  const docText =
    reportResult?.extracted_text ?? extraction?.extracted_text ?? "";

  const hasLowConfidence = medications.some(
    (m) => m.confidence !== undefined && m.confidence < 0.6,
  );

  return (
    <div className="flex-1 bg-paper pb-20">
      <header className="sticky top-14 z-40 flex items-center justify-between border-b border-border-light bg-paper/90 backdrop-blur-md px-6 py-4">
        <div className="flex items-center justify-between gap-4 max-w-6xl mx-auto w-full flex-wrap">
          <div className="flex items-center gap-4">
            <Link
              href="/scan"
              aria-label="Back to document upload"
              className="rounded-full p-2 transition-colors hover:bg-paper-warm"
            >
              <svg
                width="20"
                height="20"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M19 12H5M12 19l-7-7 7-7" />
              </svg>
            </Link>
            <div>
              <h1 className="text-lg font-bold text-ink">
                {reportResult
                  ? DOC_CATEGORY_LABELS[reportResult.document_type] ??
                    "Document Analysis"
                  : "Prescription Analysis"}
              </h1>
              <p className="text-xs text-ink-muted">
                {reportResult
                  ? `Local ${reportResult.model} · Extracted via ${reportResult.extraction_method} · ${reportResult.page_count} page(s)`
                  : extraction?.source
                    ? `Processed via ${extraction.source}`
                    : "Extracted medical information"}
              </p>
            </div>
          </div>

          <span className="rounded-full bg-success-light px-3 py-1 text-xs font-semibold text-success border border-success/20">
            100% Offline Local RAG
          </span>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl gap-8 p-6 lg:grid-cols-12 items-start mt-4">
        {/* Left column: Original Document / Extracted Text */}
        <section className="flex flex-col gap-3 lg:col-span-5">
          <div className="flex items-center justify-between">
            <h2 className="font-display font-semibold text-xl text-ink">
              Source Document
            </h2>
            {docText && (
              <button
                type="button"
                onClick={() => setShowExtractedText((prev) => !prev)}
                className="text-xs font-semibold text-brand hover:underline"
              >
                {showExtractedText || !previewUrl
                  ? "Show File Preview"
                  : "View Extracted Text"}
              </button>
            )}
          </div>

          <div className="flex min-h-[55vh] items-center justify-center overflow-hidden rounded-xl border border-border bg-white p-4 paper-grain">
            {!showExtractedText &&
            previewUrl &&
            uploadedFile?.type.startsWith("image/") ? (
              /* eslint-disable-next-line @next/next/no-img-element */
              <img
                src={previewUrl}
                alt="Uploaded medical document"
                className="max-h-[70vh] w-full object-contain"
              />
            ) : !showExtractedText &&
              previewUrl &&
              uploadedFile?.type === "application/pdf" ? (
              <iframe
                src={previewUrl}
                title="Uploaded medical report PDF"
                className="h-[70vh] w-full border-0 rounded-lg"
              />
            ) : docText ? (
              <pre className="max-h-[70vh] w-full overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-ink-light p-2">
                {docText}
              </pre>
            ) : (
              <div className="text-center text-ink-muted">
                <p>Preview is unavailable.</p>
              </div>
            )}
          </div>
        </section>

        {/* Right column: Explanation, Glossary, Medications, Chat */}
        <section className="space-y-5 lg:col-span-7">
          {/* Tab Navigation */}
          <div
            className="flex flex-wrap gap-2 border-b border-border-light pb-3"
            role="tablist"
            aria-label="Analysis views"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "explanation"}
              onClick={() => setActiveTab("explanation")}
              className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                activeTab === "explanation"
                  ? "bg-brand text-white"
                  : "bg-white border border-border text-ink-light hover:border-brand"
              }`}
            >
              Plain-English Explanation
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "glossary"}
              onClick={() => setActiveTab("glossary")}
              className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                activeTab === "glossary"
                  ? "bg-brand text-white"
                  : "bg-white border border-border text-ink-light hover:border-brand"
              }`}
            >
              Medical Terms ({glossaryTerms.length})
            </button>

            {medications.length > 0 && (
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "medications"}
                onClick={() => setActiveTab("medications")}
                className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                  activeTab === "medications"
                    ? "bg-brand text-white"
                    : "bg-white border border-border text-ink-light hover:border-brand"
                }`}
              >
                Medications ({medications.length})
              </button>
            )}

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "chat"}
              onClick={() => setActiveTab("chat")}
              className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                activeTab === "chat"
                  ? "bg-brand text-white"
                  : "bg-white border border-border text-ink-light hover:border-brand"
              }`}
            >
              Ask AI ({chatHistory.length})
            </button>
          </div>

          {/* Safety Alerts Banner */}
          {safetyAlerts.length > 0 && (
            <div
              className="rounded-xl border border-signal bg-signal-light p-4 text-sm text-signal-dark space-y-1.5"
              role="alert"
            >
              <p className="font-semibold">Safety Alerts Detected</p>
              <ul className="list-disc pl-5 space-y-1">
                {safetyAlerts.map((alert, idx) => (
                  <li key={idx}>{alert.message}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Tab 1: Plain-English Explanation */}
          {activeTab === "explanation" && (
            <div className="space-y-5">
              {reportResult ? (
                <div className="rounded-xl border border-border bg-white p-6 shadow-xs">
                  <MarkdownReportView content={reportResult.explanation} />
                </div>
              ) : (
                <div className="rounded-xl border border-border bg-white p-6 shadow-xs space-y-4">
                  <p className="text-sm text-ink-light">
                    View extracted medicines in the Medications tab.
                  </p>
                </div>
              )}

              {diagnoses.length > 0 && (
                <section className="rounded-xl border border-border bg-white p-5 shadow-xs">
                  <h3 className="mb-2 font-display text-base font-bold text-ink">
                    Detected Conditions &amp; Diagnoses
                  </h3>
                  <ul className="list-inside list-disc space-y-1 text-sm text-ink-light">
                    {diagnoses.map((d, index) => (
                      <li key={`${d}-${index}`}>{d}</li>
                    ))}
                  </ul>
                </section>
              )}

              {/* Educational Disclaimer */}
              <div className="rounded-xl border border-border-light bg-paper-warm p-4 text-xs leading-relaxed text-ink-light">
                <strong className="text-ink">Medical Disclaimer: </strong>
                {reportResult?.disclaimer ??
                  "This explanation is for educational purposes only and does not replace professional medical advice. Always consult your physician or oncologist."}
              </div>
            </div>
          )}

          {/* Tab 2: Medical Terms Glossary */}
          {activeTab === "glossary" && (
            <GlossaryCardList terms={glossaryTerms} />
          )}

          {/* Tab 3: Medications */}
          {activeTab === "medications" && (
            <div className="space-y-4">
              {hasLowConfidence && (
                <div
                  className="rounded-lg border p-4 bg-signal-light border-signal text-signal-dark text-sm"
                  role="alert"
                >
                  <p className="font-semibold mb-1">Please verify carefully</p>
                  <p>
                    One or more items had low OCR confidence. Double-check against
                    your original prescription.
                  </p>
                </div>
              )}
              {medications.map((medication, index) => (
                <ExtractedRow
                  key={`${medication.medicine_name ?? "medication"}-${index}`}
                  medicineName={medication.medicine_name || "Unknown"}
                  dosage={medication.dosage || "N/A"}
                  frequency={medication.frequency || "0-0-0"}
                  duration={medication.duration || "N/A"}
                  instructions={
                    medication.instructions || "No specific instructions"
                  }
                  confidence={medication.confidence}
                  ragContext={medication.rag_context}
                />
              ))}
            </div>
          )}

          {/* Tab 4: Grounded Follow-Up Chat */}
          {activeTab === "chat" && (
            <ReportChatPanel
              reportText={docText}
              documentType={reportResult?.document_type ?? "general_clinical"}
              documentId={reportResult?.document_id ?? undefined}
              messages={chatHistory}
              onAppendMessage={appendChatMessage}
            />
          )}

          <div className="flex gap-4 pt-4 border-t border-border-light">
            <ButtonLink href="/dashboard" variant="secondary" className="w-full">
              Dashboard
            </ButtonLink>
            <ButtonLink href="/scan" variant="primary" className="w-full">
              Analyze Another Document
            </ButtonLink>
          </div>
        </section>
      </main>
    </div>
  );
}
