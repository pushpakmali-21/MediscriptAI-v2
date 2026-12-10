"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  recheckDocumentSafety,
  updateMedicalProfile,
  verifyExtractedMedication,
} from "@/lib/api";
import { CapabilitiesPanel } from "@/components/scanner/CapabilitiesPanel";
import { ExtractedRow } from "@/components/ui/ExtractedRow";
import { ButtonLink } from "@/components/ui/Button";
import { MarkdownReportView } from "@/components/scanner/MarkdownReportView";
import { GlossaryCardList } from "@/components/scanner/GlossaryCardList";
import { ReportChatPanel } from "@/components/scanner/ReportChatPanel";
import { SourceChip } from "@/components/scanner/SourceChip";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";
import { useUserStore } from "@/store/useUserStore";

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
  const setReportResult = usePrescriptionStore((state) => state.setReportResult);
  const setExtraction = usePrescriptionStore((state) => state.setExtraction);
  const uploadedFile = usePrescriptionStore((state) => state.uploadedFile);
  const previewUrl = usePrescriptionStore((state) => state.previewUrl);
  const { profile, setProfile, isAuthenticated } = useUserStore();

  const [activeTab, setActiveTab] = useState<ResultTab>("explanation");
  const [showExtractedText, setShowExtractedText] = useState(false);
  const [verifyingIdx, setVerifyingIdx] = useState<number | null>(null);
  const [isRecheckingSafety, setIsRecheckingSafety] = useState(false);
  const [addingMedIdx, setAddingMedIdx] = useState<number | null>(null);
  const [profileNotice, setProfileNotice] = useState<string | null>(null);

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
  const retrievedSources = reportResult?.retrieved_sources ?? [];
  const safetyAlerts = reportResult?.safety_alerts ?? [];
  const reportSays = reportResult?.report_says ?? [];
  const extractedTraces =
    reportResult?.extracted_traces ?? extraction?.extracted_traces ?? [];
  const docText =
    reportResult?.extracted_text ?? extraction?.extracted_text ?? "";

  const hasLowConfidence = medications.some(
    (m) =>
      !m.manually_verified &&
      (m.needs_verification ||
        m.needs_review ||
        (m.confidence !== undefined && m.confidence < 0.75)),
  );

  const activeDocId = reportResult?.document_id ?? extraction?.document_id ?? null;

  const hasAnyProfileSafetyContext = Boolean(
    profile?.allergies?.length ||
      profile?.chronicConditions?.length ||
      profile?.currentMedicines?.length ||
      profile?.pregnancyFlag ||
      profile?.lactationFlag ||
      (profile?.age &&
        (Number(profile.age) < 18 || Number(profile.age) >= 65)),
  );
  const currentMedSet = new Set(
    (profile?.currentMedicines ?? []).map((m) => m.trim().toLowerCase()),
  );

  const handleRecheckSafety = async () => {
    if (!activeDocId) return;
    setIsRecheckingSafety(true);
    setProfileNotice(null);
    try {
      const updated = await recheckDocumentSafety(activeDocId);
      if (reportResult) {
        setReportResult(
          {
            ...reportResult,
            medications: updated.medications,
            safety_alerts: updated.safety_alerts,
          },
          uploadedFile,
          previewUrl,
        );
      } else if (extraction) {
        setExtraction(
          {
            ...extraction,
            medications: updated.medications,
          },
          uploadedFile,
          previewUrl,
        );
      }
      setProfileNotice("Safety alerts refreshed against your current Medical Profile.");
    } catch (err) {
      setProfileNotice(
        err instanceof Error ? err.message : "Could not refresh safety alerts.",
      );
    } finally {
      setIsRecheckingSafety(false);
    }
  };

  const handleAddMedicationToProfile = async (idx: number, medName: string) => {
    if (!profile || !medName.trim()) return;
    setAddingMedIdx(idx);
    setProfileNotice(null);
    try {
      const cleaned = medName.trim();
      const existing = profile.currentMedicines ?? [];
      if (existing.some((m) => m.trim().toLowerCase() === cleaned.toLowerCase())) {
        return;
      }
      const updatedProfile = await updateMedicalProfile({
        ...profile,
        currentMedicines: [...existing, cleaned],
      });
      setProfile(updatedProfile);
      setProfileNotice(`Added ${cleaned} to your Medical Profile.`);
    } catch (err) {
      setProfileNotice(
        err instanceof Error ? err.message : "Could not update Medical Profile.",
      );
    } finally {
      setAddingMedIdx(null);
    }
  };

  const handleConfirmMedication = async (idx: number) => {
    if (!activeDocId) return;
    const target = medications[idx];
    setVerifyingIdx(idx);
    try {
      const updated = await verifyExtractedMedication({
        documentId: activeDocId,
        index: idx,
        medicineName: target?.medicine_name,
        dosage: target?.dosage,
        frequency: target?.frequency,
      });
      if (reportResult) {
        setReportResult(
          {
            ...reportResult,
            medications: updated.medications,
            safety_alerts: updated.safety_alerts,
          },
          uploadedFile,
          previewUrl,
        );
      } else if (extraction) {
        setExtraction(
          {
            ...extraction,
            medications: updated.medications,
          },
          uploadedFile,
          previewUrl,
        );
      }
    } catch {
      // Allow user to retry confirmation without losing page state
    } finally {
      setVerifyingIdx(null);
    }
  };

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
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-semibold">Safety Alerts Detected</p>
                {activeDocId && medications.length > 0 && (
                  <button
                    type="button"
                    disabled={isRecheckingSafety}
                    onClick={handleRecheckSafety}
                    className="rounded border border-signal/40 bg-white px-2.5 py-1 text-[11px] font-semibold text-signal-dark hover:bg-paper-warm disabled:opacity-50"
                  >
                    {isRecheckingSafety
                      ? "Re-checking..."
                      : "Re-check with Profile"}
                  </button>
                )}
              </div>
              <ul className="list-disc pl-5 space-y-1">
                {safetyAlerts.map((alert, idx) => (
                  <li key={idx}>{alert.message}</li>
                ))}
              </ul>
            </div>
          )}

          {medications.length > 0 && isAuthenticated && !hasAnyProfileSafetyContext && (
            <div
              role="status"
              className="rounded-xl border border-border bg-paper-warm px-4 py-3 text-xs text-ink-light flex flex-wrap items-center justify-between gap-2"
            >
              <span>
                Only interactions between medicines on this prescription were
                checked. Add allergies, current medications, or
                pregnancy/lactation flags in your Medical Profile for
                personalized checks.
              </span>
              <Link
                href="/profile"
                className="font-semibold text-brand hover:underline shrink-0"
              >
                Update Medical Profile
              </Link>
            </div>
          )}

          {profileNotice && (
            <div
              role="status"
              className="rounded-lg border border-brand/25 bg-brand-light px-3.5 py-2 text-xs text-brand-dark"
            >
              {profileNotice}
            </div>
          )}

          {/* Tab 1: Plain-English Explanation */}
          {activeTab === "explanation" && (
            <div className="space-y-5">
              {reportResult ? (
                <div className="rounded-xl border border-border bg-white p-6 shadow-xs space-y-4">
                  {reportResult.citation_integrity_downgraded && (
                    <div
                      role="status"
                      className="rounded-lg border border-signal bg-signal-light px-3.5 py-2.5 text-xs text-signal-dark"
                    >
                      Some generated references could not be matched to verified knowledge-base sources and were removed for accuracy.
                    </div>
                  )}
                  {reportResult.output_contract_error && (
                    <div
                      role="status"
                      className="rounded-lg border border-signal bg-signal-light px-3.5 py-2.5 text-xs text-signal-dark"
                    >
                      Partial safe summary shown because full structured validation did not complete cleanly. Please review your original snippets below.
                    </div>
                  )}
                  {reportResult.injection_detected && (
                    <div
                      role="status"
                      className="rounded-lg border border-border bg-paper-warm px-3.5 py-2.5 text-xs text-ink-light"
                    >
                      Hidden formatting or instruction-like text in this document was neutralized before analysis.
                    </div>
                  )}
                  <MarkdownReportView content={reportResult.explanation} />
                </div>
              ) : (
                <div className="rounded-xl border border-border bg-white p-6 shadow-xs space-y-4">
                  <p className="text-sm text-ink-light">
                    View extracted medicines in the Medications tab.
                  </p>
                </div>
              )}

              {(reportSays.length > 0 || extractedTraces.length > 0) && (
                <section className="rounded-xl border border-border bg-white p-5 shadow-xs space-y-3">
                  <h3 className="font-display text-base font-bold text-ink">
                    Traceable Values &amp; Original Snippets
                  </h3>
                  {reportSays.length > 0 && (
                    <ul className="space-y-2 text-xs text-ink-light">
                      {reportSays.map((stmt, idx) => (
                        <li
                          key={idx}
                          className="rounded-lg border border-border-light bg-paper-warm p-3 space-y-1"
                        >
                          <p className="font-medium text-ink">{stmt.statement}</p>
                          {stmt.source_span?.snippet && (
                            <p className="font-mono text-[11px] text-ink-muted">
                              Original snippet (Page {stmt.source_span.page}
                              {stmt.source_span.start_char !== undefined &&
                              stmt.source_span.start_char !== null
                                ? `, chars ${stmt.source_span.start_char}-${stmt.source_span.end_char}`
                                : ""}
                              ): &ldquo;{stmt.source_span.snippet}&rdquo;
                            </p>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                  {extractedTraces.length > 0 && (
                    <div className="space-y-1.5 pt-1">
                      <p className="text-xs font-semibold text-ink">
                        Extracted Numbers, Dates &amp; Readings
                      </p>
                      <div className="grid gap-2 sm:grid-cols-2">
                        {extractedTraces.map((tr, idx) => (
                          <div
                            key={`${tr.field_type}-${idx}`}
                            title={`Page ${tr.source_span.page}, chars ${tr.source_span.start_char ?? "?"}-${tr.source_span.end_char ?? "?"}: ${tr.source_span.snippet}`}
                            className="rounded-lg border border-border-light bg-paper px-3 py-2 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-ink">
                                {tr.name}: {tr.value}
                                {tr.unit ? ` ${tr.unit}` : ""}
                              </span>
                              <span className="font-mono text-[10px] text-ink-muted">
                                p.{tr.source_span.page}
                              </span>
                            </div>
                            <p className="mt-1 font-mono text-[11px] text-ink-light truncate">
                              &ldquo;{tr.source_span.snippet}&rdquo;
                            </p>
                            {tr.needs_verification && (
                              <p className="mt-1 text-[11px] font-semibold text-signal-dark">
                                Please verify this value against your document
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              )}

              {retrievedSources.length > 0 && (
                <section className="rounded-xl border border-border bg-white p-5 shadow-xs space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-display text-base font-bold text-ink">
                      Verified Medical Sources ({retrievedSources.length})
                    </h3>
                    {reportResult?.kb_version && (
                      <span className="rounded bg-paper-warm px-2 py-0.5 font-mono text-[11px] text-ink-muted">
                        KB: {reportResult.kb_version}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {retrievedSources.map((src) => (
                      <SourceChip
                        key={src.chunk_id}
                        chunkId={src.chunk_id}
                        sourceTitle={src.source_title}
                        publisher={src.publisher}
                        sourceUrl={src.source_url}
                        sourceVersion={src.source_version}
                        retrievedAt={src.retrieved_at}
                        kbVersion={src.kb_version ?? reportResult?.kb_version}
                      />
                    ))}
                  </div>
                </section>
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
              {activeDocId && medications.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border-light bg-white px-4 py-2.5 text-xs text-ink-light">
                  <span>
                    Profile checks:{" "}
                    <strong className="text-ink">
                      {hasAnyProfileSafetyContext
                        ? "Active"
                        : "Not configured"}
                    </strong>
                  </span>
                  <div className="flex items-center gap-3">
                    <Link
                      href="/profile"
                      className="font-semibold text-brand hover:underline"
                    >
                      Edit Profile
                    </Link>
                    <button
                      type="button"
                      disabled={isRecheckingSafety}
                      onClick={handleRecheckSafety}
                      className="rounded border border-border bg-paper-warm px-2.5 py-1 text-[11px] font-semibold text-ink hover:border-brand hover:text-brand disabled:opacity-50"
                    >
                      {isRecheckingSafety
                        ? "Re-checking..."
                        : "Re-check with Profile"}
                    </button>
                  </div>
                </div>
              )}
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
                  sourceSpan={medication.source_span}
                  extractionSource={medication.extraction_source}
                  vlmDerived={medication.vlm_derived}
                  needsVerification={medication.needs_verification}
                  verificationPrompt={medication.verification_prompt}
                  excludedFromInteractions={medication.excluded_from_interactions}
                  manuallyVerified={medication.manually_verified}
                  isVerifying={verifyingIdx === index}
                  onConfirmVerify={
                    activeDocId
                      ? () => handleConfirmMedication(index)
                      : undefined
                  }
                  isInProfile={Boolean(
                    medication.medicine_name &&
                      currentMedSet.has(
                        medication.medicine_name.trim().toLowerCase(),
                      ),
                  )}
                  isAddingToProfile={addingMedIdx === index}
                  onAddToProfile={
                    isAuthenticated &&
                    profile &&
                    medication.medicine_name &&
                    medication.medicine_name !== "Unknown"
                      ? () =>
                          handleAddMedicationToProfile(
                            index,
                            medication.medicine_name!,
                          )
                      : undefined
                  }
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

          <CapabilitiesPanel />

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
