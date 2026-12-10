"use client";

import { useUserStore } from "@/store/useUserStore";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";
import {
  deleteDocument,
  fetchDocumentDetail,
  fetchDocumentHistory,
  type DocumentSummaryItem,
} from "@/lib/api";
import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { ButtonLink, Button } from "@/components/ui/Button";

export default function DashboardPage() {
  const { profile, user } = useUserStore();
  const setReportResult = usePrescriptionStore((state) => state.setReportResult);
  const router = useRouter();

  const [documents, setDocuments] = useState<DocumentSummaryItem[]>([]);
  const [isLoadingDocs, setIsLoadingDocs] = useState(true);
  const [docError, setDocError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchDocumentHistory()
      .then((items) => {
        if (!cancelled) {
          setDocuments(items);
          setIsLoadingDocs(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setDocError(
            err instanceof Error ? err.message : "Could not load documents.",
          );
          setIsLoadingDocs(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleOpenDocument = async (docId: string) => {
    setDocError(null);
    try {
      const detail = await fetchDocumentDetail(docId);
      setReportResult(
        {
          status: "success",
          document_id: detail.document.id,
          source: "stored_history",
          model: "local",
          document_type: detail.document.document_type,
          extraction_method: detail.document.extraction_method,
          page_count: detail.document.page_count,
          text_preview: detail.document.text_preview,
          extracted_text: detail.document.extracted_text,
          explanation: detail.document.explanation,
          glossary_terms: detail.document.glossary_terms,
          retrieved_sources: detail.document.retrieved_sources,
          medications: detail.document.medications,
          diagnoses: detail.document.diagnoses,
          safety_alerts: detail.document.safety_alerts,
          disclaimer:
            "This educational summary does not constitute medical advice.",
        },
        null,
        null,
      );
      router.push(`/results/${docId}`);
    } catch (err) {
      setDocError(err instanceof Error ? err.message : "Could not open document.");
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    setDocError(null);
    try {
      await deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
    } catch (err) {
      setDocError(
        err instanceof Error ? err.message : "Failed to delete document.",
      );
    }
  };

  const displayName = profile?.name || user?.name || user?.email || "User";

  return (
    <div className="flex-1 bg-[var(--color-paper)] px-4 py-8 sm:py-12">
      <div className="max-w-6xl mx-auto">
        <header className="mb-10 flex flex-col md:flex-row md:items-end justify-between gap-6 border-b border-[var(--color-border-light)] pb-6">
          <div>
            <h1 className="font-display text-3xl sm:text-4xl font-bold text-ink mb-2">
              Health Dashboard
            </h1>
            <p className="text-ink-light">
              Welcome back, {displayName}. Review your encrypted document
              summaries and profile.
            </p>
          </div>
          <ButtonLink href="/scan" variant="primary">
            New Scan
          </ButtonLink>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Left Column: Stored Document History */}
          <div className="lg:col-span-2 flex flex-col gap-8">
            <section className="bg-white p-6 sm:p-8 rounded-xl shadow-sm border border-[var(--color-border)]">
              <div className="flex items-center justify-between mb-6">
                <h2 className="font-display text-xl font-bold text-ink">
                  Document History
                </h2>
                <Link
                  href="/scan"
                  className="text-sm font-semibold text-brand hover:underline"
                >
                  Analyze Document
                </Link>
              </div>

              {docError && (
                <div
                  role="alert"
                  className="mb-4 rounded-md border border-signal bg-signal-light p-3 text-sm text-signal-dark"
                >
                  {docError}
                </div>
              )}

              {isLoadingDocs ? (
                <p className="text-sm text-ink-muted">
                  Loading your stored document summaries...
                </p>
              ) : documents.length === 0 ? (
                <div className="rounded-lg border border-[var(--color-border-light)] bg-[var(--color-paper-warm)] p-6 text-center">
                  <p className="text-sm text-ink-light mb-3">
                    No documents analyzed yet. Original files are never stored;
                    only your extracted summaries are kept until retention expiry
                    or manual deletion.
                  </p>
                  <ButtonLink href="/scan" variant="secondary" size="sm">
                    Upload First Document
                  </ButtonLink>
                </div>
              ) : (
                <div className="grid gap-4">
                  {documents.map((doc) => (
                    <div
                      key={doc.id}
                      className="flex flex-col sm:flex-row sm:items-center justify-between p-4 rounded-lg border border-[var(--color-border-light)] bg-[var(--color-paper-warm)] gap-4"
                    >
                      <div className="space-y-1 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-xs font-semibold uppercase tracking-wide px-2 py-0.5 rounded bg-brand-light text-brand-dark">
                            {doc.document_type.replace("_", " ")}
                          </span>
                          <span className="text-xs font-mono text-ink-muted">
                            {doc.page_count} page(s) ·{" "}
                            {new Date(doc.created_at).toLocaleDateString()}
                          </span>
                        </div>
                        <p className="text-sm text-ink line-clamp-2">
                          {doc.text_preview}
                        </p>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => handleOpenDocument(doc.id)}
                        >
                          View
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => handleDeleteDocument(doc.id)}
                        >
                          Delete
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Right Column: Profile Summary */}
          <div className="flex flex-col gap-8">
            <section className="bg-[var(--color-brand)] p-6 sm:p-8 rounded-xl shadow-md text-white border border-[var(--color-brand-dark)]">
              <div className="flex items-center justify-between mb-6">
                <h2 className="font-display text-xl font-bold">
                  Medical Profile
                </h2>
                <Link
                  href="/profile"
                  className="text-brand-light hover:text-white text-sm font-medium transition-colors"
                >
                  Edit
                </Link>
              </div>

              <div className="space-y-4 text-sm">
                <div className="flex justify-between gap-4 border-b border-white/20 pb-2">
                  <span className="text-brand-light shrink-0">Age</span>
                  <span className="font-medium font-mono text-right">
                    {profile?.age
                      ? `${profile.age}${Number(profile.age) < 18 ? " (Pediatric)" : Number(profile.age) >= 65 ? " (65+)" : ""}`
                      : "—"}
                  </span>
                </div>
                <div className="flex justify-between gap-4 border-b border-white/20 pb-2">
                  <span className="text-brand-light shrink-0">Weight</span>
                  <span className="font-medium font-mono text-right">
                    {profile?.weight ? `${profile.weight} kg` : "—"}
                  </span>
                </div>
                <div className="flex justify-between gap-4 border-b border-white/20 pb-2">
                  <span className="text-brand-light shrink-0">Allergies</span>
                  <span className="font-medium text-right">
                    {profile?.allergies?.length
                      ? profile.allergies.join(", ")
                      : "None"}
                  </span>
                </div>
                <div className="flex justify-between gap-4 border-b border-white/20 pb-2">
                  <span className="text-brand-light shrink-0">Conditions</span>
                  <span className="font-medium text-right">
                    {profile?.chronicConditions?.length
                      ? profile.chronicConditions.join(", ")
                      : "None"}
                  </span>
                </div>
                <div className="flex justify-between gap-4 border-b border-white/20 pb-2">
                  <span className="text-brand-light shrink-0">
                    Current Meds
                  </span>
                  <span className="font-medium text-right">
                    {profile?.currentMedicines?.length
                      ? profile.currentMedicines.join(", ")
                      : "None"}
                  </span>
                </div>
                <div className="flex justify-between gap-4">
                  <span className="text-brand-light shrink-0">
                    Safety Flags
                  </span>
                  <span className="font-medium text-right">
                    {[
                      profile?.pregnancyFlag ? "Pregnancy" : null,
                      profile?.lactationFlag ? "Lactation" : null,
                    ]
                      .filter(Boolean)
                      .join(", ") || "None"}
                  </span>
                </div>
              </div>

              {!profile?.allergies?.length &&
                !profile?.chronicConditions?.length &&
                !profile?.currentMedicines?.length &&
                !profile?.pregnancyFlag &&
                !profile?.lactationFlag && (
                  <p className="mt-5 pt-4 border-t border-white/20 text-xs text-brand-light leading-relaxed">
                    Add your allergies, chronic conditions, or current medicines
                    in{" "}
                    <Link
                      href="/profile"
                      className="underline font-semibold text-white"
                    >
                      Medical Profile
                    </Link>{" "}
                    to enable personalized prescription safety checks.
                  </p>
                )}
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
