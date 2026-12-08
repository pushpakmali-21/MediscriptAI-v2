import { SourceChip } from "@/components/scanner/SourceChip";
import { ShorthandDecoder } from "./ShorthandDecoder";

export function FeaturesSection() {
  return (
    <section
      id="how-it-works"
      className="w-full px-4 sm:px-6 pt-12 sm:pt-16 pb-10 sm:pb-12"
      aria-labelledby="features-heading"
    >
      <div className="max-w-6xl mx-auto">
        {/* Section header */}
        <div className="flex items-baseline gap-4 mb-8">
          <span
            className="font-display text-5xl sm:text-6xl font-bold select-none"
            style={{ color: "var(--color-brand)", opacity: 0.15 }}
            aria-hidden="true"
          >
            01
          </span>
          <div>
            <h2
              id="features-heading"
              className="font-display text-2xl sm:text-3xl font-bold text-ink"
            >
              Built for every clinical document
            </h2>
            <p className="text-ink-light mt-1 text-base sm:text-lg">
              Pathology biopsies, blood panels, imaging scans, and prescriptions
              — processed 100% locally.
            </p>
          </div>
        </div>

        <div className="rx-divider mb-8" />

        {/* Feature grid — balanced visual previews across all 4 cards */}
        <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
          {/* 01 Traceable extraction */}
          <div
            className="md:col-span-7 rounded-xl border p-6 sm:p-7 flex flex-col justify-between gap-5"
            style={{
              borderColor: "var(--color-border)",
              backgroundColor: "var(--color-paper-warm)",
            }}
          >
            <div>
              <div
                className="font-display text-3xl font-bold mb-1"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
              >
                01
              </div>
              <h3 className="font-display text-xl font-semibold text-ink mb-2">
                Traceable extraction &amp; conditional VLM
              </h3>
              <p className="text-ink-light text-sm leading-relaxed">
                Digital PDFs are parsed directly with hidden micro-font spans
                removed. Scanned images run EasyOCR first with per-word
                confidence, invoking local Qwen3.5:4B VLM fallback only when OCR
                confidence drops below 75% — and every number keeps its exact
                page &amp; character span.
              </p>
            </div>

            <div
              className="rounded-lg border p-3.5 space-y-2"
              style={{
                borderColor: "var(--color-border-light)",
                backgroundColor: "var(--color-paper)",
              }}
            >
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <span className="font-display font-semibold text-sm text-ink">
                  PSA: 6.2 ng/mL &middot; Paracetamol 500 mg
                </span>
                <div className="flex items-center gap-1.5">
                  <span className="rounded border border-border px-1.5 py-0.5 font-mono text-[10px] text-ink-light bg-paper-warm">
                    VLM-derived
                  </span>
                  <span
                    className="font-mono text-xs font-semibold"
                    style={{ color: "var(--color-success)" }}
                  >
                    94%
                  </span>
                </div>
              </div>
              <p className="font-mono text-[11px] text-ink-muted">
                Source span: Page 1, chars 48&ndash;74 &middot; &ldquo;PSA 6.2
                ng/mL (Lab Panel)&rdquo;
              </p>
            </div>
          </div>

          {/* 02 Grounded Medical RAG */}
          <div
            className="md:col-span-5 rounded-xl border p-6 sm:p-7 flex flex-col justify-between gap-5 bg-white"
            style={{ borderColor: "var(--color-border)" }}
          >
            <div>
              <div
                className="font-display text-3xl font-bold mb-1"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
              >
                02
              </div>
              <h3 className="font-display text-xl font-semibold text-ink mb-2">
                Grounded RAG &amp; source chips
              </h3>
              <p className="text-ink-light text-sm leading-relaxed">
                Hybrid FAISS search across 10,058 licensed chunks links medical
                terms to NIH NCI, MedlinePlus, OpenFDA, and Indian brand-salt
                references. Unretrieved citations are rejected automatically.
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5 pt-1">
              <SourceChip
                chunkId="nci:45164"
                publisher="NIH NCI"
                sourceTitle="Cancer Terms"
                sourceUrl="https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy"
                sourceVersion="v1"
                retrievedAt="2025-12-07"
              />
              <SourceChip
                chunkId="openfda:acetaminophen"
                publisher="OpenFDA"
                sourceTitle="Drug Label"
                sourceUrl="https://open.fda.gov"
                sourceVersion="v2"
                retrievedAt="2025-12-07"
              />
            </div>
          </div>

          {/* 03 Verified interactions & OCR gating */}
          <div
            className="md:col-span-5 rounded-xl border p-6 sm:p-7 flex flex-col justify-between gap-5 bg-white"
            style={{ borderColor: "var(--color-border)" }}
          >
            <div>
              <div
                className="font-display text-3xl font-bold mb-1"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
              >
                03
              </div>
              <h3 className="font-display text-xl font-semibold text-ink mb-2">
                Confidence-gated safety checks
              </h3>
              <p className="text-ink-light text-sm leading-relaxed">
                Cross-checks allergies and interactions against your saved
                profile. Uncertain readings below 75% are excluded from automated
                interaction alerts until you inspect and confirm them.
              </p>
            </div>

            <div
              className="rounded-lg border p-3 text-xs flex items-center justify-between gap-3"
              style={{
                borderColor: "var(--color-signal)",
                backgroundColor: "var(--color-signal-light)",
                color: "var(--color-signal-dark)",
              }}
            >
              <span>
                <strong>68% confidence:</strong> Verify against your document
                before interaction check.
              </span>
              <span className="shrink-0 rounded bg-signal px-2 py-1 text-[10px] font-semibold text-white">
                Confirm value
              </span>
            </div>
          </div>

          {/* 04 Encrypted D2 history, timelines & caregiver care */}
          <div
            className="md:col-span-7 rounded-xl border p-6 sm:p-7 flex flex-col justify-between gap-5"
            style={{
              borderColor: "var(--color-border)",
              backgroundColor: "var(--color-paper-warm)",
            }}
          >
            <div>
              <div
                className="font-display text-3xl font-bold mb-1"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
              >
                04
              </div>
              <h3 className="font-display text-xl font-semibold text-ink mb-2">
                Encrypted D2 storage, timelines &amp; caregiver mode
              </h3>
              <p className="text-ink-light text-sm leading-relaxed">
                Original files are deleted immediately after extraction. Only
                encrypted summaries, schedules, and chat history stay stored with
                retention expiry, instant account purge, and caregiver tracking.
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border-light bg-paper px-4 py-3">
              <div className="flex flex-wrap gap-2">
                {[
                  { label: "Morning", active: true },
                  { label: "Afternoon", active: false },
                  { label: "Night", active: true },
                ].map((slot) => (
                  <span
                    key={slot.label}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium"
                    style={{
                      borderColor: slot.active
                        ? "var(--color-brand)"
                        : "var(--color-border-light)",
                      backgroundColor: slot.active
                        ? "var(--color-brand-light)"
                        : "white",
                      color: slot.active
                        ? "var(--color-brand-dark)"
                        : "var(--color-ink-muted)",
                    }}
                  >
                    <span
                      className="w-1.5 h-1.5 rounded-full"
                      style={{
                        backgroundColor: slot.active
                          ? "var(--color-brand)"
                          : "var(--color-border)",
                      }}
                    />
                    {slot.label}
                  </span>
                ))}
              </div>
              <span className="font-mono text-[11px] text-ink-muted">
                D2 Encrypted &middot; Dependent Caregiver Profiles
              </span>
            </div>
          </div>
        </div>

        {/* Interactive clinical shorthand & lab decoder */}
        <div className="mt-10 pt-8 border-t border-border-light">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
            <div className="flex items-baseline gap-3">
              <span
                className="font-display text-3xl font-bold select-none"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
                aria-hidden="true"
              >
                ℞
              </span>
              <h3 className="font-display text-lg font-semibold text-ink">
                Clinical shorthand &amp; abbreviation decoder
              </h3>
            </div>
            <p className="text-xs text-ink-muted">
              Tap or hover any code to decode its meaning cleanly.
            </p>
          </div>
          <ShorthandDecoder />
        </div>
      </div>
    </section>
  );
}
