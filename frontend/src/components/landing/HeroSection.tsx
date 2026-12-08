"use client";

import Link from "next/link";
import { useEffect, useState, useSyncExternalStore } from "react";
import { SourceChip } from "@/components/scanner/SourceChip";

const REDUCED_MOTION_QUERY = "(prefers-reduced-motion: reduce)";

function subscribeToReducedMotion(onChange: () => void) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return () => {};
  }
  const mediaQuery = window.matchMedia(REDUCED_MOTION_QUERY);
  mediaQuery.addEventListener("change", onChange);
  return () => mediaQuery.removeEventListener("change", onChange);
}

function getReducedMotionSnapshot() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(REDUCED_MOTION_QUERY).matches;
}

type PreviewTab = "report" | "prescription";

const DEMO_REPORT_FINDINGS = [
  {
    label: "Gleason score 3+4=7",
    meaning:
      "Intermediate-grade prostate cell pattern (mostly pattern 3 with some pattern 4).",
    span: "Page 1, chars 72–91",
  },
  {
    label: "Surgical margins negative",
    meaning:
      "No tumor cells were seen at the outer inked edge of the removed tissue specimen.",
    span: "Page 1, chars 94–133",
  },
  {
    label: "PSA 6.2 ng/mL · HbA1c 6.8%",
    meaning:
      "Quantitative lab numbers traced verbatim and cross-checked against extracted text.",
    span: "Page 1, chars 141–169",
  },
];

const DEMO_MEDICINES = [
  {
    name: "Telma",
    salt: "Telmisartan",
    dosage: "40 mg",
    frequency: "1-0-0",
    duration: "30 days",
    instructions: "Once daily (OD)",
    snippet: "Tab. Telma 40mg — OD x 30d",
    confidence: 0.94,
  },
  {
    name: "Amoxicillin",
    salt: null,
    dosage: "500 mg",
    frequency: "1-0-1",
    duration: "5 days",
    instructions: "After food (PC)",
    snippet: "Tab. Amoxicillin 500mg — 1-0-1 x 5d (PC)",
    confidence: 0.91,
  },
  {
    name: "Pantoprazole",
    salt: null,
    dosage: "40 mg",
    frequency: "1-0-0",
    duration: "7 days",
    instructions: "Before food (AC)",
    snippet: "Tab. Pantoprazole 40mg — OD x 7d (AC)",
    confidence: 0.88,
  },
  {
    name: "Paracetamol",
    salt: null,
    dosage: "650 mg",
    frequency: "1-1-1",
    duration: "SOS",
    instructions: "If fever > 100°F",
    snippet: "Tab. Paracetamol 650 — TDS SOS for fever",
    confidence: 0.65,
  },
];

const SCRAWLED_LINES = [
  "Tab. Telma 40mg — OD x 30d",
  "Tab. Amoxicillin 500mg — 1-0-1 x 5d (PC)",
  "Tab. Pantoprazole 40mg — OD x 7d (AC)",
  "Tab. Paracetamol 650 — TDS SOS for fever",
];

function DosageDotsInline({ pattern }: { pattern: string }) {
  const parts = pattern.split("-").map(Number);
  while (parts.length < 3) parts.push(0);
  const labels = ["Morn", "Aft", "Night"];
  if (parts.length === 4) labels.splice(2, 0, "Eve");

  return (
    <span
      className="inline-flex items-center gap-1"
      aria-label={`Dosage pattern: ${pattern}`}
    >
      {parts.map((val, i) => (
        <span
          key={labels[i]}
          className="inline-block w-2.5 h-2.5 rounded-full border"
          style={{
            backgroundColor: val > 0 ? "var(--color-brand)" : "transparent",
            borderColor:
              val > 0 ? "var(--color-brand)" : "var(--color-border)",
          }}
          title={labels[i]}
        />
      ))}
    </span>
  );
}

function ConfidenceDot({ confidence }: { confidence: number }) {
  const pct = Math.round(confidence * 100);
  const isLow = confidence < 0.75;
  const isMedium = confidence >= 0.75 && confidence < 0.85;

  let dotColor = "var(--color-success)";
  let label = "High confidence";
  if (isLow) {
    dotColor = "var(--color-signal)";
    label = "Verify with prescription";
  } else if (isMedium) {
    dotColor = "#b45309";
    label = "Review suggested";
  }

  return (
    <span
      className="inline-flex items-center gap-1 font-mono text-xs shrink-0"
      role="status"
      aria-label={`${label}: ${pct}%`}
    >
      <span
        className="inline-block w-1.5 h-1.5 rounded-full"
        style={{ backgroundColor: dotColor }}
      />
      <span style={{ color: dotColor }}>{pct}%</span>
    </span>
  );
}

export function HeroSection() {
  const prefersReducedMotion = useSyncExternalStore(
    subscribeToReducedMotion,
    getReducedMotionSnapshot,
    () => false,
  );
  const [animationReady, setAnimationReady] = useState(false);
  const [activePreview, setActivePreview] = useState<PreviewTab>("report");
  const decoded = prefersReducedMotion || animationReady;

  useEffect(() => {
    if (prefersReducedMotion) return;
    const timer = setTimeout(() => setAnimationReady(true), 250);
    return () => clearTimeout(timer);
  }, [prefersReducedMotion]);

  return (
    <section
      className="w-full px-4 sm:px-6 pt-8 sm:pt-12 pb-14 sm:pb-16"
      aria-labelledby="hero-heading"
    >
      <div className="max-w-6xl mx-auto">
        {/* Headline */}
        <div className="max-w-3xl mb-8 sm:mb-10">
          <h1
            id="hero-heading"
            className="font-display text-4xl sm:text-5xl md:text-6xl font-bold tracking-tight text-ink leading-[1.08] mb-5"
          >
            Medical reports &amp; prescriptions,{" "}
            <span className="text-brand">plainly explained.</span>
          </h1>

          <p className="text-base sm:text-xl text-ink-light leading-relaxed max-w-2xl mb-7">
            Upload a biopsy report, lab panel, imaging scan, or handwritten
            prescription. Everything runs locally on your machine — returning
            plain-English explanations backed by traceable document spans,
            verified NIH/OpenFDA citations, and OCR confidence gates.
          </p>

          <div className="flex flex-wrap items-center gap-3">
            <Link
              href="/scan"
              className="inline-flex items-center justify-center gap-2 px-7 py-3.5 bg-brand text-white font-semibold rounded-lg border border-brand-dark hover:bg-brand-dark transition-colors"
              style={{
                backgroundColor: "var(--color-brand)",
                borderColor: "var(--color-brand-dark)",
              }}
            >
              Analyze a document
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M3 8h10m0 0L9 4m4 4L9 12"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </Link>
            <a
              href="#how-it-works"
              className="inline-flex items-center justify-center gap-2 px-6 py-3.5 text-ink font-semibold rounded-lg border transition-colors hover:bg-paper-warm"
              style={{ borderColor: "var(--color-border)" }}
            >
              How it works
            </a>
            <Link
              href="/privacy"
              className="px-3 py-2 text-sm font-medium text-brand hover:underline"
            >
              Privacy &amp; D2 data policy
            </Link>
          </div>
        </div>

        {/* Interactive Demo Switcher */}
        <div
          className="mb-4 flex flex-wrap items-center justify-between gap-3"
          role="tablist"
          aria-label="Interactive document preview mode"
        >
          <div className="inline-flex rounded-lg border border-border bg-paper-warm p-1">
            <button
              type="button"
              role="tab"
              aria-selected={activePreview === "report"}
              onClick={() => setActivePreview("report")}
              className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                activePreview === "report"
                  ? "bg-white text-brand shadow-xs"
                  : "text-ink-light hover:text-ink"
              }`}
            >
              Pathology &amp; Lab Report
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activePreview === "prescription"}
              onClick={() => setActivePreview("prescription")}
              className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                activePreview === "prescription"
                  ? "bg-white text-brand shadow-xs"
                  : "text-ink-light hover:text-ink"
              }`}
            >
              Handwritten Prescription + OCR Gate
            </button>
          </div>
          <span className="font-mono text-[11px] text-ink-muted">
            DEMO SAMPLE &middot; TRACEABLE TO PAGE &amp; CHARACTER SPANS
          </span>
        </div>

        {/* Before → After Showcase */}
        {activePreview === "report" ? (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 lg:gap-8 items-start">
            {/* LEFT: Clinical Pathology & Lab Snippet */}
            <div
              className="relative rounded-xl border p-6 sm:p-7 paper-grain"
              style={{
                borderColor: "var(--color-border)",
                backgroundColor: "var(--color-paper-warm)",
              }}
            >
              <div className="flex items-center justify-between gap-2 mb-4">
                <span className="text-xs font-mono uppercase tracking-wider text-ink-muted">
                  Uploaded clinical document &middot; Page 1
                </span>
                <span className="shrink-0 whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded border border-border text-ink-muted bg-white">
                  DEMO REPORT
                </span>
              </div>

              <div className="rounded-lg border border-border-light bg-white p-4 sm:p-5 font-mono text-xs sm:text-sm leading-relaxed text-ink-light space-y-2.5">
                <p className="font-semibold text-ink border-b border-border-light pb-2">
                  SURGICAL PATHOLOGY &amp; LAB PANEL
                </p>
                <p>
                  <span className="text-ink-muted">Specimen:</span> Prostate needle
                  core biopsy
                </p>
                <p className="rounded bg-brand-light/70 px-2 py-1 text-brand-dark">
                  Invasive adenocarcinoma, <strong>Gleason score 3+4=7</strong>
                </p>
                <p className="rounded bg-brand-light/70 px-2 py-1 text-brand-dark">
                  Margins: <strong>Surgical margins negative</strong> for tumor
                </p>
                <p>
                  Labs: <strong className="text-ink">PSA 6.2 ng/mL</strong> &middot;{" "}
                  <strong className="text-ink">HbA1c 6.8%</strong>
                </p>
              </div>

              <div className="mt-4 flex flex-wrap gap-2 text-[11px] font-mono text-ink-muted">
                <span className="rounded bg-white px-2 py-1 border border-border-light">
                  Hidden PDF text filtered
                </span>
                <span className="rounded bg-white px-2 py-1 border border-border-light">
                  Untrusted block delimited
                </span>
                <span className="rounded bg-white px-2 py-1 border border-border-light">
                  Raw file deleted post-extract
                </span>
              </div>
            </div>

            {/* RIGHT: Grounded Structured Contract Output */}
            <div className="rounded-xl border border-border bg-white p-5 sm:p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-light pb-3">
                <span className="text-xs font-mono uppercase tracking-wider text-ink-muted">
                  Structured explanation contract
                </span>
                <span className="rounded bg-paper-warm px-2 py-0.5 font-mono text-[11px] text-ink-muted">
                  KB: 20261208T150226Z
                </span>
              </div>

              <div className="space-y-3">
                {DEMO_REPORT_FINDINGS.map((item, idx) => (
                  <div
                    key={item.label}
                    className={`rounded-lg border border-border-light bg-paper p-3.5 transition-all duration-500 ${
                      decoded
                        ? "opacity-100 translate-y-0"
                        : "opacity-0 translate-y-2"
                    }`}
                    style={{ transitionDelay: `${idx * 0.1}s` }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
                      <span className="font-display font-semibold text-sm text-ink">
                        {item.label}
                      </span>
                      <span className="font-mono text-[10px] rounded bg-brand-light px-2 py-0.5 text-brand">
                        {item.span}
                      </span>
                    </div>
                    <p className="text-xs text-ink-light leading-relaxed">
                      {item.meaning}
                    </p>
                  </div>
                ))}
              </div>

              <div className="border-t border-border-light pt-3 space-y-2">
                <p className="text-[11px] font-mono uppercase tracking-wider text-ink-muted">
                  Verified source citations
                </p>
                <div className="flex flex-wrap gap-1.5">
                  <SourceChip
                    chunkId="nci:45696"
                    publisher="National Cancer Institute (NIH)"
                    sourceTitle="NCI Dictionary of Cancer Terms"
                    sourceUrl="https://www.cancer.gov/publications/dictionaries/cancer-terms"
                    sourceVersion="NCI API v1"
                    retrievedAt="2025-12-07T14:41:00Z"
                  />
                  <SourceChip
                    chunkId="medlineplus:biopsy"
                    publisher="U.S. National Library of Medicine"
                    sourceTitle="MedlinePlus"
                    sourceUrl="https://medlineplus.gov/biopsy.html"
                    sourceVersion="2025-12"
                    retrievedAt="2025-12-06T18:52:00Z"
                  />
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 lg:gap-8 items-start">
            {/* LEFT: Scrawled prescription pad */}
            <div
              className="relative rounded-lg border p-6 sm:p-8 handwriting-tilt paper-grain"
              style={{
                borderColor: "var(--color-border)",
                backgroundColor: "var(--color-paper-warm)",
              }}
            >
              <div className="flex items-center justify-between gap-2 mb-2">
                <span
                  className="text-xs font-mono uppercase tracking-wider"
                  style={{ color: "var(--color-ink-muted)" }}
                >
                  Doctor&rsquo;s prescription
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded border border-border text-ink-muted bg-white">
                  DEMO RX
                </span>
              </div>

              <div
                className="font-display text-5xl sm:text-6xl font-bold mb-3 select-none"
                style={{ color: "var(--color-brand)", opacity: 0.2 }}
                aria-hidden="true"
              >
                ℞
              </div>

              <div className="space-y-3 ruled-lines pt-2">
                {SCRAWLED_LINES.map((line, i) => (
                  <p
                    key={i}
                    className="font-handwriting text-xl sm:text-2xl leading-relaxed"
                    style={{ color: "var(--color-ink-light)" }}
                  >
                    {line}
                  </p>
                ))}
              </div>

              <div className="mt-7 flex items-end justify-between">
                <div>
                  <p
                    className="font-handwriting text-lg"
                    style={{ color: "var(--color-ink-muted)" }}
                  >
                    Dr. R. Sharma
                  </p>
                  <p
                    className="text-xs font-mono"
                    style={{ color: "var(--color-ink-muted)" }}
                  >
                    EasyOCR &rarr; Conditional VLM Fallback
                  </p>
                </div>
              </div>
            </div>

            {/* RIGHT: Extracted medicines + OCR 75% gate */}
            <div className="space-y-0">
              <div className="flex items-center justify-between gap-2 mb-3 px-1">
                <span className="text-xs font-mono uppercase tracking-wider text-ink-muted">
                  Extracted medicines &amp; source spans
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded border border-border-light text-ink-muted">
                  75% OCR GATE
                </span>
              </div>

              {DEMO_MEDICINES.map((med) => (
                <div
                  key={med.name}
                  className={`border-t px-4 py-3 transition-all duration-500 ${
                    decoded
                      ? "opacity-100 translate-y-0"
                      : "opacity-0 translate-y-2"
                  }`}
                  style={{ borderColor: "var(--color-border-light)" }}
                >
                  <div className="flex items-start justify-between gap-3 mb-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="font-display font-semibold text-ink text-base">
                        {med.name}
                      </span>
                      {med.salt && (
                        <span className="font-mono text-[11px] rounded bg-brand-light px-1.5 py-0.5 text-brand">
                          Salt: {med.salt}
                        </span>
                      )}
                      <span className="font-mono text-sm text-ink-light">
                        {med.dosage}
                      </span>
                    </div>
                    <ConfidenceDot confidence={med.confidence} />
                  </div>

                  <div className="flex items-center gap-4 flex-wrap text-xs mb-1">
                    <span className="inline-flex items-center gap-1.5">
                      <DosageDotsInline pattern={med.frequency} />
                      <span className="font-mono text-ink-muted">
                        {med.frequency}
                      </span>
                    </span>
                    <span
                      className="font-mono px-2 py-0.5 rounded"
                      style={{
                        color: "var(--color-ink-light)",
                        backgroundColor: "var(--color-paper-warm)",
                      }}
                    >
                      {med.duration}
                    </span>
                    <span className="text-ink-muted">{med.instructions}</span>
                  </div>

                  <p className="font-mono text-[11px] text-ink-muted truncate">
                    Page 1 snippet: &ldquo;{med.snippet}&rdquo;
                  </p>
                </div>
              ))}

              <div
                className="border-t"
                style={{ borderColor: "var(--color-border-light)" }}
              />

              <div
                className="mt-3 px-4 py-2.5 rounded-lg border text-xs sm:text-sm flex items-start gap-2"
                style={{
                  borderColor: "var(--color-signal)",
                  backgroundColor: "var(--color-signal-light)",
                  color: "var(--color-signal-dark)",
                }}
                role="alert"
              >
                <span>
                  <strong>Paracetamol</strong> extracted at 65% confidence
                  (&lt; 75% OCR threshold).{" "}
                  <strong>Please verify this value against your document</strong>{" "}
                  — excluded from interaction checks until confirmed.
                </span>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
