"use client";

import { useEffect, useState } from "react";
import { ShieldAlert, ShieldCheck, Info } from "lucide-react";
import { fetchSafetyMetadata, type SafetyMetadata } from "@/lib/api";

export interface CapabilitiesPanelProps {
  interactionsCount?: number;
  allergyClassesCount?: number;
  ocrThreshold?: number;
}

export function CapabilitiesPanel({
  interactionsCount = 7,
  allergyClassesCount = 3,
  ocrThreshold = 0.75,
}: CapabilitiesPanelProps) {
  const [liveMeta, setLiveMeta] = useState<SafetyMetadata | null>(null);

  useEffect(() => {
    let mounted = true;
    fetchSafetyMetadata().then((meta) => {
      if (mounted && meta) {
        setLiveMeta(meta);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  const rulesCount = liveMeta?.interaction_db?.interactions_count ?? interactionsCount;
  const allergyCount =
    liveMeta?.interaction_db?.allergy_classes_count ?? allergyClassesCount;
  const thresholdPct = Math.round(
    (liveMeta?.ocr_verify_threshold ?? ocrThreshold) * 100,
  );

  return (
    <section
      aria-label="What this tool can and cannot do"
      data-testid="capabilities-panel"
      className="rounded-xl border border-border bg-white p-5 shadow-xs space-y-4 text-xs text-ink-light"
    >
      <div className="flex items-center justify-between gap-2 border-b border-border-light pb-2.5">
        <div className="flex items-center gap-2">
          <Info className="h-4 w-4 text-brand shrink-0" />
          <h3 className="font-display text-sm font-bold text-ink">
            What this tool can and cannot do
          </h3>
        </div>
        <span className="shrink-0 whitespace-nowrap rounded bg-paper-warm px-2 py-0.5 font-mono text-[10px] text-ink-muted">
          Educational Only
        </span>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-1.5">
          <p className="flex items-center gap-1.5 font-semibold text-success">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
            What it CAN do
          </p>
          <ul className="list-disc pl-4 space-y-1 leading-relaxed">
            <li>
              Translate report &amp; prescription terminology into plain English
              using verified local medical references.
            </li>
            <li>
              Trace numbers, medications, dates, and lab readings back to original
              document snippets and page offsets.
            </li>
            <li>
              Flag OCR readings under {thresholdPct}% confidence and VLM-derived
              fields for your manual confirmation before interaction checks.
            </li>
          </ul>
        </div>

        <div className="space-y-1.5">
          <p className="flex items-center gap-1.5 font-semibold text-signal-dark">
            <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
            What it CANNOT do
          </p>
          <ul className="list-disc pl-4 space-y-1 leading-relaxed">
            <li>
              It does <strong>not</strong> diagnose conditions, predict prognosis or
              staging, or advise starting, stopping, or changing medication doses.
            </li>
            <li>
              Its curated interaction database contains{" "}
              <strong>
                {rulesCount} drug-drug interaction rules and {allergyCount} allergy
                cross-reactivity classes
              </strong>{" "}
              (plus local OpenFDA label extracts) and is{" "}
              <strong>not exhaustive</strong>.
            </li>
            <li>
              Not for emergencies: for chest pain, trouble breathing, severe
              allergic reaction, heavy bleeding, or thoughts of self-harm, call
              local emergency services immediately (<strong>112 in India</strong>).
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}
