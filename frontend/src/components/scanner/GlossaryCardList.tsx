"use client";

import React, { useMemo, useState } from "react";
import type { GlossaryTermExplanation } from "@/lib/api";
import { SourceChip } from "./SourceChip";

const DOMAIN_LABELS: Record<string, string> = {
  oncology_pathology: "Pathology & Oncology",
  lab_test: "Lab Test",
  radiology: "Imaging & Radiology",
  medication: "Medication",
  shorthand: "Clinical Shorthand",
  general_medical: "Medical Reference",
};

export interface GlossaryCardListProps {
  terms: GlossaryTermExplanation[];
}

export const GlossaryCardList: React.FC<GlossaryCardListProps> = ({
  terms,
}) => {
  const [search, setSearch] = useState("");

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return terms;
    return terms.filter(
      (t) =>
        t.term.toLowerCase().includes(q) ||
        t.plain_explanation.toLowerCase().includes(q) ||
        t.source_title.toLowerCase().includes(q),
    );
  }, [terms, search]);

  if (terms.length === 0) {
    return (
      <div className="rounded-xl border border-border bg-white p-6 text-sm text-ink-light">
        No matching glossary definitions were retrieved from the local medical
        knowledge base for this document. You can still ask questions in the
        <strong> Ask AI</strong> tab.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div>
        <label htmlFor="glossary-filter" className="sr-only">
          Filter medical terms
        </label>
        <input
          id="glossary-filter"
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Filter detected medical terms (e.g., margins, Gleason, PSA)..."
          className="w-full rounded-lg border border-border bg-white px-3.5 py-2 text-sm text-ink placeholder:text-ink-muted focus:border-brand focus:outline-none"
        />
      </div>

      {filtered.length === 0 ? (
        <p className="text-sm text-ink-muted">
          No terms match &ldquo;{search}&rdquo;.
        </p>
      ) : (
        <div className="space-y-3">
          {filtered.map((item, idx) => (
            <article
              key={`${item.term}-${idx}`}
              className="rounded-xl border border-border bg-white p-4 shadow-xs transition-colors hover:border-brand/40"
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-base font-bold text-ink">
                  {item.term}
                </h3>
                <span className="rounded-full bg-brand-light px-2.5 py-0.5 text-xs font-medium text-brand">
                  {DOMAIN_LABELS[item.domain] ?? item.domain}
                </span>
              </div>

              <p className="text-sm leading-relaxed text-ink-light">
                {item.plain_explanation}
              </p>

              {item.context_in_report && (
                <div className="mt-3 rounded-md border border-border-light bg-paper-warm px-3 py-2 text-xs text-ink-light">
                  <span className="font-semibold text-ink">In your report: </span>
                  <span className="font-mono">
                    &ldquo;{item.context_in_report}&rdquo;
                  </span>
                </div>
              )}

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border-light pt-2 text-xs text-ink-muted">
                <SourceChip
                  chunkId={item.chunk_id}
                  sourceTitle={item.source_title}
                  publisher={item.publisher}
                  sourceUrl={item.source_url}
                  sourceVersion={item.source_version}
                  retrievedAt={item.retrieved_at}
                  kbVersion={item.kb_version}
                />
                <span>Match: {Math.round(item.relevance_score * 100)}%</span>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
};
