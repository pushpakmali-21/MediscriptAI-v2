"use client";

import { useState } from "react";

interface ShorthandEntry {
  term: string;
  meaning: string;
  category: string;
  example?: string;
}

const SHORTHAND_DICTIONARY: ShorthandEntry[] = [
  { term: "1-0-1", meaning: "1 tablet morning & 1 night", category: "Dosing schedule", example: "Morning + Night" },
  { term: "OD", meaning: "Once daily", category: "Frequency", example: "Usually 1-0-0 or 0-0-1" },
  { term: "BD", meaning: "Twice daily", category: "Frequency", example: "1-0-1" },
  { term: "TDS", meaning: "Three times daily", category: "Frequency", example: "1-1-1" },
  { term: "QID", meaning: "Four times daily", category: "Frequency", example: "Every 6 hours" },
  { term: "SOS", meaning: "Take only if needed", category: "PRN / As needed", example: "e.g., fever > 100°F" },
  { term: "AC", meaning: "Before meals (ante cibum)", category: "Timing", example: "30 mins prior to food" },
  { term: "PC", meaning: "After meals (post cibum)", category: "Timing", example: "Take after food" },
  { term: "HS", meaning: "At bedtime (hora somni)", category: "Timing", example: "0-0-1 night dose" },
  { term: "Stat", meaning: "Immediately / single urgent dose", category: "Priority", example: "First dose now" },
  { term: "HbA1c", meaning: "3-month average blood sugar level", category: "Lab marker", example: "Reported as %" },
  { term: "HPE", meaning: "Histopathological exam (biopsy tissue test)", category: "Pathology", example: "Microscopic tissue study" },
];

export function ShorthandDecoder() {
  const [activeTerm, setActiveTerm] = useState<string>("1-0-1");
  const selected =
    SHORTHAND_DICTIONARY.find((item) => item.term === activeTerm) ??
    SHORTHAND_DICTIONARY[0];

  return (
    <div
      className="w-full space-y-3"
      role="region"
      aria-label="Clinical shorthand and lab abbreviation decoder"
    >
      <div className="flex flex-wrap gap-2">
        {SHORTHAND_DICTIONARY.map((entry) => {
          const isActive = activeTerm === entry.term;
          return (
            <button
              key={entry.term}
              type="button"
              onClick={() => setActiveTerm(entry.term)}
              onMouseEnter={() => setActiveTerm(entry.term)}
              onFocus={() => setActiveTerm(entry.term)}
              aria-pressed={isActive}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-mono text-xs sm:text-sm font-medium border transition-colors cursor-pointer"
              style={{
                color: isActive
                  ? "var(--color-brand-dark)"
                  : "var(--color-brand)",
                borderColor: isActive
                  ? "var(--color-brand)"
                  : "var(--color-border)",
                backgroundColor: isActive
                  ? "var(--color-brand-light)"
                  : "var(--color-paper)",
              }}
            >
              <span>{entry.term}</span>
            </button>
          );
        })}
      </div>

      {/* Inline decoded explanation — visible without clipping on both mobile & desktop */}
      <div
        className="rounded-lg border px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-sm"
        role="status"
        aria-live="polite"
        style={{
          borderColor: "var(--color-border)",
          backgroundColor: "var(--color-paper-warm)",
        }}
      >
        <div className="flex flex-wrap items-baseline gap-2">
          <span className="font-mono font-semibold text-brand">
            {selected.term}
          </span>
          <span className="text-ink-muted">&rarr;</span>
          <span className="font-semibold text-ink">{selected.meaning}</span>
          {selected.example && (
            <span className="font-mono text-xs text-ink-light">
              ({selected.example})
            </span>
          )}
        </div>
        <span className="rounded bg-white px-2 py-0.5 font-mono text-[11px] text-ink-muted border border-border-light">
          {selected.category}
        </span>
      </div>
    </div>
  );
}
