"use client";

import React from "react";

export function mergeTagEntries(existing: string[], rawInput: string): string[] {
  const next = [...existing];
  const seen = new Set(existing.map((item) => item.trim().toLowerCase()));
  for (const part of rawInput.split(",")) {
    const cleaned = part.trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      next.push(cleaned);
    }
  }
  return next;
}

export interface ProfileTagInputProps {
  id: string;
  label: string;
  helperText?: string;
  placeholder: string;
  items: string[];
  draftValue: string;
  onDraftChange: (value: string) => void;
  onChange: (nextItems: string[]) => void;
  suggestions?: string[];
}

export function ProfileTagInput({
  id,
  label,
  helperText,
  placeholder,
  items,
  draftValue,
  onDraftChange,
  onChange,
  suggestions = [],
}: ProfileTagInputProps) {
  const commitDraft = (raw: string) => {
    const merged = mergeTagEntries(items, raw);
    onChange(merged);
    onDraftChange("");
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      if (draftValue.trim()) {
        commitDraft(draftValue);
      }
    } else if (e.key === "Backspace" && !draftValue && items.length > 0) {
      onChange(items.slice(0, -1));
    }
  };

  const handleRemove = (index: number) => {
    onChange(items.filter((_, idx) => idx !== index));
  };

  const itemKeys = new Set(items.map((item) => item.trim().toLowerCase()));
  const availableSuggestions = suggestions.filter(
    (s) => !itemKeys.has(s.trim().toLowerCase()),
  );

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <label htmlFor={id} className="block text-sm font-semibold text-ink">
          {label}
        </label>
        {items.length > 0 && (
          <span className="text-xs font-mono text-ink-muted">
            {items.length} saved
          </span>
        )}
      </div>

      {helperText && <p className="text-xs text-ink-light">{helperText}</p>}

      {items.length > 0 && (
        <div
          role="list"
          aria-label={`Saved ${label}`}
          className="flex flex-wrap gap-2"
        >
          {items.map((item, idx) => (
            <span
              key={`${item}-${idx}`}
              className="inline-flex items-center gap-1.5 rounded-full border border-brand/25 bg-[var(--color-brand-light)] px-3 py-1 text-xs font-medium text-brand-dark"
            >
              <span>{item}</span>
              <button
                type="button"
                onClick={() => handleRemove(idx)}
                aria-label={`Remove ${item}`}
                className="rounded-full p-0.5 text-brand-dark/70 hover:bg-brand/15 hover:text-brand-dark transition-colors"
              >
                <span aria-hidden="true">&times;</span>
              </button>
            </span>
          ))}
        </div>
      )}

      <div className="flex gap-2">
        <input
          id={id}
          type="text"
          value={draftValue}
          onChange={(e) => onDraftChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
        />
        <button
          type="button"
          onClick={() => {
            if (draftValue.trim()) commitDraft(draftValue);
          }}
          disabled={!draftValue.trim()}
          className="shrink-0 rounded-md border border-[var(--color-border)] bg-white px-4 py-2 text-xs font-semibold text-ink hover:border-brand hover:text-brand disabled:opacity-45 disabled:cursor-not-allowed transition-colors"
        >
          Add
        </button>
      </div>

      {availableSuggestions.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          <span className="text-[11px] text-ink-muted mr-1">Quick add:</span>
          {availableSuggestions.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => commitDraft(suggestion)}
              className="rounded-md border border-[var(--color-border-light)] bg-[var(--color-paper-warm)] px-2 py-0.5 text-[11px] font-medium text-ink-light hover:border-brand hover:text-brand transition-colors"
            >
              + {suggestion}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
