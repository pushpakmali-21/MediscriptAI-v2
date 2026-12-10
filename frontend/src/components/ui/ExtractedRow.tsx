import React from "react";
import type { SourceSpan } from "@/lib/api";
import { cn } from "@/lib/utils";
import { DosageDots } from "./DosageDots";
import { ConfidenceBadge } from "./ConfidenceBadge";

export interface ExtractedRowProps {
  medicineName: string;
  dosage: string;
  frequency: string;
  duration: string;
  confidence?: number;
  instructions?: string;
  ragContext?: string;
  sourceSpan?: SourceSpan | null;
  extractionSource?: string;
  vlmDerived?: boolean;
  needsVerification?: boolean;
  verificationPrompt?: string | null;
  excludedFromInteractions?: boolean;
  manuallyVerified?: boolean;
  onConfirmVerify?: () => void;
  isVerifying?: boolean;
  onAddToProfile?: () => void;
  isInProfile?: boolean;
  isAddingToProfile?: boolean;
  className?: string;
  isDemo?: boolean;
}

export const ExtractedRow: React.FC<ExtractedRowProps> = ({
  medicineName,
  dosage,
  frequency,
  duration,
  confidence,
  instructions,
  ragContext,
  sourceSpan,
  extractionSource,
  vlmDerived,
  needsVerification,
  verificationPrompt,
  excludedFromInteractions,
  manuallyVerified,
  onConfirmVerify,
  isVerifying,
  onAddToProfile,
  isInProfile,
  isAddingToProfile,
  className,
  isDemo
}) => {
  const showVerificationBanner = Boolean(needsVerification && !manuallyVerified);
  const trimmedRagContext = ragContext?.trim();
  const showRagContext = Boolean(
    trimmedRagContext &&
      trimmedRagContext !== "No trusted source information found."
  );

  return (
    <div className={cn("p-4 rounded-lg bg-[var(--color-paper)] border border-[var(--color-border)] flex flex-col gap-3", className)}>
      <div className="flex justify-between items-start flex-wrap gap-4">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-3 flex-wrap">
            <h3 className="font-display font-bold text-xl text-[var(--color-ink)] m-0">{medicineName}</h3>
            <span className="font-mono text-sm bg-[var(--color-brand-light)] text-[var(--color-brand)] px-2 py-0.5 rounded-sm">
              {dosage}
            </span>
            {vlmDerived && (
              <span
                data-testid="vlm-derived-badge"
                title={`Extracted via ${extractionSource || "ollama_vlm"} fallback`}
                className="text-[11px] font-semibold text-ink-light bg-paper-warm px-2 py-0.5 rounded border border-border"
              >
                VLM-derived
              </span>
            )}
            {manuallyVerified && (
              <span className="text-[11px] font-semibold text-success bg-success-light px-2 py-0.5 rounded border border-success/30">
                Verified by user
              </span>
            )}
            {isDemo && (
              <span className="text-xs uppercase tracking-wider font-bold text-[var(--color-signal)] bg-[var(--color-signal-light)] px-1.5 py-0.5 rounded-sm border border-[var(--color-signal)]">
                Demo data
              </span>
            )}
          </div>
          <span className="text-sm text-[var(--color-ink-muted)] bg-[var(--color-border-light)] w-max px-2 py-0.5 rounded-full mt-1">
            {duration}
          </span>
        </div>
        
        {confidence !== undefined && !vlmDerived && (
          <ConfidenceBadge confidence={confidence} />
        )}
      </div>

      {showVerificationBanner && (
        <div
          role="alert"
          data-testid="ocr-verify-banner"
          className="rounded-md border border-signal bg-signal-light px-3 py-2 text-xs text-signal-dark flex flex-wrap items-center justify-between gap-2"
        >
          <div>
            <p className="font-semibold">
              {verificationPrompt || "Please verify this value against your document"}
            </p>
            {excludedFromInteractions && (
              <p className="opacity-90">
                Excluded from automated interaction checks until confirmed.
              </p>
            )}
          </div>
          {onConfirmVerify && (
            <button
              type="button"
              disabled={isVerifying}
              onClick={onConfirmVerify}
              className="rounded bg-signal px-2.5 py-1 text-[11px] font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {isVerifying ? "Confirming..." : "Confirm value"}
            </button>
          )}
        </div>
      )}

      <div className="mt-2 py-3 border-t border-dashed border-[var(--color-border-light)] flex flex-col gap-3">
        <div className="flex flex-col sm:flex-row sm:items-center gap-3 sm:gap-6">
          <span className="text-sm font-medium text-[var(--color-ink-light)]">Frequency:</span>
          <DosageDots pattern={frequency} showLabels={true} size="md" />
        </div>
        
        {instructions && (
          <div className="text-sm text-[var(--color-ink-light)] font-body mt-1">
            <span className="font-medium mr-1 text-ink">Instructions:</span> 
            {instructions}
          </div>
        )}

        {sourceSpan && sourceSpan.snippet && (
          <div
            data-testid="source-span-snippet"
            title={`Page ${sourceSpan.page}${sourceSpan.start_char !== undefined && sourceSpan.start_char !== null ? `, chars ${sourceSpan.start_char}-${sourceSpan.end_char}` : ""}`}
            className="rounded-md border border-border-light bg-white px-3 py-2 text-xs text-ink-light"
          >
            <span className="font-semibold text-ink">
              Original snippet (Page {sourceSpan.page}
              {sourceSpan.start_char !== undefined && sourceSpan.start_char !== null
                ? `, chars ${sourceSpan.start_char}-${sourceSpan.end_char}`
                : ""}
              ):{" "}
            </span>
            <span className="font-mono">&ldquo;{sourceSpan.snippet}&rdquo;</span>
          </div>
        )}
        
        {showRagContext && trimmedRagContext && (
          <div className="mt-1 p-3 rounded-md bg-[var(--color-brand-light)] text-brand-dark text-sm border border-brand/10">
            {trimmedRagContext.split('**').map((part, i) => i % 2 === 1 ? <strong key={i} className="font-semibold text-brand">{part}</strong> : part)}
          </div>
        )}

        {(onAddToProfile || isInProfile) && medicineName !== "Unknown" && (
          <div className="flex items-center justify-end pt-1">
            {isInProfile ? (
              <span className="text-[11px] font-medium text-success">
                Saved in Current Medications
              </span>
            ) : (
              onAddToProfile && (
                <button
                  type="button"
                  disabled={isAddingToProfile}
                  onClick={onAddToProfile}
                  className="rounded-md border border-border bg-white px-2.5 py-1 text-[11px] font-semibold text-ink-light hover:border-brand hover:text-brand disabled:opacity-50 transition-colors"
                >
                  {isAddingToProfile ? "Adding..." : "+ Add to Current Meds"}
                </button>
              )
            )}
          </div>
        )}
      </div>
    </div>
  );
};
