"use client";

import { ExternalLink } from "lucide-react";

export interface SourceChipProps {
  sourceTitle: string;
  publisher?: string | null;
  sourceUrl?: string | null;
  sourceVersion?: string | null;
  retrievedAt?: string | null;
  kbVersion?: string | null;
  chunkId?: string | null;
}

function isSafeHttpUrl(url?: string | null): url is string {
  if (!url) return false;
  const trimmed = url.trim();
  return /^https?:\/\//i.test(trimmed);
}

function formatRetrievedDate(raw?: string | null): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const match = trimmed.match(/^(\d{4}-\d{2}-\d{2})/);
  if (match) return match[1];
  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) return trimmed;
  return parsed.toISOString().slice(0, 10);
}

export function SourceChip({
  sourceTitle,
  publisher,
  sourceUrl,
  sourceVersion,
  retrievedAt,
  kbVersion,
  chunkId,
}: SourceChipProps) {
  const safeUrl = isSafeHttpUrl(sourceUrl) ? sourceUrl.trim() : null;
  const dateLabel = formatRetrievedDate(retrievedAt);
  const versionLabel = sourceVersion?.trim() || kbVersion?.trim() || null;
  const publisherLabel = publisher?.trim() || sourceTitle;

  const metaParts: string[] = [];
  if (publisher && publisher.trim() !== sourceTitle.trim()) {
    metaParts.push(sourceTitle);
  }
  if (versionLabel) {
    metaParts.push(`v. ${versionLabel}`);
  }
  if (dateLabel) {
    metaParts.push(dateLabel);
  }

  const chipBody = (
    <>
      <span className="font-semibold">{publisherLabel}</span>
      {metaParts.length > 0 && (
        <span className="text-[10px] opacity-85">
          {" "}
          &middot; {metaParts.join(" · ")}
        </span>
      )}
      {safeUrl && <ExternalLink className="ml-1 inline h-3 w-3 shrink-0" />}
    </>
  );

  const sharedClasses =
    "inline-flex flex-wrap items-center gap-0.5 rounded-md border border-brand/20 bg-brand-light px-2 py-0.5 text-[11px] text-brand transition-colors";

  if (safeUrl) {
    return (
      <a
        href={safeUrl}
        target="_blank"
        rel="noopener noreferrer"
        data-testid="source-chip"
        data-chunk-id={chunkId || undefined}
        title={chunkId ? `${sourceTitle} (${chunkId})` : sourceTitle}
        className={`${sharedClasses} hover:bg-brand/15 hover:underline`}
      >
        {chipBody}
      </a>
    );
  }

  return (
    <span
      data-testid="source-chip"
      data-chunk-id={chunkId || undefined}
      title={chunkId ? `${sourceTitle} (${chunkId})` : sourceTitle}
      className={sharedClasses}
    >
      {chipBody}
    </span>
  );
}
