"use client";

import React from "react";

function renderInlineFormatting(text: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-ink">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export interface MarkdownReportViewProps {
  content: string;
}

export const MarkdownReportView: React.FC<MarkdownReportViewProps> = ({
  content,
}) => {
  const lines = content.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (keyPrefix: string) => {
    if (listItems.length === 0) return;
    blocks.push(
      <ul
        key={`${keyPrefix}-list`}
        className="my-3 ml-5 list-disc space-y-2 text-ink-light leading-relaxed"
      >
        {listItems.map((item, idx) => (
          <li key={idx}>{renderInlineFormatting(item)}</li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  lines.forEach((rawLine, index) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(`empty-${index}`);
      return;
    }

    if (line.startsWith("### ") || line.startsWith("## ")) {
      flushList(`heading-${index}`);
      const title = line.replace(/^#{2,3}\s+/, "");
      blocks.push(
        <h3
          key={`h-${index}`}
          className="mt-6 mb-2 border-b border-border-light pb-1.5 font-display text-lg font-semibold text-brand first:mt-0"
        >
          {title}
        </h3>,
      );
      return;
    }

    if (line.startsWith("- ") || line.startsWith("* ")) {
      listItems.push(line.slice(2).trim());
      return;
    }

    if (/^\d+\.\s+/.test(line)) {
      listItems.push(line.replace(/^\d+\.\s+/, "").trim());
      return;
    }

    flushList(`para-${index}`);
    blocks.push(
      <p key={`p-${index}`} className="my-2.5 text-ink-light leading-relaxed">
        {renderInlineFormatting(line)}
      </p>,
    );
  });

  flushList("end");

  return <div className="text-[15px]">{blocks}</div>;
};
