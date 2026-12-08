import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { SourceChip } from "@/components/scanner/SourceChip";
import { GlossaryCardList } from "@/components/scanner/GlossaryCardList";
import { ReportChatPanel } from "@/components/scanner/ReportChatPanel";

describe("Phase 3 Source Citations UI", () => {
  it("SourceChip renders publisher, link URL, version, and date", () => {
    render(
      <SourceChip
        chunkId="nci:45164"
        sourceTitle="NCI Dictionary of Cancer Terms"
        publisher="National Cancer Institute (NIH)"
        sourceUrl="https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy"
        sourceVersion="NCI API v1"
        retrievedAt="2025-12-07T14:41:00Z"
      />
    );

    const link = screen.getByRole("link");
    expect(link).toHaveAttribute(
      "href",
      "https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy"
    );
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(link).toHaveTextContent("National Cancer Institute (NIH)");
    expect(link).toHaveTextContent("v. NCI API v1");
    expect(link).toHaveTextContent("2025-12-07");
  });

  it("SourceChip refuses unsafe javascript: URLs and falls back to span", () => {
    render(
      <SourceChip
        sourceTitle="Untrusted URL Test"
        publisher="Local KB"
        sourceUrl="javascript:alert(1)"
        sourceVersion="v1"
        retrievedAt="2026-12-08"
      />
    );

    expect(screen.queryByRole("link")).not.toBeInTheDocument();
    const chip = screen.getByTestId("source-chip");
    expect(chip.tagName.toLowerCase()).toBe("span");
    expect(chip).toHaveTextContent("Local KB");
    expect(chip).toHaveTextContent("v. v1");
    expect(chip).toHaveTextContent("2026-12-08");
  });

  it("GlossaryCardList and ReportChatPanel render structured source chips", () => {
    render(
      <GlossaryCardList
        terms={[
          {
            chunk_id: "medlineplus:biopsy",
            term: "Biopsy",
            domain: "oncology_pathology",
            plain_explanation: "Removes sample tissue for exam.",
            source_title: "MedlinePlus — Biopsy",
            publisher: "U.S. National Library of Medicine",
            source_url: "https://medlineplus.gov/biopsy.html",
            source_version: "2025-12",
            retrieved_at: "2025-12-06T18:52:00Z",
            relevance_score: 0.96,
          },
        ]}
      />
    );
    expect(screen.getByRole("link")).toHaveAttribute(
      "href",
      "https://medlineplus.gov/biopsy.html"
    );
    expect(screen.getByTestId("source-chip")).toHaveTextContent("v. 2025-12");

    render(
      <ReportChatPanel
        reportText="Biopsy sample."
        documentType="pathology_biopsy"
        messages={[
          {
            role: "assistant",
            content: "A biopsy checks cells [medlineplus:biopsy].",
            sources: [
              {
                chunk_id: "openfda:paracetamol",
                source_title: "OpenFDA Drug Label",
                publisher: "U.S. FDA",
                source_url: "https://open.fda.gov",
                source_version: "v2",
                retrieved_at: "2025-12-07T14:42:00Z",
                content: "Relieves pain.",
                relevance_score: 0.95,
              },
            ],
          },
        ]}
        onAppendMessage={vi.fn()}
      />
    );

    const chips = screen.getAllByTestId("source-chip");
    expect(chips).toHaveLength(2);
    expect(chips[1]).toHaveTextContent("U.S. FDA");
    expect(chips[1]).toHaveTextContent("v. v2");
  });
});
