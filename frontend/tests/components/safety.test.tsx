import { fireEvent, render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { CapabilitiesPanel } from "@/components/scanner/CapabilitiesPanel";
import { ExtractedRow } from "@/components/ui/ExtractedRow";

describe("Phase 4 Safety & Traceability UI", () => {
  it("CapabilitiesPanel displays stated limits, DB size, and non-exhaustive notice", () => {
    render(
      <CapabilitiesPanel
        interactionsCount={7}
        allergyClassesCount={3}
        ocrThreshold={0.75}
      />
    );

    const panel = screen.getByTestId("capabilities-panel");
    expect(panel).toHaveTextContent("What this tool can and cannot do");
    expect(panel).toHaveTextContent("7 drug-drug interaction rules and 3 allergy cross-reactivity classes");
    expect(panel).toHaveTextContent("not exhaustive");
    expect(panel).toHaveTextContent("112 in India");
    expect(panel).toHaveTextContent("under 75% confidence");
  });

  it("ExtractedRow shows source snippet, VLM-derived badge, and low-OCR confirmation flow", () => {
    const onVerify = vi.fn();
    render(
      <ExtractedRow
        medicineName="Warfarin"
        dosage="5mg"
        frequency="OD"
        duration="30 days"
        confidence={0.48}
        vlmDerived={true}
        extractionSource="ollama_vlm"
        needsVerification={true}
        excludedFromInteractions={true}
        sourceSpan={{
          page: 2,
          start_char: 44,
          end_char: 66,
          snippet: "Tab Warfarin 5mg OD at bedtime",
        }}
        onConfirmVerify={onVerify}
      />
    );

    expect(screen.getByTestId("vlm-derived-badge")).toHaveTextContent("VLM-derived");
    expect(screen.getByTestId("source-span-snippet")).toHaveTextContent(
      "Original snippet (Page 2, chars 44-66):"
    );
    expect(screen.getByTestId("source-span-snippet")).toHaveTextContent(
      "Tab Warfarin 5mg OD at bedtime"
    );
    expect(screen.getByTestId("ocr-verify-banner")).toHaveTextContent(
      "Please verify this value against your document"
    );
    expect(screen.getByTestId("ocr-verify-banner")).toHaveTextContent(
      "Excluded from automated interaction checks until confirmed."
    );

    fireEvent.click(screen.getByRole("button", { name: "Confirm value" }));
    expect(onVerify).toHaveBeenCalledTimes(1);
  });
});
