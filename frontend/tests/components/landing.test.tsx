import { fireEvent, render, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import LandingPage from "@/app/page";

describe("Redesigned MediScript AI v2 Homepage", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
        json: async () => ({}),
      })
    );
  });

  it("renders updated multi-document hero and toggles between report and prescription demos", () => {
    render(<LandingPage />);

    expect(
      screen.getByRole("heading", {
        level: 1,
        name: /Medical reports & prescriptions,\s*plainly explained\./i,
      })
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/100% Local Offline AI · Ollama Gemma 7B \+ Verified Medical RAG/i)
    ).not.toBeInTheDocument();

    // Default tab shows pathology/lab findings and verified source chips
    expect(screen.getAllByText("Gleason score 3+4=7").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByTestId("source-chip").length).toBeGreaterThanOrEqual(2);

    // Switch to Handwritten Prescription + OCR Gate tab
    fireEvent.click(
      screen.getByRole("tab", { name: /Handwritten Prescription \+ OCR Gate/i })
    );
    expect(screen.getByText("Doctor’s prescription")).toBeInTheDocument();
    expect(screen.getByText(/extracted at 65% confidence/i)).toBeInTheDocument();
    expect(
      screen.getByText(/excluded from interaction checks until confirmed/i)
    ).toBeInTheDocument();
  });

  it("updates ShorthandDecoder readout cleanly and shows safety limits without dead footer links", () => {
    render(<LandingPage />);

    fireEvent.click(screen.getByRole("button", { name: "BD" }));
    expect(screen.getByText("Twice daily")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Stat" }));
    expect(
      screen.getByText(/Immediately \/ single urgent dose/i)
    ).toBeInTheDocument();

    expect(screen.getByTestId("capabilities-panel")).toHaveTextContent(
      "What this tool can and cannot do"
    );
    expect(screen.queryByRole("link", { name: "Contact" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Privacy Policy" })).toHaveAttribute(
      "href",
      "/privacy"
    );
  });
});
