import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import ProfilePage from "@/app/(dashboard)/profile/page";
import DashboardPage from "@/app/(dashboard)/dashboard/page";
import { ExtractedRow } from "@/components/ui/ExtractedRow";
import { useUserStore } from "@/store/useUserStore";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
  }),
}));

describe("Medical Profile UI & Dashboard Integration", () => {
  beforeEach(() => {
    useUserStore.getState().logout();
    vi.restoreAllMocks();
  });

  it("allows editing allergies, chronic conditions, current medications, pregnancy and lactation flags", async () => {
    useUserStore.getState().setAuth(true, {
      id: "u1",
      email: "patient@example.com",
      name: "Patient",
      role: "user",
    });
    useUserStore.getState().setProfile({
      name: "Patient One",
      age: "34",
      weight: "65",
      allergies: ["Penicillin"],
      chronicConditions: ["Asthma"],
      currentMedicines: ["Metformin"],
      pregnancyFlag: false,
      lactationFlag: false,
      updatedAt: "2026-12-08T10:00:00Z",
    });

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        status: "saved",
        profile: {
          name: "Patient One",
          age: "34",
          weight: "65",
          allergies: ["Penicillin"],
          chronic_conditions: ["Asthma"],
          current_medications: ["Metformin", "Ecosprin"],
          pregnancy_flag: true,
          lactation_flag: true,
          updated_at: "2026-12-09T00:00:00Z",
        },
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ProfilePage />);

    expect(screen.getByText("Penicillin")).toBeInTheDocument();
    expect(screen.getByText("Asthma")).toBeInTheDocument();
    expect(screen.getByText("Metformin")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/^Current Medications & Supplements$/i), {
      target: { value: "Ecosprin" },
    });
    fireEvent.click(screen.getByLabelText(/Include pregnancy safety checks/i));
    fireEvent.click(
      screen.getByLabelText(/Include breastfeeding \/ lactation safety checks/i),
    );
    fireEvent.click(screen.getByRole("button", { name: /Save Profile/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toContain("/v1/profile");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(init.body)).toEqual({
      name: "Patient One",
      age: "34",
      weight: "65",
      allergies: ["Penicillin"],
      chronic_conditions: ["Asthma"],
      current_medications: ["Metformin", "Ecosprin"],
      pregnancy_flag: true,
      lactation_flag: true,
    });

    await waitFor(() =>
      expect(screen.getByText(/Profile saved/i)).toBeInTheDocument(),
    );
  });

  it("syncs ProfilePage form fields when profile hydrates asynchronously after mount", async () => {
    useUserStore.getState().setAuth(true, {
      id: "u1",
      email: "patient@example.com",
      name: "Patient",
      role: "user",
    });

    const { rerender } = render(<ProfilePage />);
    expect(screen.getByLabelText(/Full Name/i)).toHaveValue("");

    act(() => {
      useUserStore.getState().setProfile({
        name: "Hydrated Patient",
        age: "68",
        weight: "70",
        allergies: ["Aspirin"],
        chronicConditions: [],
        currentMedicines: ["Warfarin"],
        pregnancyFlag: false,
        lactationFlag: false,
        updatedAt: "2026-12-08T10:00:00Z",
      });
    });

    rerender(<ProfilePage />);
    expect(screen.getByLabelText(/Full Name/i)).toHaveValue("Hydrated Patient");
    expect(screen.getByText("Warfarin")).toBeInTheDocument();
    expect(screen.getByText(/Older-adult safety checks active/i)).toBeInTheDocument();
  });

  it("validates out-of-range age before submitting", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    render(<ProfilePage />);
    fireEvent.change(screen.getByLabelText(/Age \(years\)/i), {
      target: { value: "180" },
    });
    fireEvent.submit(
      screen.getByRole("button", { name: /Save Profile/i }).closest("form")!,
    );

    expect(screen.getByRole("alert")).toHaveTextContent(
      /Age must be a valid number between 0 and 120/i,
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("displays Current Meds and Safety Flags in Dashboard summary", async () => {
    useUserStore.getState().setAuth(true, {
      id: "u1",
      email: "patient@example.com",
      name: "Patient",
      role: "user",
    });
    useUserStore.getState().setProfile({
      name: "Patient",
      age: "70",
      weight: "64",
      allergies: ["Penicillin"],
      chronicConditions: ["Hypertension"],
      currentMedicines: ["Amlodipine", "Ecosprin"],
      pregnancyFlag: false,
      lactationFlag: true,
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ documents: [] }),
      }),
    );

    render(<DashboardPage />);
    await waitFor(() =>
      expect(screen.getByText("Amlodipine, Ecosprin")).toBeInTheDocument(),
    );
    expect(screen.getByText("70 (65+)")).toBeInTheDocument();
    expect(screen.getByText("Lactation")).toBeInTheDocument();
  });

  it("renders Add to Current Meds button on ExtractedRow", () => {
    const onAdd = vi.fn();
    render(
      <ExtractedRow
        medicineName="Metformin"
        dosage="500mg"
        frequency="1-0-1"
        duration="30 days"
        onAddToProfile={onAdd}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", { name: /\+ Add to Current Meds/i }),
    );
    expect(onAdd).toHaveBeenCalledTimes(1);
  });
});
