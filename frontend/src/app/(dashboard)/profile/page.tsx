"use client";

import { useUserStore } from "@/store/useUserStore";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";
import { deleteAccount, updateMedicalProfile } from "@/lib/api";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/Button";

export default function ProfilePage() {
  const { profile, setProfile, logout } = useUserStore();
  const clearExtraction = usePrescriptionStore((state) => state.clearExtraction);
  const router = useRouter();

  const [isSaved, setIsSaved] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  const [formData, setFormData] = useState({
    name: profile?.name || "",
    age: profile?.age || "",
    weight: profile?.weight || "",
    allergies: profile?.allergies?.join(", ") || "",
    chronicConditions: profile?.chronicConditions?.join(", ") || "",
    pregnancyFlag: Boolean(profile?.pregnancyFlag),
  });

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsSaving(true);
    try {
      const updated = await updateMedicalProfile({
        name: formData.name,
        age: formData.age,
        weight: formData.weight,
        allergies: formData.allergies
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        chronicConditions: formData.chronicConditions
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        currentMedicines: profile?.currentMedicines || [],
        pregnancyFlag: formData.pregnancyFlag,
      });
      setProfile(updated);
      setIsSaved(true);
      setTimeout(() => setIsSaved(false), 3000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save profile.");
    } finally {
      setIsSaving(false);
    }
  };

  const handleDeleteAccount = async () => {
    setIsDeleting(true);
    setError(null);
    try {
      await deleteAccount();
      logout();
      clearExtraction();
      router.push("/login");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete account.");
      setIsDeleting(false);
    }
  };

  return (
    <div className="flex-1 bg-[var(--color-paper)] px-4 py-8 sm:py-12">
      <div className="max-w-3xl mx-auto space-y-8">
        <header>
          <h1 className="font-display text-3xl font-bold text-ink">
            Medical Profile
          </h1>
          <p className="text-ink-light mt-1">
            Manage your encrypted health profile and account data controls.
          </p>
        </header>

        {error && (
          <div
            role="alert"
            className="rounded-lg border border-signal bg-signal-light p-4 text-sm text-signal-dark"
          >
            {error}
          </div>
        )}

        <form
          onSubmit={handleSave}
          className="space-y-8 bg-white p-6 sm:p-10 rounded-xl shadow-sm border border-[var(--color-border)]"
        >
          <section>
            <h2 className="font-display text-xl font-bold text-ink flex items-center gap-2 mb-6 pb-4 border-b border-[var(--color-border-light)]">
              Personal Information
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                <label className="block text-sm font-semibold text-ink mb-2">
                  Full Name
                </label>
                <input
                  type="text"
                  value={formData.name}
                  onChange={(e) =>
                    setFormData({ ...formData, name: e.target.value })
                  }
                  className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
                  placeholder="e.g. John Doe"
                />
              </div>
              <div className="grid grid-cols-2 gap-6">
                <div>
                  <label className="block text-sm font-semibold text-ink mb-2">
                    Age
                  </label>
                  <input
                    type="number"
                    value={formData.age}
                    onChange={(e) =>
                      setFormData({ ...formData, age: e.target.value })
                    }
                    className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
                    placeholder="e.g. 45"
                  />
                </div>
                <div>
                  <label className="block text-sm font-semibold text-ink mb-2">
                    Weight (kg)
                  </label>
                  <input
                    type="number"
                    value={formData.weight}
                    onChange={(e) =>
                      setFormData({ ...formData, weight: e.target.value })
                    }
                    className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
                    placeholder="e.g. 70"
                  />
                </div>
              </div>
            </div>
          </section>

          <section>
            <h2 className="font-display text-xl font-bold text-ink flex items-center gap-2 mb-6 pb-4 border-b border-[var(--color-border-light)]">
              Medical Details
            </h2>

            <div className="bg-[var(--color-brand-light)] text-brand-dark p-4 rounded-lg mb-6 border border-brand/20 text-sm flex gap-3">
              <svg
                width="20"
                height="20"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                className="shrink-0 mt-0.5"
              >
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
              </svg>
              <p>
                Stored encrypted under our D2 retention policy and used locally
                to check potential <strong>drug interactions or allergies</strong>{" "}
                when analyzing your documents.
              </p>
            </div>

            <div className="space-y-6">
              <div>
                <label className="block text-sm font-semibold text-ink mb-2">
                  Known Allergies
                </label>
                <textarea
                  value={formData.allergies}
                  onChange={(e) =>
                    setFormData({ ...formData, allergies: e.target.value })
                  }
                  className="appearance-none block w-full px-4 py-3 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink resize-none h-24"
                  placeholder="e.g. Penicillin, Peanuts (comma separated)"
                ></textarea>
              </div>
              <div>
                <label className="block text-sm font-semibold text-ink mb-2">
                  Chronic Conditions
                </label>
                <textarea
                  value={formData.chronicConditions}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      chronicConditions: e.target.value,
                    })
                  }
                  className="appearance-none block w-full px-4 py-3 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink resize-none h-24"
                  placeholder="e.g. Hypertension, Type 2 Diabetes (comma separated)"
                ></textarea>
              </div>
              <label className="flex items-center gap-2 text-sm text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={formData.pregnancyFlag}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      pregnancyFlag: e.target.checked,
                    })
                  }
                  className="h-4 w-4 rounded border-[var(--color-border)] accent-brand"
                />
                Include pregnancy / lactation safety checks
              </label>
            </div>
          </section>

          <div className="pt-4 flex items-center justify-end gap-4">
            {isSaved && (
              <span className="text-sm font-medium text-[var(--color-success)] flex items-center gap-1.5">
                Profile saved
              </span>
            )}
            <Button type="submit" loading={isSaving} disabled={isSaving}>
              Save Profile
            </Button>
          </div>
        </form>

        <section className="bg-white p-6 sm:p-8 rounded-xl shadow-sm border border-signal/40">
          <h2 className="font-display text-lg font-bold text-signal-dark mb-2">
            Delete Account &amp; All Data
          </h2>
          <p className="text-sm text-ink-light mb-4">
            Permanently erase your user account, encrypted medical profile,
            extracted document records, chat history, and cached entries
            immediately.
          </p>
          {!confirmDelete ? (
            <Button
              type="button"
              variant="secondary"
              onClick={() => setConfirmDelete(true)}
            >
              Delete My Account
            </Button>
          ) : (
            <div className="flex flex-wrap items-center gap-3">
              <Button
                type="button"
                variant="primary"
                onClick={handleDeleteAccount}
                loading={isDeleting}
                disabled={isDeleting}
              >
                Confirm Permanent Deletion
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => setConfirmDelete(false)}
                disabled={isDeleting}
              >
                Cancel
              </Button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
