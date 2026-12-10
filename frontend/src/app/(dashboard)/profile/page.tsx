"use client";

import { useUserStore, type UserProfile } from "@/store/useUserStore";
import { usePrescriptionStore } from "@/store/usePrescriptionStore";
import { deleteAccount, updateMedicalProfile } from "@/lib/api";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/Button";
import {
  ProfileTagInput,
  mergeTagEntries,
} from "@/components/dashboard/ProfileTagInput";

const ALLERGY_SUGGESTIONS = [
  "Penicillin",
  "Amoxicillin",
  "NSAIDs",
  "Aspirin",
  "Sulfa drugs",
];

const CONDITION_SUGGESTIONS = [
  "Hypertension",
  "Type 2 Diabetes",
  "Asthma",
  "Kidney Disease",
  "Liver Disease",
];

const MEDICATION_SUGGESTIONS = [
  "Metformin",
  "Warfarin",
  "Aspirin",
  "Paracetamol",
  "Alcohol",
];

function getProfileSyncKey(profile: UserProfile | null): string {
  if (!profile) return "empty";
  return [
    profile.updatedAt ?? "",
    profile.name,
    profile.age,
    profile.weight,
    profile.allergies.join("|"),
    profile.chronicConditions.join("|"),
    profile.currentMedicines.join("|"),
    String(Boolean(profile.pregnancyFlag)),
    String(Boolean(profile.lactationFlag)),
  ].join("::");
}

function getAgeGroupLabel(ageStr: string): string | null {
  const trimmed = ageStr.trim();
  if (!trimmed) return null;
  const age = Number(trimmed);
  if (!Number.isFinite(age) || age < 0 || age > 120) return null;
  if (age < 18) return "Pediatric safety checks active (< 18 years)";
  if (age >= 65) return "Older-adult safety checks active (65+ years)";
  return "Adult profile (18–64 years)";
}

interface ProfileFormProps {
  profile: UserProfile | null;
  isSaved: boolean;
  isSaving: boolean;
  onSave: (nextProfile: UserProfile) => Promise<void>;
  onValidationError: (message: string | null) => void;
}

function ProfileForm({
  profile,
  isSaved,
  isSaving,
  onSave,
  onValidationError,
}: ProfileFormProps) {
  const [name, setName] = useState(profile?.name || "");
  const [age, setAge] = useState(profile?.age || "");
  const [weight, setWeight] = useState(profile?.weight || "");
  const [allergies, setAllergies] = useState<string[]>(
    profile?.allergies ?? [],
  );
  const [chronicConditions, setChronicConditions] = useState<string[]>(
    profile?.chronicConditions ?? [],
  );
  const [currentMedicines, setCurrentMedicines] = useState<string[]>(
    profile?.currentMedicines ?? [],
  );
  const [pregnancyFlag, setPregnancyFlag] = useState(
    Boolean(profile?.pregnancyFlag),
  );
  const [lactationFlag, setLactationFlag] = useState(
    Boolean(profile?.lactationFlag),
  );

  const [allergyDraft, setAllergyDraft] = useState("");
  const [conditionDraft, setConditionDraft] = useState("");
  const [medDraft, setMedDraft] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    onValidationError(null);

    const trimmedAge = age.trim();
    if (trimmedAge) {
      const ageNum = Number(trimmedAge);
      if (!Number.isFinite(ageNum) || ageNum < 0 || ageNum > 120) {
        onValidationError("Age must be a valid number between 0 and 120.");
        return;
      }
    }

    const trimmedWeight = weight.trim();
    if (trimmedWeight) {
      const weightNum = Number(trimmedWeight);
      if (!Number.isFinite(weightNum) || weightNum < 0.5 || weightNum > 500) {
        onValidationError(
          "Weight must be a valid number between 0.5 and 500 kg.",
        );
        return;
      }
    }

    const finalAllergies = mergeTagEntries(allergies, allergyDraft);
    const finalConditions = mergeTagEntries(chronicConditions, conditionDraft);
    const finalMeds = mergeTagEntries(currentMedicines, medDraft);

    setAllergies(finalAllergies);
    setChronicConditions(finalConditions);
    setCurrentMedicines(finalMeds);
    setAllergyDraft("");
    setConditionDraft("");
    setMedDraft("");

    await onSave({
      name: name.trim(),
      age: trimmedAge,
      weight: trimmedWeight,
      allergies: finalAllergies,
      chronicConditions: finalConditions,
      currentMedicines: finalMeds,
      pregnancyFlag,
      lactationFlag,
    });
  };

  const ageGroupHint = getAgeGroupLabel(age);

  return (
    <form
      onSubmit={handleSubmit}
      className="space-y-8 bg-white p-6 sm:p-10 rounded-xl shadow-sm border border-[var(--color-border)]"
    >
      <section>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-6 pb-4 border-b border-[var(--color-border-light)]">
          <h2 className="font-display text-xl font-bold text-ink">
            Personal Information
          </h2>
          {profile?.updatedAt && (
            <span className="text-xs font-mono text-ink-muted">
              Last updated: {new Date(profile.updatedAt).toLocaleDateString()}
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label
              htmlFor="profile-name"
              className="block text-sm font-semibold text-ink mb-2"
            >
              Full Name
            </label>
            <input
              id="profile-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              maxLength={120}
              className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
              placeholder="e.g. John Doe"
            />
          </div>
          <div className="grid grid-cols-2 gap-6">
            <div>
              <label
                htmlFor="profile-age"
                className="block text-sm font-semibold text-ink mb-2"
              >
                Age (years)
              </label>
              <input
                id="profile-age"
                type="number"
                min={0}
                max={120}
                step="1"
                value={age}
                onChange={(e) => setAge(e.target.value)}
                className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
                placeholder="e.g. 45"
              />
            </div>
            <div>
              <label
                htmlFor="profile-weight"
                className="block text-sm font-semibold text-ink mb-2"
              >
                Weight (kg)
              </label>
              <input
                id="profile-weight"
                type="number"
                min={0.5}
                max={500}
                step="0.1"
                value={weight}
                onChange={(e) => setWeight(e.target.value)}
                className="appearance-none block w-full px-4 py-2.5 border border-[var(--color-border)] rounded-md shadow-sm placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand focus:border-brand sm:text-sm bg-[var(--color-paper-warm)] text-ink"
                placeholder="e.g. 70"
              />
            </div>
          </div>
        </div>
        {ageGroupHint && (
          <p className="mt-3 text-xs font-medium text-brand-dark">
            {ageGroupHint}
          </p>
        )}
      </section>

      <section>
        <h2 className="font-display text-xl font-bold text-ink flex items-center gap-2 mb-6 pb-4 border-b border-[var(--color-border-light)]">
          Medical Details &amp; Safety Context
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
            Stored encrypted under our D2 retention policy and checked locally
            for{" "}
            <strong>
              allergies, drug interactions, conditions, age-group warnings, and
              pregnancy/lactation risks
            </strong>{" "}
            when analyzing your prescriptions.
          </p>
        </div>

        <div className="space-y-6">
          <ProfileTagInput
            id="profile-allergies"
            label="Known Allergies"
            helperText="Checks direct allergen matches, brand names, and drug-class cross-reactivity (e.g., Penicillin ↔ Cephalosporins)."
            placeholder="Type an allergy (e.g. Penicillin, Aspirin) and press Enter"
            items={allergies}
            draftValue={allergyDraft}
            onDraftChange={setAllergyDraft}
            onChange={setAllergies}
            suggestions={ALLERGY_SUGGESTIONS}
          />

          <ProfileTagInput
            id="profile-conditions"
            label="Chronic Conditions"
            helperText="Checked against verified drug contraindication labels."
            placeholder="Type a condition (e.g. Hypertension, Asthma) and press Enter"
            items={chronicConditions}
            draftValue={conditionDraft}
            onDraftChange={setConditionDraft}
            onChange={setChronicConditions}
            suggestions={CONDITION_SUGGESTIONS}
          />

          <ProfileTagInput
            id="profile-current-meds"
            label="Current Medications & Supplements"
            helperText="Checked for drug-drug interactions with newly prescribed medicines (regional brand names supported)."
            placeholder="Type a current medication (e.g. Warfarin, Metformin, Alcohol) and press Enter"
            items={currentMedicines}
            draftValue={medDraft}
            onDraftChange={setMedDraft}
            onChange={setCurrentMedicines}
            suggestions={MEDICATION_SUGGESTIONS}
          />

          <div className="space-y-2.5 pt-2 border-t border-[var(--color-border-light)]">
            <label className="flex items-center gap-2.5 text-sm text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={pregnancyFlag}
                onChange={(e) => setPregnancyFlag(e.target.checked)}
                className="h-4 w-4 rounded border-[var(--color-border)] accent-brand"
              />
              <span>Include pregnancy safety checks</span>
            </label>
            <label className="flex items-center gap-2.5 text-sm text-ink cursor-pointer">
              <input
                type="checkbox"
                checked={lactationFlag}
                onChange={(e) => setLactationFlag(e.target.checked)}
                className="h-4 w-4 rounded border-[var(--color-border)] accent-brand"
              />
              <span>Include breastfeeding / lactation safety checks</span>
            </label>
          </div>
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
  );
}

export default function ProfilePage() {
  const { profile, setProfile, logout } = useUserStore();
  const clearExtraction = usePrescriptionStore(
    (state) => state.clearExtraction,
  );
  const router = useRouter();

  const [isSaved, setIsSaved] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  const handleSaveProfile = async (nextProfile: UserProfile) => {
    setError(null);
    setIsSaving(true);
    try {
      const updated = await updateMedicalProfile(nextProfile);
      setProfile(updated);
      setIsSaved(true);
      setTimeout(() => setIsSaved(false), 3000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save profile.");
    } finally {
      setIsSaving(false);
    }
  };

  const handleExportProfile = () => {
    if (!profile) return;
    const blob = new Blob([JSON.stringify(profile, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "mediscript-medical-profile.json";
    a.click();
    URL.revokeObjectURL(url);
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
      setError(
        err instanceof Error ? err.message : "Failed to delete account.",
      );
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

        <ProfileForm
          key={getProfileSyncKey(profile)}
          profile={profile}
          isSaved={isSaved}
          isSaving={isSaving}
          onSave={handleSaveProfile}
          onValidationError={setError}
        />

        <section className="bg-white p-6 sm:p-8 rounded-xl shadow-sm border border-[var(--color-border)]">
          <h2 className="font-display text-lg font-bold text-ink mb-2">
            Export Medical Profile
          </h2>
          <p className="text-sm text-ink-light mb-4">
            Download a JSON copy of your currently saved Medical Profile under
            DPDP data-portability controls.
          </p>
          <Button
            type="button"
            variant="secondary"
            onClick={handleExportProfile}
            disabled={!profile}
          >
            Download Profile JSON
          </Button>
        </section>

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
