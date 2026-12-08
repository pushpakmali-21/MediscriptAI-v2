import Link from "next/link";

export default function PrivacyPage() {
  return (
    <div className="flex-1 bg-paper px-4 py-16">
      <div className="max-w-3xl mx-auto space-y-6 text-ink-light leading-relaxed">
        <header className="border-b border-border-light pb-6">
          <h1 className="font-display text-3xl font-bold text-ink mb-2">
            Privacy Policy
          </h1>
          <p className="text-sm text-ink-muted">
            <strong>Effective / Last updated:</strong> December 2026 · Policy
            Tier: D2 (Data Minimization &amp; Encrypted Artifact Storage)
          </p>
        </header>

        <div className="rounded-lg border border-brand/30 bg-brand-light p-4 text-sm text-brand-dark">
          <strong>Educational Tool Notice:</strong> MediScript AI is an
          educational explanation tool designed to help you read medical
          terminology and prescription shorthand. It does not provide medical
          advice, clinical diagnosis, or treatment directives.
        </div>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            1. Local-First Processing &amp; Optional Cloud Fallback
          </h2>
          <p>
            By default, MediScript AI runs <strong>100% locally</strong> on the
            deployment host using local OCR/VLM, entity extraction, a local
            medical knowledge base (FAISS RAG), and a local language model
            (Ollama). Under this default configuration, your documents and
            health profile are not transmitted to external AI providers.
          </p>
          <p>
            <strong>Legacy Gemini Cloud Path (Disabled by Default):</strong>{" "}
            If an administrator explicitly disables local LLM mode and enables
            the legacy Gemini fallback (<code className="font-mono">USE_LEGACY_GEMINI=true</code>),
            uploaded prescription data is transmitted to Google&apos;s Gemini
            API for extraction. When enabled, this path is{" "}
            <strong>never used automatically</strong> and requires your{" "}
            <strong>explicit per-request consent</strong> before any data leaves
            your server.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            2. What We Store vs. What We Never Store (D2 Policy)
          </h2>
          <p>
            <strong>Stored (Encrypted &amp; Scoped to Your Account):</strong>
          </p>
          <ul className="list-disc pl-6 space-y-1.5">
            <li>
              <strong>Account credentials:</strong> Email address and an
              Argon2id-hashed password (plaintext passwords are never stored).
            </li>
            <li>
              <strong>Medical profile:</strong> Optional name, age, weight,
              allergies, chronic conditions, current medications, and pregnancy
              safety flag, encrypted at rest.
            </li>
            <li>
              <strong>Document analysis artifacts:</strong> Extracted plain text,
              generated plain-English explanations, structured medication/diagnosis
              summaries, safety alerts, and follow-up Q&amp;A chat history,
              encrypted at rest.
            </li>
          </ul>
          <p>
            <strong>Not Stored (Ephemeral Processing):</strong>
          </p>
          <ul className="list-disc pl-6 space-y-1.5">
            <li>
              <strong>Original uploaded files:</strong> Prescription photos,
              scanned PDFs, and report files are written to an isolated
              temporary directory with randomized filenames solely for text
              extraction and are <strong>deleted immediately</strong> upon
              request completion or failure.
            </li>
            <li>
              <strong>Browser token storage:</strong> Authentication tokens are
              issued exclusively via short-lived{" "}
              <code className="font-mono">HttpOnly</code>,{" "}
              <code className="font-mono">Secure</code>,{" "}
              <code className="font-mono">SameSite=Lax</code> cookies with
              refresh rotation — never in <code className="font-mono">localStorage</code>.
            </li>
            <li>
              <strong>Diagnostic &amp; audit logs:</strong> Operational logs
              record request identifiers, status codes, and timestamps without
              logging drug names, OCR text, or file contents.
            </li>
          </ul>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            3. Retention &amp; Deletion
          </h2>
          <p>
            Stored extracted summaries and chat history are retained for a
            configurable window (default: <strong>30 days</strong>) and are
            automatically purged by a scheduled nightly cleanup job. You may
            delete any individual document summary at any time from your
            Dashboard (<code className="font-mono">DELETE /api/v1/documents/&#123;id&#125;</code>)
            or permanently erase your entire account and all associated records,
            caches, and vector entries from your{" "}
            <Link href="/profile" className="text-brand underline">
              Profile settings
            </Link>{" "}
            (<code className="font-mono">DELETE /api/v1/me</code>).
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            4. Alignment with India&apos;s DPDP Act, 2023
          </h2>
          <p>
            For users in India, personal data and health-related records are
            processed in accordance with the principles of the{" "}
            <strong>Digital Personal Data Protection Act, 2023 (DPDP Act)</strong>:
          </p>
          <ul className="list-disc pl-6 space-y-1.5">
            <li>
              <strong>Notice &amp; Consent:</strong> Data is collected strictly
              for the educational document explanation and safety cross-checking
              purposes stated in this policy, with explicit consent required
              prior to any optional cloud processing.
            </li>
            <li>
              <strong>Right to Access &amp; Correction:</strong> You can view
              and update your stored medical profile and document summaries at
              any time while signed in.
            </li>
            <li>
              <strong>Right to Erasure &amp; Withdrawal of Consent:</strong>{" "}
              Deleting a document or deleting your account immediately withdraws
              processing consent and removes associated records, caches, and
              session tokens.
            </li>
            <li>
              <strong>Security Safeguards:</strong> Column-level authenticated
              encryption (plus host/volume encryption such as FileVault/LUKS),
              Argon2id credential hashing, internal network isolation, and
              strict upload content verification.
            </li>
          </ul>
        </section>

        <section className="space-y-3 border-t border-border-light pt-6 text-xs text-ink-muted">
          <p>
            <strong>Legal Review Notice:</strong> Before operating a public or
            clinical-adjacent deployment, have qualified legal counsel review
            this Privacy Policy, local hosting jurisdiction, and designated
            Grievance Officer contact details.
          </p>
        </section>
      </div>
    </div>
  );
}
