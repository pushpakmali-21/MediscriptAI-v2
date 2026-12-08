import Link from "next/link";

export default function TermsPage() {
  return (
    <div className="flex-1 bg-paper px-4 py-16">
      <div className="max-w-3xl mx-auto space-y-6 text-ink-light leading-relaxed">
        <header className="border-b border-border-light pb-6">
          <h1 className="font-display text-3xl font-bold text-ink mb-2">
            Terms of Service
          </h1>
          <p className="text-sm text-ink-muted">
            <strong>Effective / Last updated:</strong> December 2026
          </p>
        </header>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            1. Educational Explanation Tool — Not Medical Advice
          </h2>
          <p>
            <strong>
              MediScript AI is an educational explanation tool, not a medical
              device, clinical decision support system, or healthcare provider.
            </strong>{" "}
            Outputs—including OCR transcriptions, plain-English explanations,
            glossary definitions, dosage breakdowns, and interaction notices—are
            provided strictly for informational and educational purposes.
          </p>
          <p>
            Nothing produced by MediScript AI constitutes medical advice,
            diagnosis, prognosis, or a recommendation to start, stop, or alter
            any medication or dosage. Always consult a qualified physician,
            oncologist, or licensed pharmacist before acting on any medical
            document.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            2. Verification of Automated Output
          </h2>
          <p>
            Handwritten prescriptions, scanned PDFs, and medical documents can
            be misread by automated OCR or language models. Absence of an
            interaction alert does not guarantee medication safety. You must
            verify every extracted medicine name, strength, frequency, and
            instruction against the original physical document issued by your
            clinician.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            3. Processing, Storage &amp; Optional Cloud Fallback
          </h2>
          <p>
            By default, all document analysis runs locally on the deployment
            host. Original uploaded files are deleted immediately after text
            extraction, while extracted text, explanations, profile settings, and
            chat history are stored encrypted under our{" "}
            <Link href="/privacy" className="text-brand underline">
              Privacy Policy (D2 retention)
            </Link>{" "}
            until retention expiry or user-initiated deletion.
          </p>
          <p>
            If the deployment operator enables the optional legacy Google Gemini
            fallback, document content will only be transmitted to Google upon
            your explicit per-request consent.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            4. Account Security &amp; Acceptable Use
          </h2>
          <p>
            You are responsible for safeguarding your account credentials and
            uploading only lawful documents you are authorized to access (PDF,
            PNG, JPEG, or plain text within size and page limits). Attempting to
            upload malformed, executable, or polyglot payloads, or bypassing rate
            limits and authentication controls, is prohibited.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="font-display text-xl font-bold text-ink mt-6">
            5. Governing Law &amp; DPDP Act Notice
          </h2>
          <p>
            For users located in India, personal data handling is aligned with
            the Digital Personal Data Protection Act, 2023 (DPDP Act), including
            your right to withdraw consent and request immediate account and
            data erasure via your Profile or{" "}
            <code className="font-mono">DELETE /api/v1/me</code>.
          </p>
        </section>

        <section className="space-y-3 border-t border-border-light pt-6 text-xs text-ink-muted">
          <p>
            <strong>Legal Review Notice:</strong> Have qualified legal counsel
            review these Terms of Service before any public deployment.
          </p>
        </section>
      </div>
    </div>
  );
}
