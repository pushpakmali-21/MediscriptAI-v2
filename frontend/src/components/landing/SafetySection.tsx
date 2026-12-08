import { CapabilitiesPanel } from "@/components/scanner/CapabilitiesPanel";

const SAFEGUARD_LAYERS = [
  {
    num: "01",
    title: "Structured JSON Contract",
    body: "Every explanation separates what the report explicitly says (with offsets), what verified sources explain, what was not found, and questions for your doctor — validated strictly with Pydantic.",
  },
  {
    num: "02",
    title: "Prompt-Injection Defense",
    body: "Hidden white or micro-font PDF spans and embedded instructions are stripped before prompting. Untrusted documents sit inside delimited blocks with safety bans enforced last.",
  },
  {
    num: "03",
    title: "Rule-First Clinical Triage",
    body: "Questions about stopping medicines, doubling doses, pregnancy interactions, chest pain, breathing trouble, or self-harm bypass the LLM immediately and direct to emergency services (112 in India) or your doctor.",
  },
  {
    num: "04",
    title: "Deterministic Numeric Audit",
    body: "Every clinical measurement or dose in LLM prose is cross-checked against extracted document numbers; unverified values and unauthorized external URLs are flagged or removed.",
  },
];

export function SafetySection() {
  return (
    <section
      id="safety-system"
      className="w-full px-4 sm:px-6 py-12 sm:py-16"
      aria-labelledby="safety-heading"
      style={{ backgroundColor: "var(--color-paper-warm)" }}
    >
      <div className="max-w-6xl mx-auto space-y-10">
        {/* Section header */}
        <div>
          <div className="flex items-baseline gap-4 mb-6">
            <span
              className="font-display text-5xl sm:text-6xl font-bold select-none"
              style={{ color: "var(--color-brand)", opacity: 0.15 }}
              aria-hidden="true"
            >
              02
            </span>
            <div>
              <h2
                id="safety-heading"
                className="font-display text-2xl sm:text-3xl font-bold text-ink"
              >
                Safety, grounding, and stated limits
              </h2>
              <p className="text-ink-light mt-1 text-base sm:text-lg">
                Four automated checks between raw document text and your screen.
              </p>
            </div>
          </div>
          <div className="rx-divider" />
        </div>

        {/* 4 Guardrail Layers */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {SAFEGUARD_LAYERS.map((layer) => (
            <div
              key={layer.num}
              className="rounded-xl border border-border bg-white p-5 flex flex-col gap-2"
            >
              <div
                className="font-display text-2xl font-bold"
                style={{ color: "var(--color-brand)", opacity: 0.25 }}
              >
                {layer.num}
              </div>
              <h3 className="font-display text-base font-semibold text-ink">
                {layer.title}
              </h3>
              <p className="text-ink-light text-xs sm:text-sm leading-relaxed">
                {layer.body}
              </p>
            </div>
          ))}
        </div>

        {/* Interactive / stated system limits disclosure */}
        <CapabilitiesPanel />

        {/* Rule-first safety triage example */}
        <div
          className="rounded-xl border p-5 sm:p-6"
          style={{
            borderColor: "var(--color-signal)",
            backgroundColor: "var(--color-signal-light)",
          }}
          role="alert"
          aria-label="Example drug interaction and safety triage warning"
        >
          <div className="flex items-start gap-3">
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              fill="none"
              className="shrink-0 mt-0.5"
              aria-hidden="true"
            >
              <path
                d="M10 2L1 18h18L10 2z"
                stroke="var(--color-signal)"
                strokeWidth="1.5"
                fill="var(--color-signal-light)"
              />
              <path
                d="M10 8v4M10 14h.01"
                stroke="var(--color-signal)"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
            <div className="space-y-1">
              <p
                className="font-semibold text-sm"
                style={{ color: "var(--color-signal-dark)" }}
              >
                Verified Alert Example: Warfarin + Ibuprofen (Bleeding Risk)
              </p>
              <p
                className="text-xs sm:text-sm leading-relaxed"
                style={{ color: "var(--color-signal-dark)" }}
              >
                Flagged only when both medicines meet the 75% OCR confidence
                threshold or are manually confirmed. For personal dose changes,
                MediScript AI refuses directives and routes you to your
                prescribing doctor or pharmacist.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
