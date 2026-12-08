import Link from "next/link";
import { HeroSection } from "@/components/landing/HeroSection";
import { FeaturesSection } from "@/components/landing/FeaturesSection";
import { SafetySection } from "@/components/landing/SafetySection";
import { Footer } from "@/components/layout/Footer";

export default function LandingPage() {
  return (
    <>
      <HeroSection />

      <div className="rx-divider max-w-6xl mx-auto" aria-hidden="true" />

      <FeaturesSection />

      <SafetySection />

      {/* Bottom CTA section */}
      <section
        className="w-full px-4 sm:px-6 py-14 sm:py-16 text-center"
        aria-labelledby="cta-heading"
      >
        <div className="max-w-2xl mx-auto">
          <h2
            id="cta-heading"
            className="font-display text-2xl sm:text-3xl font-bold text-ink mb-3"
          >
            Analyze a medical report or prescription locally.
          </h2>
          <p className="text-ink-light mb-7 text-base sm:text-lg">
            Upload a PDF, image, or paste text. Get plain-English findings,
            verified source links, and span traceability in seconds.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-3">
            <Link
              href="/scan"
              className="inline-flex items-center justify-center gap-2 px-8 py-3.5 font-semibold rounded-lg border transition-colors"
              style={{
                backgroundColor: "var(--color-brand)",
                borderColor: "var(--color-brand-dark)",
                color: "white",
              }}
            >
              Open document scanner
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M3 8h10m0 0L9 4m4 4L9 12"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </Link>
            <Link
              href="/privacy"
              className="inline-flex items-center justify-center px-6 py-3.5 font-semibold rounded-lg border text-ink hover:bg-paper-warm transition-colors"
              style={{ borderColor: "var(--color-border)" }}
            >
              Read D2 Privacy Policy
            </Link>
          </div>
        </div>
      </section>

      <Footer />
    </>
  );
}
