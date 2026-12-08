import type { Metadata } from "next";
import localFont from "next/font/local";
import "./globals.css";
import { Header } from "@/components/layout/Header";

const fraunces = localFont({
  src: "../fonts/fraunces-latin.woff2",
  variable: "--font-fraunces",
  display: "swap",
  weight: "400 800",
});

const interTight = localFont({
  src: "../fonts/inter-tight-latin.woff2",
  variable: "--font-inter-tight",
  display: "swap",
  weight: "400 700",
});

const jetbrainsMono = localFont({
  src: "../fonts/jetbrains-mono-latin.woff2",
  variable: "--font-jetbrains-mono",
  display: "swap",
  weight: "400 600",
});

const caveat = localFont({
  src: "../fonts/caveat-latin.woff2",
  variable: "--font-caveat",
  display: "swap",
  weight: "400 700",
});

export const metadata: Metadata = {
  title: {
    default: "MediScript AI — Local Medical Report & Prescription Explainer",
    template: "%s | MediScript AI",
  },
  description:
    "Explain pathology biopsies, lab panels, imaging scans, and handwritten prescriptions in plain English — 100% locally via Ollama, verified medical RAG citations, and safety guardrails.",
  openGraph: {
    title: "MediScript AI — Local Medical Report & Prescription Explainer",
    description:
      "Plain-English explanations for medical reports and prescriptions with traceable document spans, verified source citations, and OCR safety gates.",
    type: "website",
    siteName: "MediScript AI",
    locale: "en_US",
  },
  robots: {
    index: true,
    follow: true,
  },
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"
  ),
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${fraunces.variable} ${interTight.variable} ${jetbrainsMono.variable} ${caveat.variable}`}
    >
      <body className="bg-paper text-ink antialiased min-h-screen flex flex-col font-body">
        <Header />
        <main className="flex-1 flex flex-col" id="main-content">
          {children}
        </main>
      </body>
    </html>
  );
}
