import { create } from "zustand";
import type {
  PrescriptionExtraction,
  ReportChatMessage,
  ReportExplainResult,
} from "@/lib/api";

interface PrescriptionState {
  extraction: PrescriptionExtraction | null;
  reportResult: ReportExplainResult | null;
  chatHistory: ReportChatMessage[];
  uploadedFile: File | null;
  previewUrl: string | null;
  setExtraction: (
    extraction: PrescriptionExtraction,
    file: File | null,
    previewUrl: string | null,
  ) => void;
  setReportResult: (
    reportResult: ReportExplainResult,
    file: File | null,
    previewUrl: string | null,
  ) => void;
  appendChatMessage: (message: ReportChatMessage) => void;
  clearExtraction: () => void;
}

export const usePrescriptionStore = create<PrescriptionState>((set) => ({
  extraction: null,
  reportResult: null,
  chatHistory: [],
  uploadedFile: null,
  previewUrl: null,
  setExtraction: (extraction, uploadedFile, previewUrl) =>
    set({
      extraction,
      reportResult: null,
      chatHistory: [],
      uploadedFile,
      previewUrl,
    }),
  setReportResult: (reportResult, uploadedFile, previewUrl) =>
    set({
      reportResult,
      extraction: {
        status: reportResult.status,
        source: reportResult.source,
        medications: reportResult.medications,
        diagnoses: reportResult.diagnoses,
        extracted_text: reportResult.extracted_text,
      },
      chatHistory: [],
      uploadedFile,
      previewUrl,
    }),
  appendChatMessage: (message) =>
    set((state) => ({
      chatHistory: [...state.chatHistory, message],
    })),
  clearExtraction: () =>
    set({
      extraction: null,
      reportResult: null,
      chatHistory: [],
      uploadedFile: null,
      previewUrl: null,
    }),
}));
