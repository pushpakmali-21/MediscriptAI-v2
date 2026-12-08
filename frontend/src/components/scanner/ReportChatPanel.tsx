"use client";

import React, { useState } from "react";
import {
  askReportFollowup,
  type DocumentCategory,
  type ReportChatMessage,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { MarkdownReportView } from "./MarkdownReportView";
import { SourceChip } from "./SourceChip";

const SUGGESTED_QUESTIONS: Record<DocumentCategory, string[]> = {
  pathology_biopsy: [
    "What do the margins or invasion lines mean?",
    "Explain the tumor grade or Gleason score in simple terms.",
    "What questions should I ask my oncologist?",
  ],
  lab_report: [
    "Which values are flagged or outside the normal range?",
    "What do these blood markers check for?",
    "What questions should I bring to my follow-up visit?",
  ],
  radiology: [
    "Explain the 'Impression' section in plain English.",
    "What does 'unremarkable' or 'nodule' mean here?",
    "Which organs were checked in this scan?",
  ],
  prescription: [
    "When and how should I take each medicine?",
    "What are the common side effects or precautions?",
    "Are there any abbreviations like BD or SOS I should understand?",
  ],
  general_clinical: [
    "Summarize the most important takeaway in 3 sentences.",
    "Explain the hardest medical terms in this document.",
    "What should I ask my doctor next?",
  ],
};

export interface ReportChatPanelProps {
  reportText: string;
  documentType: DocumentCategory;
  documentId?: string | null;
  messages: ReportChatMessage[];
  onAppendMessage: (msg: ReportChatMessage) => void;
}

export const ReportChatPanel: React.FC<ReportChatPanelProps> = ({
  reportText,
  documentType,
  documentId,
  messages,
  onAppendMessage,
}) => {
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const prompts =
    SUGGESTED_QUESTIONS[documentType] ?? SUGGESTED_QUESTIONS.general_clinical;

  const sendQuestion = async (rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (!question || isSending) return;

    setError(null);
    const userMessage: ReportChatMessage = { role: "user", content: question };
    onAppendMessage(userMessage);
    setInput("");
    setIsSending(true);

    try {
      const response = await askReportFollowup({
        question,
        reportText,
        documentType,
        documentId,
        history: [...messages, userMessage],
      });
      onAppendMessage({
        role: "assistant",
        content: response.answer,
        safetyTier: response.safety_tier,
        sources: response.retrieved_sources,
      });
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach local Ollama chat endpoint.",
      );
    } finally {
      setIsSending(false);
    }
  };

  return (
    <div className="flex flex-col rounded-xl border border-border bg-white shadow-xs">
      <div className="border-b border-border-light bg-paper-warm px-4 py-3">
        <h3 className="font-display text-base font-semibold text-ink">
          Ask About This Document (Local Gemma RAG)
        </h3>
        <p className="text-xs text-ink-light">
          Answers stay on your device and cite local medical reference sources.
        </p>
      </div>

      <div className="max-h-[420px] min-h-[220px] space-y-4 overflow-y-auto p-4">
        {messages.length === 0 ? (
          <div className="space-y-3">
            <p className="text-sm text-ink-light">
              Try asking a question about a technical word, value, or instruction
              in your document:
            </p>
            <div className="flex flex-wrap gap-2">
              {prompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => sendQuestion(prompt)}
                  className="rounded-full border border-border bg-paper px-3 py-1.5 text-left text-xs font-medium text-ink transition-colors hover:border-brand hover:bg-brand-light"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <div
              key={idx}
              className={
                msg.role === "user"
                  ? "ml-auto max-w-[85%] rounded-xl bg-brand px-4 py-2.5 text-sm text-white"
                  : "mr-auto max-w-[95%] rounded-xl border border-border-light bg-paper px-4 py-3 text-sm text-ink"
              }
            >
              {msg.role === "assistant" &&
                msg.safetyTier === "safety_guidance_redirect" && (
                  <div className="mb-2 inline-block rounded bg-signal-light px-2 py-0.5 text-[11px] font-semibold text-signal-dark border border-signal/30">
                    Safety Redirect — Consult Your Doctor
                  </div>
                )}

              {msg.role === "user" ? (
                <p className="whitespace-pre-wrap">{msg.content}</p>
              ) : (
                <MarkdownReportView content={msg.content} />
              )}

              {msg.role === "assistant" &&
                msg.sources &&
                msg.sources.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5 border-t border-border-light pt-2">
                    {msg.sources.map((src) => (
                      <SourceChip
                        key={src.chunk_id}
                        chunkId={src.chunk_id}
                        sourceTitle={src.source_title}
                        publisher={src.publisher}
                        sourceUrl={src.source_url}
                        sourceVersion={src.source_version}
                        retrievedAt={src.retrieved_at}
                        kbVersion={src.kb_version}
                      />
                    ))}
                  </div>
                )}
            </div>
          ))
        )}

        {isSending && (
          <div className="mr-auto flex items-center gap-2 rounded-xl border border-border-light bg-paper px-4 py-2.5 text-xs text-ink-light">
            <span className="h-3 w-3 animate-spin rounded-full border-2 border-border border-t-brand" />
            Gemma 7B is checking your document and local medical glossary...
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mx-4 mb-3 rounded-lg border border-signal bg-signal-light px-3 py-2 text-xs text-signal-dark"
        >
          {error}
        </div>
      )}

      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendQuestion(input);
        }}
        className="flex gap-2 border-t border-border-light p-3"
      >
        <label htmlFor="report-chat-input" className="sr-only">
          Ask a question about your report
        </label>
        <input
          id="report-chat-input"
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about a term or finding (e.g., What does 'margins clear' mean?)"
          className="flex-1 rounded-lg border border-border bg-paper px-3 py-2 text-sm text-ink placeholder:text-ink-muted focus:border-brand focus:outline-none"
          disabled={isSending}
        />
        <Button type="submit" size="sm" loading={isSending} disabled={!input.trim()}>
          Ask
        </Button>
      </form>
    </div>
  );
};
