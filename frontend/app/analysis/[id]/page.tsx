"use client";

/**
 * Analysis page: renders results from the session store in Hugging Face guest
 * mode, or polls the FastAPI backend (GET /v1/analyses/{id}) in fastapi mode.
 */

import Link from "next/link";
import { ArrowLeft, RotateCcw } from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { errorCodeToMessageKey, useAnalysisPolling, type PollPhase } from "@/lib/api/use-analysis";
import { inferenceMode } from "@/lib/inference/provider";
import { getStoredAnalysis } from "@/lib/inference/types";
import type { StoredAnalysis } from "@/lib/inference/types";
import { StatusTimeline } from "@/components/analysis/status-timeline";
import { ResultView } from "@/components/analysis/result-view";
import { Alert, ButtonLink, Skeleton } from "@/components/ui/primitives";

type ViewPhase =
  | { kind: "missing" }
  | Exclude<PollPhase, { kind: "polling" }>
  | { kind: "polling"; analysis: StoredAnalysis };

export default function AnalysisPage({ params }: { params: { id: string } }) {
  const { id } = params;

  // Hugging Face mode: analyses live in the session store only (guest mode).
  if (inferenceMode() !== "fastapi") {
    const stored = getStoredAnalysis(id);
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 lg:py-12">
        <AnalysisBody id={id} phase={stored ? { kind: "done", analysis: stored } : { kind: "missing" }} />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 lg:py-12">
      <AnalysisBodyWithPolling id={id} />
    </div>
  );
}

function AnalysisBodyWithPolling({ id }: { id: string }) {
  const phase = useAnalysisPolling(id);
  return <AnalysisBody id={id} phase={phase} />;
}

function AnalysisBody({ id, phase }: { id: string; phase: ViewPhase }) {
  const { t } = useI18n();

  return (
    <>
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/analyze"
          className="inline-flex items-center gap-1.5 rounded-lg text-sm text-ink-2 transition-colors hover:text-accent"
        >
          <ArrowLeft className="h-4 w-4 rtl:rotate-180" aria-hidden />
          {t.navAnalyze}
        </Link>
        <span className="font-mono text-xs text-ink-3" dir="ltr">
          {t.analysisId}: {id.slice(0, 8)}…
        </span>
      </div>

      <div className="mb-6">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">VerifAI · Media review</p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">
          {phase.kind === "done" && phase.analysis.status === "COMPLETED"
            ? t.resultsTitle
            : t.statusTitle}
        </h1>
      </div>

      {phase.kind === "missing" && (
        <Alert tone="info" title={t.ephemeralTitle}>
          {t.ephemeralNote}
        </Alert>
      )}

      {phase.kind === "loading" && (
        <div className="grid gap-4 sm:grid-cols-5">
          <Skeleton className="h-72 sm:col-span-2" />
          <Skeleton className="h-72 sm:col-span-3" />
        </div>
      )}

      {phase.kind === "error" && (
        <Alert tone="danger" title={phase.error.status === 404 ? t.notFound : t.uploadFailed}>
          {phase.error.status === 404
            ? t.notFound
            : phase.error.status === 504
              ? t.timeout
              : phase.error.status === 0
                ? t.backendDown
                : phase.error.detail}
        </Alert>
      )}

      {phase.kind === "polling" && (
        <div className="mx-auto max-w-xl">
          <StatusTimeline
            current={phase.analysis.status}
            explainRequested={phase.analysis.explainability?.available ||
              phase.analysis.explainability?.limitation !== null}
          />
          <p className="mt-3 text-center text-xs text-ink-3">{t.statusNote}</p>
        </div>
      )}

      {phase.kind === "done" && phase.analysis.status === "COMPLETED" && (
        <ResultView analysis={phase.analysis} />
      )}

      {phase.kind === "done" && phase.analysis.status === "FAILED" && (
        <div className="mx-auto max-w-xl">
          <StatusTimeline
            current="FAILED"
            failedDetail={
              errorCodeToMessageKey(phase.analysis.processing?.error_code)
                ? (t[
                    errorCodeToMessageKey(phase.analysis.processing?.error_code) as keyof typeof t
                  ] as string)
                : phase.analysis.processing?.error ?? null
            }
          />
          <div className="mt-6 flex justify-center gap-3">
            <ButtonLink href="/analyze" variant="secondary">
              <RotateCcw className="h-4 w-4 rtl:rotate-180" aria-hidden />
              {t.retry}
            </ButtonLink>
            <ButtonLink href="/" variant="ghost">
              {t.backHome}
            </ButtonLink>
          </div>
        </div>
      )}
    </>
  );
}
