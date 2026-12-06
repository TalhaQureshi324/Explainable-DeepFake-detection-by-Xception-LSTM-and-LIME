"use client";

import { useState } from "react";
import {
  AlertTriangle,
  CircleCheck,
  CircleX,
  FileText,
  Gauge,
  ImageIcon,
  Info,
  Layers3,
  ScanEye,
  Settings2,
  Video,
} from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { artifactUrl } from "@/lib/api/client";
import type { AnalysisResponse } from "@/lib/api/types";
import {
  Alert,
  Badge,
  ButtonLink,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/primitives";
import { WindowsChart } from "./windows-chart";

const METHOD_KEY: Record<string, "methodFull" | "methodEnsemble" | "methodReplicated"> = {
  full_sequence: "methodFull",
  sliding_window_ensemble: "methodEnsemble",
  replicated_frame_sequence: "methodReplicated",
};

const TABS = [
  { id: "overview", label: "Overview", icon: Gauge },
  { id: "evidence", label: "LIME evidence", icon: ScanEye },
  { id: "frames", label: "Frame analysis", icon: Layers3 },
  { id: "technical", label: "Technical details", icon: Settings2 },
] as const;

type TabId = (typeof TABS)[number]["id"];

function fmtSeconds(s: number | null | undefined): string {
  if (s === null || s === undefined) return "—";
  return s >= 1 ? `${s.toFixed(1)}s` : `${Math.round(s * 1000)}ms`;
}

function fmtTimestamp(s: number | null): string {
  if (s === null) return "—";
  const minutes = Math.floor(s / 60);
  const seconds = Math.floor(s % 60);
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

function MetaRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-line py-3 last:border-b-0">
      <dt className="shrink-0 text-xs text-ink-3">{label}</dt>
      <dd className="break-all text-right font-mono text-xs text-ink-1">{children}</dd>
    </div>
  );
}

function EmptyArtifact({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-44 flex-col items-center justify-center rounded-xl border border-dashed border-line bg-surface-2 px-5 py-8 text-center">
      <ImageIcon className="h-6 w-6 text-ink-3" aria-hidden />
      <p className="mt-3 max-w-sm text-sm leading-6 text-ink-2">{children}</p>
    </div>
  );
}

export function ResultView({ analysis }: { analysis: AnalysisResponse }) {
  const { t } = useI18n();
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const p = analysis.prediction;
  const m = analysis.media;
  if (!p) return null;

  const fake = p.label === "FAKE";
  const real = p.label === "REAL";
  const faceUrl = artifactUrl(analysis.artifacts?.processed_face);
  const limeUrl = artifactUrl(analysis.artifacts?.lime);
  const isImage = m?.type === "image";
  const score = p.fake_score ?? null;
  const threshold = p.threshold ?? null;
  const methodKey = METHOD_KEY[p.method];
  const method = methodKey ? t[methodKey] : p.method;
  const scorePosition = Math.max(0, Math.min(1, score ?? 0)) * 100;
  const thresholdPosition = Math.max(0, Math.min(1, threshold ?? 0)) * 100;

  const renderImage = (src: string, alt: string) => (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={src} alt={alt} className="mx-auto max-h-[440px] w-full object-contain" />
  );

  return (
    <div className="space-y-5">
      <Card>
        <CardContent className="flex flex-col gap-4 p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5">
          <div className="flex min-w-0 items-center gap-3">
            <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-accent/10 text-accent">
              {isImage ? <ImageIcon className="h-5 w-5" aria-hidden /> : <Video className="h-5 w-5" aria-hidden />}
            </span>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-ink-1" title={m?.filename}>{m?.filename ?? t.resultsTitle}</p>
              <p className="mt-0.5 text-xs text-ink-3">
                {m?.type ?? "media"}{m?.duration_seconds != null ? ` · ${Number(m.duration_seconds).toFixed(1)}s` : ""}
                {m?.width && m?.height ? ` · ${m.width} × ${m.height}` : ""}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 sm:justify-end">
            <div>
              <p className="text-[11px] uppercase tracking-wide text-ink-3">{t.processingTime}</p>
              <p className="mt-0.5 text-sm font-semibold text-ink-1">{fmtSeconds(analysis.processing?.duration_seconds)}</p>
            </div>
            <div>
              <p className="text-[11px] uppercase tracking-wide text-ink-3">Model version</p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-ink-1">{analysis.model?.version ?? "—"}</p>
            </div>
            <ButtonLink href="/analyze" size="sm" variant="secondary">
              Analyze another <FileText className="h-4 w-4" aria-hidden />
            </ButtonLink>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-5 lg:grid-cols-[1.25fr_0.75fr]">
        <Card className="overflow-hidden">
          <CardHeader className="flex flex-row items-center justify-between gap-3">
            <CardTitle>{isImage ? "Processed face frame" : "Representative face frame"}</CardTitle>
            {faceUrl && <Badge tone="neutral">Backend artifact</Badge>}
          </CardHeader>
          <CardContent>
            {faceUrl ? (
              <div className="overflow-hidden rounded-xl border border-line bg-[#0d1c2f]">
                {renderImage(faceUrl, t.facePreview)}
              </div>
            ) : (
              <EmptyArtifact>{t.noData}</EmptyArtifact>
            )}
          </CardContent>
        </Card>

        <Card className={`overflow-hidden border-t-4 ${fake ? "border-t-verdict-fake" : real ? "border-t-verdict-real" : "border-t-verdict-warning"}`}>
          <CardContent className="p-5 sm:p-6">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-sm font-semibold text-ink-1">Model assessment</p>
                <p className="mt-1 text-xs text-ink-3">Not a determination of authenticity</p>
              </div>
              <span className={`flex h-10 w-10 items-center justify-center rounded-xl ${fake ? "bg-verdict-fake/10 text-verdict-fake" : real ? "bg-verdict-real/10 text-verdict-real" : "bg-verdict-warning/10 text-verdict-warning"}`}>
                {fake ? <CircleX className="h-5 w-5" aria-hidden /> : real ? <CircleCheck className="h-5 w-5" aria-hidden /> : <Info className="h-5 w-5" aria-hidden />}
              </span>
            </div>
            <p className={`mt-5 text-2xl font-bold tracking-tight ${fake ? "text-verdict-fake" : real ? "text-verdict-real" : "text-verdict-warning"}`}>
              {fake ? t.verdictFake : real ? t.verdictReal : "Inconclusive"}
            </p>
            <p className="mt-1 text-xs text-ink-3">
              {fake ? "Model flagged this media as likely manipulated." : real ? "Model classified this media as likely authentic." : "No classification label was returned."}
            </p>

            <div className="mt-6 rounded-xl bg-surface-2 p-4" dir="ltr">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-medium text-ink-2">{t.fakeScore}</p>
                <Badge tone="warning">Uncalibrated</Badge>
              </div>
              <p className="mt-2 font-mono text-3xl font-semibold tracking-tight text-ink-1">
                {score !== null ? score.toFixed(4) : "—"}
              </p>
              <div
                className="relative mt-4 h-2 rounded-full bg-surface-3"
                role="meter"
                aria-label={t.fakeScore}
                aria-valuemin={0}
                aria-valuemax={1}
                aria-valuenow={score ?? undefined}
              >
                <div
                  className={`absolute inset-y-0 left-0 rounded-full ${fake ? "bg-verdict-fake" : real ? "bg-verdict-real" : "bg-verdict-warning"}`}
                  style={{ width: `${scorePosition}%` }}
                />
                <div
                  className="absolute -top-1 h-4 w-0.5 bg-ink-1"
                  style={{ left: `${thresholdPosition}%` }}
                  title={`${t.threshold}: ${threshold ?? "—"}`}
                />
              </div>
              <div className="mt-2 flex justify-between text-[11px] text-ink-3">
                <span>0</span>
                <span>{t.threshold}: {threshold ?? "—"}</span>
                <span>1</span>
              </div>
            </div>

            <Alert tone="info" className="mt-4">
              <span className="flex items-start gap-2">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden />
                {t.uncalibrated}
              </span>
            </Alert>
            <ButtonLink
              href={`/analysis/${analysis.analysis_id}/report`}
              className="mt-4 w-full"
              variant="secondary"
            >
              <FileText className="h-4 w-4" aria-hidden />
              {t.openReport}
            </ButtonLink>
          </CardContent>
        </Card>
      </div>

      {isImage && (
        <Alert tone="warning">
          <span className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
            {t.imageCompatWarning}
          </span>
        </Alert>
      )}
      {(analysis.processing?.warnings?.length ?? 0) > 0 && (
        <Alert tone="warning" title={t.warnings}>
          <ul className="list-inside list-disc space-y-1">
            {analysis.processing.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}
          </ul>
        </Alert>
      )}

      <div className="overflow-x-auto border-b border-line">
        <div className="flex min-w-max gap-1" role="tablist" aria-label="Analysis details">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              id={`tab-${id}`}
              type="button"
              role="tab"
              aria-selected={activeTab === id}
              aria-controls={`panel-${id}`}
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-2 border-b-2 px-4 py-3 text-sm font-medium transition-colors ${
                activeTab === id
                  ? "border-accent text-accent"
                  : "border-transparent text-ink-2 hover:text-ink-1"
              }`}
            >
              <Icon className="h-4 w-4" aria-hidden />
              {label}
            </button>
          ))}
        </div>
      </div>

      <section
        id={`panel-${activeTab}`}
        role="tabpanel"
        aria-labelledby={`tab-${activeTab}`}
        tabIndex={0}
        className="animate-fade-up"
      >
        {activeTab === "overview" && (
          <div className="grid gap-5 lg:grid-cols-[1.2fr_0.8fr]">
            <Card>
              <CardHeader><CardTitle>{t.timelineTitle}</CardTitle></CardHeader>
              {m?.type === "video" && analysis.windows?.length > 0 ? (
                <WindowsChart windows={analysis.windows} threshold={p.threshold} />
              ) : (
                <CardContent>
                  <EmptyArtifact>{t.timelineEmpty}</EmptyArtifact>
                </CardContent>
              )}
            </Card>
            <Card>
              <CardHeader><CardTitle>Analysis summary</CardTitle></CardHeader>
              <CardContent>
                <dl>
                  <MetaRow label={t.modelVersion}>{analysis.model?.version ?? "—"}</MetaRow>
                  <MetaRow label={t.method}>{method}</MetaRow>
                  <MetaRow label={t.thresholdVersion}>{p.threshold_version ?? "—"}</MetaRow>
                  <MetaRow label="Frames analyzed">{m?.frames_analyzed ?? "—"}</MetaRow>
                  <MetaRow label="Face detections">{m?.valid_face_detections ?? "—"}</MetaRow>
                </dl>
              </CardContent>
            </Card>
          </div>
        )}

        {activeTab === "evidence" && (
          <div className="space-y-5">
            <div className="grid gap-5 md:grid-cols-2">
              <Card>
                <CardHeader><CardTitle>Representative frame</CardTitle></CardHeader>
                <CardContent>
                  {faceUrl ? (
                    <div className="overflow-hidden rounded-xl border border-line bg-[#0d1c2f]">
                      {renderImage(faceUrl, t.facePreview)}
                    </div>
                  ) : <EmptyArtifact>{t.noData}</EmptyArtifact>}
                </CardContent>
              </Card>
              <Card>
                <CardHeader className="flex flex-row items-center justify-between gap-3">
                  <CardTitle>{t.limeTitle}</CardTitle>
                  {limeUrl && <Badge tone="accent">{analysis.explainability?.method ?? "LIME"}</Badge>}
                </CardHeader>
                <CardContent>
                  {limeUrl ? (
                    <div className="overflow-hidden rounded-xl border border-line bg-[#0d1c2f]">
                      {renderImage(limeUrl, t.limeTitle)}
                    </div>
                  ) : (
                    <EmptyArtifact>
                      {analysis.explainability?.limitation ?? "No LIME artifact was returned for this analysis."}
                    </EmptyArtifact>
                  )}
                  <p className="mt-4 text-xs leading-5 text-ink-3">{t.limeLimitation}</p>
                </CardContent>
              </Card>
            </div>
            <Alert tone="info">
              LIME describes regions in a representative frame that influenced the prediction. It does not explain the temporal pathway or prove which pixels were manipulated.
            </Alert>
          </div>
        )}

        {activeTab === "frames" && (
          <div className="space-y-5">
            <Card>
              <CardHeader><CardTitle>{t.timelineTitle}</CardTitle></CardHeader>
              {analysis.windows?.length > 0 ? (
                <WindowsChart windows={analysis.windows} threshold={p.threshold} />
              ) : (
                <CardContent><EmptyArtifact>{t.timelineEmpty}</EmptyArtifact></CardContent>
              )}
            </Card>
            {analysis.windows?.length > 0 && (
              <Card>
                <CardHeader><CardTitle>Analyzed windows</CardTitle></CardHeader>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[520px] text-left text-sm">
                    <thead className="bg-surface-2 text-xs text-ink-3">
                      <tr>
                        <th className="px-5 py-3 font-medium">Window</th>
                        <th className="px-5 py-3 font-medium">Video time</th>
                        <th className="px-5 py-3 text-right font-medium">{t.fakeScore}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {analysis.windows.map((window, index) => (
                        <tr key={`${window.label}-${window.frame_start}-${index}`}>
                          <td className="px-5 py-3 font-medium text-ink-1">{window.label}</td>
                          <td className="px-5 py-3 font-mono text-xs text-ink-2" dir="ltr">
                            {fmtTimestamp(window.start_seconds)} – {fmtTimestamp(window.end_seconds)}
                          </td>
                          <td className="px-5 py-3 text-right font-mono text-xs text-ink-1" dir="ltr">
                            {window.score.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            )}
          </div>
        )}

        {activeTab === "technical" && (
          <div className="grid gap-5 lg:grid-cols-2">
            <Card>
              <CardHeader><CardTitle>{t.reportSectionTechnical}</CardTitle></CardHeader>
              <CardContent>
                <dl>
                  <MetaRow label="Architecture">{analysis.model?.name ?? "Xception–LSTM"}</MetaRow>
                  <MetaRow label={t.modelVersion}>{analysis.model?.version ?? "—"}</MetaRow>
                  <MetaRow label={t.method}>{method}</MetaRow>
                  <MetaRow label={t.threshold}>{threshold ?? "—"}</MetaRow>
                  <MetaRow label={t.thresholdVersion}>{p.threshold_version ?? "—"}</MetaRow>
                  <MetaRow label="Checkpoint SHA-256">{analysis.model?.checkpoint_sha256 ?? "—"}</MetaRow>
                  <MetaRow label="Model input">
                    {analysis.model?.input_frames ?? "—"} frames × {analysis.model?.input_size ?? "—"} px
                  </MetaRow>
                  <MetaRow label={t.processingTime}>{fmtSeconds(analysis.processing?.duration_seconds)}</MetaRow>
                </dl>
              </CardContent>
            </Card>
            <Card>
              <CardHeader><CardTitle>{t.reportSectionMedia}</CardTitle></CardHeader>
              <CardContent>
                <dl>
                  <MetaRow label="File">{m?.filename ?? "—"}</MetaRow>
                  <MetaRow label="SHA-256">{m?.sha256 ?? "—"}</MetaRow>
                  <MetaRow label="Resolution">{m?.width && m?.height ? `${m.width} × ${m.height}` : "—"}</MetaRow>
                  <MetaRow label="Duration">{m?.duration_seconds != null ? `${Number(m.duration_seconds).toFixed(2)}s` : "—"}</MetaRow>
                  <MetaRow label="Frame rate">{m?.fps ?? "—"}</MetaRow>
                  <MetaRow label="Frames analyzed">{m?.frames_analyzed ?? "—"} / {m?.frames_extracted ?? "—"}</MetaRow>
                </dl>
              </CardContent>
            </Card>
          </div>
        )}
      </section>
    </div>
  );
}
