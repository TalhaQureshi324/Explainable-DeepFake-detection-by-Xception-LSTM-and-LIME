"use client";

/**
 * Media upload + analysis launcher (subphase 2B/2C).
 * Validation mirrors the backend's actual rules (docs/API.md): extension allow
 * list and DEEPFAKE_MAX_UPLOAD_MB (default 200 MB). Backend limits are
 * surfaced as a constant here; the backend remains the enforcement point.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  FileVideo,
  ImageIcon,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import {
  Alert, Badge, Button, Card, CardContent, Select, Switch,
} from "@/components/ui/primitives";
import { ApiError, createAnalysis, getModels } from "@/lib/api/client";
import { inferenceMode, getInferenceProvider } from "@/lib/inference/provider";
import { saveAnalysis } from "@/lib/inference/types";
import type { ModelSummary } from "@/lib/api/types";

const VIDEO_EXT = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
const IMAGE_EXT = [".jpg", ".jpeg", ".png", ".bmp", ".webp"];
const MAX_UPLOAD_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB || 200);

/**
 * Static model registry for Hugging Face mode. The Space ships both
 * checkpoints via LFS and /analyze_structured selects per request, so the
 * dropdown works without a backend. Only used when the FastAPI backend is
 * NOT reachable (deployed mode); in fastapi mode /v1/models answers.
 */
const HF_MODELS: ModelSummary[] = [
  { version: "v2", description: "Deployed on the Space", available: true, file: "deepfake_detector_model_v2.keras", checkpoint_sha256: null, input_frames: 32, input_size: 299, decision_threshold: 0.75, loaded: true },
  { version: "v1", description: "First trained version", available: true, file: "deepfake_detector_model.keras", checkpoint_sha256: null, input_frames: 10, input_size: 299, decision_threshold: 0.75, loaded: true },
];

type Preview = {
  url: string;
  kind: "video" | "image";
  name: string;
  sizeMb: number;
  durationSeconds: number | null;
};

function formatDuration(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds)) return null;
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.floor(seconds % 60);
  return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

export default function AnalyzePage() {
  const { t } = useI18n();
  const router = useRouter();
  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [explain, setExplain] = useState(false);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [modelVersion, setModelVersion] = useState<string>("");
  const [submitting, setSubmitting] = useState(false);
  const [statusLine, setStatusLine] = useState<string>("");
  const previewUrl = preview?.url;

  useEffect(() => {
    if (!previewUrl) return;
    return () => {
      URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (inferenceMode() !== "fastapi") {
      // Deployed mode: the Space serves both checkpoints directly — no
      // backend round-trip, so no "backend unreachable" error is possible.
      setModels(HF_MODELS);
      setModelVersion(HF_MODELS[0]?.version ?? "");
      return;
    }
    let alive = true;
    getModels()
      .then((res) => {
        if (!alive) return;
        setModels(res.models.filter((m) => m.available));
        setModelVersion(res.preferred_version ?? res.models[0]?.version ?? "");
      })
      .catch(() => {
        // Backend not running locally: fall back to the static list instead
        // of showing an error block.
        if (!alive) return;
        setModels(HF_MODELS);
        setModelVersion(HF_MODELS[0]?.version ?? "");
      });
    return () => {
      alive = false;
    };
  }, []);

  const validate = useCallback(
    (f: File): string | null => {
      const ext = `.${f.name.split(".").pop()?.toLowerCase() ?? ""}`;
      const isVideo = VIDEO_EXT.includes(ext);
      const isImage = IMAGE_EXT.includes(ext);
      if (!isVideo && !isImage) return t.badType;
      if (f.size === 0) return t.emptyFile;
      if (f.size > MAX_UPLOAD_MB * 1024 * 1024) return t.tooLarge(MAX_UPLOAD_MB);
      return null;
    },
    [t],
  );

  const acceptFile = useCallback(
    (f: File) => {
      const problem = validate(f);
      setError(problem);
      if (problem) {
        setFile(null);
        setPreview(null);
        return;
      }
      const ext = `.${f.name.split(".").pop()?.toLowerCase() ?? ""}`;
      const kind = VIDEO_EXT.includes(ext) ? "video" : "image";
      setPreview({
        url: URL.createObjectURL(f),
        kind,
        name: f.name,
        sizeMb: f.size / (1024 * 1024),
        durationSeconds: null,
      });
      setFile(f);
    },
    [validate],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const f = e.dataTransfer.files?.[0];
      if (f) acceptFile(f);
    },
    [acceptFile],
  );

  const submit = useCallback(async () => {
    if (!file || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      if (inferenceMode() === "fastapi") {
        const res = await createAnalysis(file, {
          modelVersion: modelVersion || undefined,
          explain,
        });
        router.push(`/analysis/${res.analysis_id}`);
        return;
      }
      // Hugging Face mode: browser -> Space directly (no Vercel proxying).
      const provider = getInferenceProvider();
      setStatusLine(provider.statusLabel?.("connecting") ?? "");
      const record = await provider.predict(file, {
        enableXai: explain,
        filename: file.name,
        mimeType: file.type,
        modelVersion: modelVersion || undefined,
        onStatus: (m) => setStatusLine(provider.statusLabel?.("running") ?? m),
      });
      saveAnalysis(record);
      router.push(`/analysis/${record.analysis_id}`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (inferenceMode() === "fastapi") {
        const apiErr = e as ApiError;
        setError(apiErr.status === 0 ? t.backendDown : `${t.uploadFailed}: ${apiErr.detail}`);
      } else {
        setError(`${t.uploadFailed}: ${msg}`);
      }
      setSubmitting(false);
    }
  }, [file, submitting, modelVersion, explain, router, t]);

  const exts = useMemo(() => [...VIDEO_EXT, ...IMAGE_EXT].join(","), []);

  const clearFile = () => {
    setPreview(null);
    setFile(null);
    setError(null);
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8 lg:py-14">
      <div className="mx-auto max-w-4xl">
        <div className="text-center">
          <Badge tone="accent">Explainable media analysis</Badge>
          <h1 className="mt-4 text-3xl font-bold tracking-tight sm:text-4xl">{t.uploadTitle}</h1>
          <p className="mx-auto mt-3 max-w-2xl text-sm leading-6 text-ink-2 sm:text-base">
            {t.uploadSubtitle}
          </p>
        </div>

        <div className="mt-8 grid gap-5 lg:grid-cols-[1.15fr_0.85fr] lg:items-start">
          <div>
            <div
              role="region"
              aria-label={t.dropHere}
              onDrop={onDrop}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              className={`group rounded-2xl border-2 border-dashed p-7 text-center transition-all sm:p-10 ${
                dragging
                  ? "border-accent bg-accent/5 shadow-[0_0_0_4px_rgb(var(--accent)/0.08)]"
                  : "border-line bg-surface-1 hover:border-accent/50 hover:bg-white"
              }`}
            >
              <input
                ref={inputRef}
                type="file"
                accept={exts}
                className="hidden"
                onChange={(e) => {
                  const selected = e.currentTarget.files?.[0];
                  if (selected) acceptFile(selected);
                  e.currentTarget.value = "";
                }}
              />
              <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-accent/10 text-accent transition-colors group-hover:bg-accent group-hover:text-white">
                <UploadCloud className="h-7 w-7" aria-hidden />
              </span>
              <p className="mt-5 text-base font-semibold text-ink-1">{t.dropHere}</p>
              <p className="mt-1 text-sm text-ink-3">{t.dropOr}</p>
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="mt-3 inline-flex h-10 items-center justify-center rounded-lg border border-line bg-surface-1 px-4 text-sm font-medium text-ink-1 transition-colors hover:border-accent/40 hover:bg-accent/5"
              >
                {t.browseFiles}
              </button>
              <p className="mt-5 text-xs leading-5 text-ink-3">{t.dropFormats}</p>
              <p className="mt-1 text-xs text-ink-3">{t.dropLimits(MAX_UPLOAD_MB)}</p>
            </div>

            {error && (
              <Alert tone="danger" className="mt-4">
                <span className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4" aria-hidden /> {error}
                </span>
              </Alert>
            )}

            {preview && (
              <Card className="mt-5 animate-fade-up overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-5">
                  <div className="flex min-w-0 items-center gap-3">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent">
                      {preview.kind === "video" ? (
                        <FileVideo className="h-4 w-4" aria-hidden />
                      ) : (
                        <ImageIcon className="h-4 w-4" aria-hidden />
                      )}
                    </span>
                    <div className="min-w-0">
                      <p className="text-xs text-ink-3">{t.selectedFile}</p>
                      <p className="max-w-[240px] truncate text-sm font-semibold text-ink-1" title={preview.name}>{preview.name}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => inputRef.current?.click()}
                      className="inline-flex h-9 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium text-ink-2 hover:bg-surface-2 hover:text-ink-1"
                    >
                      <RefreshCw className="h-3.5 w-3.5" aria-hidden /> Replace
                    </button>
                    <button
                      type="button"
                      onClick={clearFile}
                      className="inline-flex h-9 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium text-verdict-fake hover:bg-verdict-fake/5"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden /> Remove
                    </button>
                  </div>
                </div>
                <div className="bg-[#0d1c2f]">
                  {preview.kind === "video" ? (
                    <video
                      src={preview.url}
                      controls
                      playsInline
                      preload="metadata"
                      onLoadedMetadata={(event) => {
                        const durationSeconds = event.currentTarget.duration;
                        if (Number.isFinite(durationSeconds)) {
                          setPreview((current) =>
                            current?.url === preview.url ? { ...current, durationSeconds } : current,
                          );
                        }
                      }}
                      className="mx-auto max-h-[360px] w-full"
                    />
                  ) : (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={preview.url}
                      alt={`Preview of ${preview.name}`}
                      className="mx-auto max-h-[360px] w-auto object-contain"
                    />
                  )}
                </div>
                <div className="flex flex-wrap gap-x-5 gap-y-1 px-4 py-3 text-xs text-ink-3 sm:px-5">
                  <span>{preview.sizeMb.toFixed(1)} MB</span>
                  {formatDuration(preview.durationSeconds) && <span>Duration {formatDuration(preview.durationSeconds)}</span>}
                </div>
              </Card>
            )}
          </div>

          <div className="space-y-4">
            <Card>
              <CardContent className="p-5">
                <h2 className="text-sm font-semibold">Analysis settings</h2>
                <div className="mt-5">
                  <label htmlFor="model" className="mb-1.5 block text-sm font-medium">
                    {t.modelLabel}
                  </label>
                  <Select
                    id="model"
                    value={modelVersion}
                    onChange={(e) => setModelVersion(e.target.value)}
                    disabled={models.length === 0}
                    className="w-full"
                  >
                    {models.map((m) => (
                      <option key={m.version} value={m.version}>
                        {m.version} — {m.input_frames} frames · thr {m.decision_threshold}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="mt-5 border-t border-line pt-4">
                  <Switch
                    id="explain"
                    checked={explain}
                    onChange={setExplain}
                    label={t.explainToggle}
                    hint={t.explainHint}
                  />
                </div>
              </CardContent>
            </Card>

            <div className="rounded-2xl border border-accent/15 bg-accent/5 p-4">
              <div className="flex gap-3">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden />
                <p className="text-xs leading-5 text-ink-2">
                  Your file is sent to the configured analysis provider. Results are indicative and may be incorrect.
                </p>
              </div>
            </div>

            <Button size="lg" onClick={submit} disabled={!file || submitting || !!error} className="w-full">
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden />{" "}
                  {statusLine ? statusLine : t.analyzing}
                </>
              ) : (
                <>
                  {t.analyzeButton}
                  <FileVideo className="h-4 w-4" aria-hidden />
                </>
              )}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
