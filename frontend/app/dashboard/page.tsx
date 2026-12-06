"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Activity,
  ArrowUpRight,
  CheckCircle2,
  Image as ImageIcon,
  ScanFace,
  ShieldCheck,
  Video,
} from "lucide-react";
import {
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Alert, Badge, ButtonLink, Card, CardContent, Skeleton } from "@/components/ui/primitives";
import { useAuth } from "@/lib/auth/context";
import { getHistory, getHistoryStats } from "@/lib/api/client";
import type { HistoryItem, HistoryStats } from "@/lib/api/types";
import { useI18n } from "@/lib/i18n/context";
import {
  modelEvaluation,
  validationClassDistribution,
} from "@/lib/dashboard/model-evaluation";

type ActivityPoint = { day: string; analyses: number };

function dayKey(date: Date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
}

function activityWindowStart(now = new Date()) {
  const start = new Date(now);
  start.setHours(0, 0, 0, 0);
  start.setDate(start.getDate() - 13);
  return start;
}

function buildActivitySeries(
  items: HistoryItem[],
  start: Date,
  locale: string,
): ActivityPoint[] {
  const counts = new Map<string, number>();
  for (const item of items) {
    const created = new Date(item.created_at);
    if (Number.isNaN(created.getTime())) continue;
    const key = dayKey(created);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }

  return Array.from({ length: 14 }, (_, index) => {
    const day = new Date(start);
    day.setDate(start.getDate() + index);
    return {
      day: day.toLocaleDateString(locale, { month: "short", day: "numeric" }),
      analyses: counts.get(dayKey(day)) ?? 0,
    };
  });
}

const chartTooltipStyle = {
  background: "rgb(var(--surface-1))",
  border: "1px solid rgb(var(--line))",
  borderRadius: 10,
  color: "rgb(var(--ink-1))",
  fontSize: 12,
};

export default function DashboardPage() {
  const { t, locale } = useI18n();
  const { user, loading: authLoading } = useAuth();
  const router = useRouter();
  const [stats, setStats] = useState<HistoryStats | null>(null);
  const [history, setHistory] = useState<HistoryItem[] | null>(null);
  const [windowStart, setWindowStart] = useState<Date | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!authLoading && !user) {
      router.replace(`/login?next=${encodeURIComponent("/dashboard")}`);
    }
  }, [authLoading, user, router]);

  useEffect(() => {
    if (!user) return;

    let active = true;
    const start = activityWindowStart();
    setLoading(true);
    setError(null);

    Promise.all([
      getHistoryStats(),
      getHistory({ date_from: start.toISOString(), limit: 50 }),
    ])
      .then(([nextStats, recentHistory]) => {
        if (!active) return;
        setStats(nextStats);
        setHistory(recentHistory.items);
        setWindowStart(start);
      })
      .catch((cause: unknown) => {
        if (!active) return;
        setError(cause instanceof Error ? cause.message : t.dashboardLoadError);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [user, t.dashboardLoadError]);

  const activity = useMemo(
    () => history && windowStart
      ? buildActivitySeries(history, windowStart, locale === "ur" ? "ur-PK" : "en-US")
      : [],
    [history, windowStart, locale],
  );

  if (authLoading) {
    return (
      <div className="mx-auto max-w-6xl px-4 py-10">
        <Skeleton className="h-52 rounded-3xl" />
        <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, index) => (
            <Skeleton key={index} className="h-28" />
          ))}
        </div>
      </div>
    );
  }

  if (!user) return null;

  if (loading && !stats) {
    return (
      <div className="mx-auto max-w-6xl px-4 py-10">
        <Skeleton className="h-52 rounded-3xl" />
        <div className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, index) => (
            <Skeleton key={index} className="h-28" />
          ))}
        </div>
        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <Skeleton className="h-80" />
          <Skeleton className="h-80" />
        </div>
      </div>
    );
  }

  const number = (value: number) => new Intl.NumberFormat(locale === "ur" ? "ur-PK" : "en-US").format(value);
  const statCards = stats ? [
    { label: t.statTotal, value: stats.total, icon: Activity, color: "text-accent bg-accent/10" },
    { label: t.statCompleted, value: stats.completed, icon: CheckCircle2, color: "text-verdict-real bg-verdict-real/10" },
    { label: t.statImages, value: stats.images, icon: ImageIcon, color: "text-indigo-600 bg-indigo-500/10 dark:text-indigo-300" },
    { label: t.statVideos, value: stats.videos, icon: Video, color: "text-sky-600 bg-sky-500/10 dark:text-sky-300" },
  ] : [];
  const verdictData = stats ? [
    { name: t.statReals, value: stats.reals, fill: "rgb(var(--verdict-real))" },
    { name: t.statFakes, value: stats.fakes, fill: "rgb(var(--verdict-fake))" },
  ] : [];
  const verdictTotal = stats ? stats.reals + stats.fakes : 0;
  const validationData = validationClassDistribution.map((item) => ({
    name: item.label === "REAL" ? t.dashboardValidationReal : t.dashboardValidationFake,
    value: item.samples,
    fill: item.label === "REAL" ? "rgb(var(--verdict-real))" : "rgb(var(--verdict-fake))",
  }));
  const validationTotal = validationData.reduce((sum, item) => sum + item.value, 0);

  return (
    <main className="mx-auto max-w-6xl px-4 py-7 sm:py-10">
      <section className="animate-fade-up relative overflow-hidden rounded-3xl bg-gradient-to-br from-[#102b4c] via-[#183b66] to-[#315de8] p-6 text-white shadow-xl shadow-blue-950/10 sm:p-8">
        <div aria-hidden="true" className="pointer-events-none absolute -right-10 -top-14 h-56 w-56 rounded-full border border-white/10" />
        <div aria-hidden="true" className="pointer-events-none absolute -right-2 -top-6 h-40 w-40 rounded-full border border-white/10" />
        <div className="relative flex flex-col gap-6 sm:flex-row sm:items-center sm:justify-between">
          <div className="max-w-2xl">
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/10 px-3 py-1 text-xs font-medium text-blue-50">
              <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              {t.dashboardEyebrow}
            </div>
            <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">{t.dashboardWelcome}</h1>
            <p className="mt-2 break-all text-sm text-blue-100 sm:text-base">{user.email}</p>
            <p className="mt-3 max-w-xl text-sm leading-6 text-blue-100/90">{t.dashboardSubtitle}</p>
          </div>
          <div className="flex shrink-0 flex-wrap gap-3">
            <Link
              href="/analyze"
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-white px-4 text-sm font-semibold text-slate-950 transition-colors hover:bg-blue-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
            >
              <ScanFace className="h-4 w-4" aria-hidden="true" />
              {t.navAnalyze}
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            <Link
              href="/history"
              className="inline-flex h-11 items-center rounded-xl border border-white/25 bg-white/10 px-4 text-sm font-semibold text-white transition-colors hover:bg-white/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
            >
              {t.navHistory}
            </Link>
          </div>
        </div>
      </section>

      {error && <Alert tone="danger" className="mt-5">{error}</Alert>}

      {stats && (
        <>
          <section aria-label={t.dashboardAccountMetrics} className="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
            {statCards.map(({ label, value, icon: Icon, color }, index) => (
              <Card
                key={label}
                className="motion-card animate-fade-up overflow-hidden rounded-2xl"
                style={{ animationDelay: `${index * 70}ms` }}
              >
                <CardContent className="flex items-center gap-3 p-4 sm:gap-4 sm:p-5">
                  <span className={`grid h-11 w-11 shrink-0 place-items-center rounded-xl ${color}`}>
                    <Icon className="h-5 w-5" aria-hidden="true" />
                  </span>
                  <div className="min-w-0">
                    <p className="truncate text-xs font-medium text-ink-3 sm:text-sm">{label}</p>
                    <p className="mt-1 text-2xl font-bold tracking-tight text-ink-1">{number(value ?? 0)}</p>
                  </div>
                </CardContent>
              </Card>
            ))}
          </section>

          <section className="mt-5 grid gap-4 lg:grid-cols-2">
            <Card className="motion-card animate-fade-up rounded-2xl" aria-label={t.dashboardActivityTitle}>
              <CardContent className="p-4 sm:p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-ink-1">{t.dashboardActivityTitle}</h2>
                    <p className="mt-1 text-xs text-ink-3">{t.dashboardActivitySubtitle}</p>
                  </div>
                  <Badge tone="accent">{t.dashboardPersonalData}</Badge>
                </div>
                {history && history.length > 0 ? (
                  <div className="mt-4 h-64 min-w-0" dir="ltr" role="img" aria-label={t.dashboardActivityTitle}>
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={activity} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
                        <CartesianGrid vertical={false} stroke="rgb(var(--line))" strokeDasharray="3 5" />
                        <XAxis
                          dataKey="day"
                          tick={{ fill: "rgb(var(--ink-3))", fontSize: 10 }}
                          tickLine={false}
                          axisLine={false}
                          interval={2}
                        />
                        <YAxis
                          allowDecimals={false}
                          width={34}
                          tick={{ fill: "rgb(var(--ink-3))", fontSize: 10 }}
                          tickLine={false}
                          axisLine={false}
                        />
                        <Tooltip contentStyle={chartTooltipStyle} />
                        <Line
                          type="monotone"
                          dataKey="analyses"
                          name={t.dashboardAnalysisCount}
                          stroke="rgb(var(--accent))"
                          strokeWidth={2.5}
                          dot={false}
                          activeDot={{ r: 5 }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="mt-4 flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-line bg-surface-2/70 px-6 text-center">
                    <Activity className="h-8 w-8 text-ink-3" aria-hidden="true" />
                    <p className="mt-3 text-sm font-medium text-ink-2">{t.dashboardNoActivity}</p>
                    <Link href="/analyze" className="mt-2 text-sm font-semibold text-accent hover:underline">
                      {t.dashboardStartAnalysis}
                    </Link>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="motion-card animate-fade-up rounded-2xl">
              <CardContent className="p-4 sm:p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-ink-1">{t.dashboardVerdictTitle}</h2>
                    <p className="mt-1 text-xs text-ink-3">{t.dashboardVerdictSubtitle}</p>
                  </div>
                  <Badge tone="accent">{t.dashboardPersonalData}</Badge>
                </div>
                {verdictTotal > 0 ? (
                  <div className="relative mt-3 h-64 min-w-0" dir="ltr" role="img" aria-label={t.dashboardVerdictTitle}>
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={verdictData}
                          dataKey="value"
                          nameKey="name"
                          innerRadius={66}
                          outerRadius={92}
                          paddingAngle={4}
                          stroke="none"
                          isAnimationActive={false}
                        >
                          {verdictData.map((item) => <Cell key={item.name} fill={item.fill} />)}
                        </Pie>
                        <Tooltip contentStyle={chartTooltipStyle} />
                      </PieChart>
                    </ResponsiveContainer>
                    <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                      <span className="text-2xl font-bold text-ink-1">{number(verdictTotal)}</span>
                      <span className="text-xs text-ink-3">{t.dashboardLabeledResults}</span>
                    </div>
                    <div className="absolute inset-x-0 bottom-1 flex justify-center gap-6 text-xs">
                      {verdictData.map((item) => (
                        <span key={item.name} className="inline-flex items-center gap-2 text-ink-2">
                          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.fill }} />
                          {item.name}: <strong className="text-ink-1">{number(item.value)}</strong>
                        </span>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="mt-4 flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-line bg-surface-2/70 px-6 text-center">
                    <ShieldCheck className="h-8 w-8 text-ink-3" aria-hidden="true" />
                    <p className="mt-3 text-sm font-medium text-ink-2">{t.dashboardNoVerdicts}</p>
                  </div>
                )}
              </CardContent>
            </Card>
          </section>

          <Card className="motion-card animate-fade-up mt-5 rounded-2xl">
            <CardContent className="p-4 sm:p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-ink-1">{t.dashboardModelTitle}</h2>
                  <p className="mt-1 text-xs text-ink-3">{t.dashboardModelSubtitle}</p>
                </div>
                <Badge tone="warning">{t.dashboardEvaluationBadge}</Badge>
              </div>
              <div className="mt-4 grid items-center gap-5 lg:grid-cols-[minmax(250px,0.85fr)_minmax(0,1.15fr)]">
                <section className="rounded-2xl bg-surface-2/70 p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-semibold text-ink-1">{t.dashboardValidationMix}</h3>
                      <p className="mt-1 text-xs text-ink-3">
                        {number(validationTotal)} {t.dashboardValidationClips}
                      </p>
                    </div>
                    <span className="rounded-lg bg-surface-1 px-2.5 py-1 text-xs font-medium text-ink-2">
                      {t.dashboardValidationSet}
                    </span>
                  </div>
                  <div className="mt-2 h-52 min-w-0" dir="ltr" role="img" aria-label={t.dashboardValidationMix}>
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={validationData}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          outerRadius={88}
                          paddingAngle={3}
                          stroke="rgb(var(--surface-1))"
                          strokeWidth={3}
                          isAnimationActive={false}
                        >
                          {validationData.map((item) => <Cell key={item.name} fill={item.fill} />)}
                        </Pie>
                        <Tooltip contentStyle={chartTooltipStyle} />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {validationData.map((item) => (
                      <div key={item.name} className="rounded-xl bg-surface-1 px-3 py-2.5">
                        <p className="flex items-center gap-2 text-xs text-ink-2">
                          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.fill }} />
                          {item.name}
                        </p>
                        <p className="mt-1 text-lg font-bold text-ink-1">
                          {number(item.value)}
                          <span className="ms-1 text-xs font-medium text-ink-3">
                            ({Math.round((item.value / validationTotal) * 100)}%)
                          </span>
                        </p>
                      </div>
                    ))}
                  </div>
                </section>

                <div className="grid gap-3 sm:grid-cols-2">
                  {modelEvaluation.map((model) => (
                    <article key={model.version} className="motion-card h-full rounded-2xl border border-line bg-surface-1 p-4 shadow-sm">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <h3 className="text-lg font-bold text-ink-1">{t.dashboardModelVersion} {model.version}</h3>
                          <p className="mt-0.5 text-xs text-ink-3">
                            {t.dashboardEvaluationSamples(model.samples)}
                            {model.skipped > 0 && ` · ${t.dashboardSkippedSamples(model.skipped)}`}
                          </p>
                        </div>
                        <span className="grid h-10 w-10 place-items-center rounded-xl bg-accent/10 text-sm font-bold text-accent">
                          {model.version}
                        </span>
                      </div>
                      <div className="mt-4 grid gap-2">
                        <div className="rounded-xl bg-surface-2 p-3">
                          <p className="text-xs leading-4 text-ink-3">{t.dashboardRocAuc}</p>
                          <p className="mt-1 text-2xl font-bold tracking-tight text-ink-1">
                            {(model.rocAuc * 100).toFixed(1)}%
                          </p>
                        </div>
                        <div className="rounded-xl bg-surface-2 p-3">
                          <p className="text-xs leading-4 text-ink-3">{t.dashboardBalancedAccuracy}</p>
                          <p className="mt-1 text-2xl font-bold tracking-tight text-ink-1">
                            {(model.balancedAccuracyAt075 * 100).toFixed(1)}%
                          </p>
                        </div>
                      </div>
                    </article>
                  ))}
                </div>
              </div>
              <p className="mt-3 rounded-xl bg-verdict-warning/5 px-3 py-2 text-xs leading-5 text-ink-2">
                {t.dashboardModelCaveat}
              </p>
            </CardContent>
          </Card>

          <section className="mt-7">
            <div className="mb-3 flex items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-ink-1">{t.recentAnalyses}</h2>
                <p className="mt-1 text-xs text-ink-3">{t.dashboardRecentSubtitle}</p>
              </div>
              <ButtonLink href="/history" variant="ghost" size="sm">{t.navHistory}</ButtonLink>
            </div>
            <div className="grid gap-3">
              {stats.recent.length === 0 ? (
                <Card className="rounded-2xl">
                  <CardContent className="p-8 text-center text-sm text-ink-2">
                    {t.dashboardNoSavedAnalyses}
                    <div className="mt-4">
                      <ButtonLink href="/analyze" size="sm">{t.navAnalyze}</ButtonLink>
                    </div>
                  </CardContent>
                </Card>
              ) : (
                stats.recent.map((item) => (
                  <Card key={item.id} className="motion-card rounded-2xl">
                    <CardContent className="flex flex-wrap items-center gap-3 p-4">
                      <Badge tone={item.label === "FAKE" ? "fake" : item.label === "REAL" ? "real" : "neutral"}>
                        {item.label ?? item.status}
                      </Badge>
                      <Badge tone="neutral">{item.media_type}</Badge>
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-ink-1">{item.filename}</p>
                        <p className="text-xs text-ink-3" dir="ltr">
                          {new Date(item.created_at).toLocaleString(locale === "ur" ? "ur-PK" : "en-US")}
                        </p>
                      </div>
                      <Link
                        href={`/analysis/${item.id}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-line px-3 py-2 text-xs font-medium text-ink-2 transition-colors hover:bg-surface-3 hover:text-ink-1"
                      >
                        {item.status === "COMPLETED" ? t.openReport : t.statusTitle}
                        <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                      </Link>
                    </CardContent>
                  </Card>
                ))
              )}
            </div>
          </section>
        </>
      )}
    </main>
  );
}
