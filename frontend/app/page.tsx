"use client";

import Image from "next/image";
import {
  ArrowRight,
  BadgeCheck,
  CircleHelp,
  Eye,
  FileSearch,
  Fingerprint,
  ScanFace,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Waves,
} from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { Alert, Badge, ButtonLink, Card, CardContent } from "@/components/ui/primitives";

export default function Home() {
  const { t } = useI18n();

  return (
    <div>
      <section className="relative overflow-hidden border-b border-line bg-surface-1">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_75%_35%,rgba(49,93,232,0.09),transparent_38%)]" />
        <div className="relative mx-auto grid max-w-7xl items-center gap-12 px-4 py-14 sm:px-6 sm:py-20 lg:grid-cols-2 lg:gap-16 lg:px-8 lg:py-24">
          <div className="animate-fade-up">
            <Badge tone="accent">
              <Sparkles className="h-3.5 w-3.5" aria-hidden />
              {t.homeBadge}
            </Badge>
            <h1 className="mt-6 max-w-xl text-balance text-5xl font-bold leading-[1.05] tracking-[-0.045em] text-ink-1 sm:text-6xl lg:text-7xl">
              {t.homeTitle}
            </h1>
            <p className="mt-6 max-w-lg text-lg leading-8 text-ink-2">
              {t.homeSubtitle}
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <ButtonLink href="/analyze" size="lg">
                {t.homeCta}
                <ArrowRight className="h-4 w-4 rtl:rotate-180" aria-hidden />
              </ButtonLink>
              <ButtonLink href="#how-it-works" variant="secondary" size="lg">
                {t.homeSecondaryCta}
              </ButtonLink>
            </div>
            <p className="mt-4 flex items-center gap-2 text-xs text-ink-3">
              <ShieldCheck className="h-4 w-4 text-accent" aria-hidden />
              Video and image analysis · Explanations when requested
            </p>
          </div>

          <div className="relative mx-auto w-full max-w-[560px] animate-fade-up" style={{ animationDelay: "140ms" }}>
            <div className="absolute -inset-4 rounded-[32px] bg-accent/5 blur-2xl" />
            <div className="relative overflow-hidden rounded-[24px] border border-line bg-[#edf4fc] p-3 shadow-[0_24px_70px_-35px_rgba(19,38,61,0.35)] sm:p-5">
              <div className="flex items-center justify-between gap-3 rounded-xl border border-white/80 bg-white/80 px-4 py-3">
                <div className="flex items-center gap-2">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/10 text-accent">
                    <ScanFace className="h-4 w-4" aria-hidden />
                  </span>
                  <div>
                    <p className="text-xs font-semibold text-ink-1">VerifAI analysis</p>
                    <p className="text-[11px] text-ink-3">A closer look at digital media</p>
                  </div>
                </div>
                <Badge tone="neutral" className="animate-float border-white bg-white text-ink-2">Illustrative</Badge>
              </div>

              <div className="relative mt-3 aspect-[4/3] overflow-hidden rounded-[18px] border border-white/70 bg-[#dce9f7]">
                <Image
                  src="/illustrations/detection-scan.svg"
                  alt="Illustrative robotic face-scan interface with detection framing; no analysis result is shown"
                  fill
                  priority
                  unoptimized
                  sizes="(min-width: 1024px) 42vw, 100vw"
                  className="animate-image-settle object-cover transition-transform duration-700 hover:scale-[1.03]"
                />
                <div className="pointer-events-none absolute inset-0 bg-gradient-to-br from-accent/10 via-transparent to-[#13263d]/20" />
                <div className="pointer-events-none absolute inset-0 opacity-35 [background-image:linear-gradient(rgba(255,255,255,0.5)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.5)_1px,transparent_1px)] [background-size:32px_32px]" />
                <div className="animate-scan-sweep pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-transparent via-cyan-100/20 to-cyan-100/70 shadow-[0_3px_20px_rgba(49,93,232,0.3)]" />
                <div className="pointer-events-none absolute inset-[20%_18%] rounded-[36%] border border-white/65 shadow-[0_0_0_1px_rgba(49,93,232,0.18)]" />
                <span className="pointer-events-none absolute right-[18%] top-[35%] h-24 w-24 rounded-full bg-accent/25 blur-2xl" />
                <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-xl border border-white/70 bg-white/85 px-3 py-2.5 backdrop-blur">
                  <span className="flex items-center gap-2 text-xs font-medium text-ink-1">
                    <span className="h-2 w-2 rounded-full bg-accent" />
                    Illustrative scan — not a model result
                  </span>
                  <span className="font-mono text-[10px] text-ink-3">VERIFAI / MEDIA REVIEW</span>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-white/80 bg-white/75 p-3">
                  <div className="flex items-center gap-2 text-accent">
                    <Eye className="h-4 w-4" aria-hidden />
                    <span className="text-xs font-semibold text-ink-1">Understand the result</span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-ink-3">Review model output with its limitations.</p>
                </div>
                <div className="rounded-xl border border-white/80 bg-white/75 p-3">
                  <div className="flex items-center gap-2 text-accent">
                    <FileSearch className="h-4 w-4" aria-hidden />
                    <span className="text-xs font-semibold text-ink-1">Inspect the evidence</span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-ink-3">See available frame and LIME artifacts.</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
        <div id="responsible-use" className="scroll-mt-24">
          <Alert tone="warning" className="mx-auto max-w-5xl border-verdict-warning/30 bg-verdict-warning/5">
            <p className="flex items-start gap-3">
              <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-verdict-warning" aria-hidden />
              <span>
                <strong>{t.disclaimerTitle}: </strong>
                {t.disclaimerLong}
              </span>
            </p>
          </Alert>
        </div>

        <section id="how-it-works" className="scroll-mt-24 py-16 sm:py-20">
          <div className="mx-auto max-w-2xl text-center">
            <Badge tone="neutral" className="border-accent/15 bg-accent/5 text-accent">A transparent pipeline</Badge>
            <h2 className="mt-4 text-3xl font-bold tracking-tight sm:text-4xl">{t.archTitle}</h2>
            <p className="mt-3 text-base leading-7 text-ink-2">
              From sampled frames to a model assessment, each step is grounded in the existing analysis pipeline.
            </p>
          </div>
          <div className="mt-9 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {t.archSteps.map((step, index) => {
              const icons = [ScanFace, Waves, BadgeCheck, Fingerprint];
              const Icon = icons[index % icons.length];
              return (
                <Card key={step.title} className="group transition-all duration-200 hover:-translate-y-1 hover:shadow-md">
                  <CardContent className="h-full p-5 sm:p-6">
                    <div className="flex items-center justify-between">
                      <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent/10 text-accent transition-colors group-hover:bg-accent group-hover:text-white">
                        <Icon className="h-5 w-5" aria-hidden />
                      </span>
                      <span className="font-mono text-xs text-ink-3">0{index + 1}</span>
                    </div>
                    <h3 className="mt-5 text-base font-semibold">{step.title}</h3>
                    <p className="mt-2 text-sm leading-6 text-ink-2">{step.body}</p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        </section>

        <section id="research" className="scroll-mt-24 border-y border-line py-14 sm:py-16">
          <div className="grid gap-8 lg:grid-cols-[1fr_1.2fr] lg:items-center">
            <div>
              <Badge tone="warning">Research prototype</Badge>
              <h2 className="mt-4 text-3xl font-bold tracking-tight">Useful insight starts with honest limits.</h2>
              <p className="mt-4 max-w-xl leading-7 text-ink-2">
                VerifAI runs the project&apos;s real Xception–LSTM inference. Its current checkpoints have weak held-out evaluation results, and output scores are uncalibrated. Treat every assessment as a signal for human review, never as proof.
              </p>
              <ButtonLink href="/analyze" variant="secondary" className="mt-6">
                Try an analysis <ArrowRight className="h-4 w-4 rtl:rotate-180" aria-hidden />
              </ButtonLink>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              {[
                { title: "Model output", body: "Raw scores are not calibrated probabilities or confidence percentages.", icon: BadgeCheck },
                { title: "Visual explanation", body: "LIME describes a representative frame; it does not explain the temporal pathway.", icon: Eye },
                { title: "Image mode", body: "Images use the video model's replicated-frame compatibility mode.", icon: ScanFace },
                { title: "Human review", body: "False positives and false negatives are possible. Context still matters.", icon: ShieldAlert },
              ].map(({ title, body, icon: Icon }) => (
                <div key={title} className="rounded-2xl border border-line bg-surface-1 p-5">
                  <Icon className="h-5 w-5 text-accent" aria-hidden />
                  <h3 className="mt-3 text-sm font-semibold">{title}</h3>
                  <p className="mt-1.5 text-sm leading-6 text-ink-2">{body}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="py-16 sm:py-20" aria-labelledby="detection-visuals-title">
          <div className="mx-auto max-w-2xl text-center">
            <Badge tone="neutral" className="border-accent/15 bg-accent/5 text-accent">Illustrative interface concepts</Badge>
            <h2 id="detection-visuals-title" className="mt-4 text-3xl font-bold tracking-tight sm:text-4xl">
              Detection, explained visually.
            </h2>
            <p className="mt-3 text-base leading-7 text-ink-2">
              Original AI-style visuals show how face regions, video frames, and explanations can be explored in the product.
            </p>
          </div>
          <div className="mt-8 grid gap-4 md:grid-cols-3">
            {[
              {
                src: "/illustrations/face-region.svg",
                alt: "Illustrative face-region detection diagram on a stylized robot face",
                title: "Face-region scan",
                body: "The backend samples video frames and detects available face regions.",
              },
              {
                src: "/illustrations/frame-sampling.svg",
                alt: "Illustrative timeline showing sampled video frames",
                title: "Temporal review",
                body: "Xception features are passed through the LSTM sequence analysis.",
              },
              {
                src: "/illustrations/lime-visual.svg",
                alt: "Illustrative LIME-style visualization with highlighted face regions",
                title: "Visual explanation",
                body: "Actual LIME artifacts appear only when requested and returned by the backend.",
              },
            ].map((item, index) => (
              <article
                key={item.title}
                className="motion-card group overflow-hidden rounded-2xl border border-line bg-surface-1 shadow-sm animate-fade-up"
                style={{ animationDelay: `${index * 100}ms` }}
              >
                <div className="relative aspect-[16/10] overflow-hidden bg-surface-3">
                  <Image
                    src={item.src}
                    alt={item.alt}
                    fill
                    unoptimized
                    sizes="(min-width: 768px) 33vw, 100vw"
                    className="object-cover transition-transform duration-700 group-hover:scale-[1.03]"
                  />
                  <span className="absolute left-3 top-3 rounded-full border border-white/70 bg-white/90 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wide text-ink-2 backdrop-blur">
                    Illustrative
                  </span>
                </div>
                <div className="p-5">
                  <h3 className="text-base font-semibold">{item.title}</h3>
                  <p className="mt-2 text-sm leading-6 text-ink-2">{item.body}</p>
                </div>
              </article>
            ))}
          </div>
          <p className="mt-4 text-center text-xs text-ink-3">
            All scan maps and detection overlays are original illustrations, not real predictions or LIME outputs.
          </p>
        </section>

        <section id="about-us" className="scroll-mt-24 py-16 sm:py-20">
          <div className="grid gap-8 md:grid-cols-[0.8fr_1.2fr] md:items-start">
            <div>
              <Badge tone="accent">About VerifAI</Badge>
              <h2 className="mt-4 text-3xl font-bold tracking-tight">Clarity for a more complicated media landscape.</h2>
            </div>
            <div className="space-y-4 text-base leading-7 text-ink-2">
              <p>
                VerifAI is an explainable deepfake detection research project. It brings spatial and temporal video analysis together with visual explanations to make model output easier to inspect.
              </p>
              <p>
                The goal is not to replace careful judgment. It is to make an AI assessment more transparent, communicate uncertainty, and help people ask better questions about the media in front of them.
              </p>
            </div>
          </div>
        </section>

        <section id="faq" className="scroll-mt-24 border-t border-line py-14 sm:py-16">
          <div className="mx-auto max-w-3xl">
            <div className="text-center">
              <CircleHelp className="mx-auto h-6 w-6 text-accent" aria-hidden />
              <h2 className="mt-3 text-3xl font-bold tracking-tight">Frequently asked questions</h2>
            </div>
            <div className="mt-8 divide-y divide-line rounded-2xl border border-line bg-surface-1 px-5 sm:px-7">
              <details className="group py-5">
                <summary className="cursor-pointer list-none pr-6 text-sm font-semibold marker:hidden">
                  Does a result prove that a video is fake or authentic?
                </summary>
                <p className="mt-3 text-sm leading-6 text-ink-2">
                  No. The current model is a research prototype with weak held-out evaluation. Its output can be wrong and must not be used as forensic proof.
                </p>
              </details>
              <details className="group border-t border-line py-5">
                <summary className="cursor-pointer list-none pr-6 text-sm font-semibold marker:hidden">
                  What does the LIME explanation show?
                </summary>
                <p className="mt-3 text-sm leading-6 text-ink-2">
                  When requested and available, LIME highlights regions of a representative frame that influenced the prediction. It does not explain temporal model behavior or prove manipulation.
                </p>
              </details>
              <details className="group border-t border-line py-5">
                <summary className="cursor-pointer list-none pr-6 text-sm font-semibold marker:hidden">
                  Which media can I analyze?
                </summary>
                <p className="mt-3 text-sm leading-6 text-ink-2">
                  The analyzer accepts supported video and image formats. Images use a replicated-frame compatibility path through the video model and are not a validated image classifier.
                </p>
              </details>
            </div>
          </div>
        </section>

        <section className="overflow-hidden rounded-[24px] bg-[#13263d] px-6 py-10 text-white sm:px-10 sm:py-12">
          <div className="flex flex-col items-start justify-between gap-6 sm:flex-row sm:items-center">
            <div className="max-w-xl">
              <p className="text-sm font-semibold text-blue-200">Explore the evidence, not just the label.</p>
              <h2 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">Bring a video. Get a clearer view.</h2>
              <p className="mt-2 text-sm leading-6 text-slate-300">Review real model output alongside its limitations and any available explanation artifacts.</p>
            </div>
            <ButtonLink href="/analyze" size="lg" className="shrink-0">
              {t.homeCta} <ArrowRight className="h-4 w-4 rtl:rotate-180" aria-hidden />
            </ButtonLink>
          </div>
        </section>
      </div>
    </div>
  );
}
