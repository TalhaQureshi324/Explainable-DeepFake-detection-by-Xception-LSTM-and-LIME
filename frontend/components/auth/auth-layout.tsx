import Image from "next/image";
import Link from "next/link";
import { ScanFace, ShieldCheck } from "lucide-react";
import { Card, CardContent } from "@/components/ui/primitives";

interface AuthLayoutProps {
  title: string;
  subtitle: string;
  children: React.ReactNode;
  alternateAction: React.ReactNode;
}

export function AuthLayout({ title, subtitle, children, alternateAction }: AuthLayoutProps) {
  return (
    <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col px-4 sm:px-6 lg:px-8">
      <header className="flex h-20 shrink-0 items-center justify-center sm:h-24">
        <Link href="/" className="inline-flex items-center gap-3" aria-label="VerifAI home">
          <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-accent/10 text-accent">
            <ShieldCheck className="h-6 w-6" aria-hidden />
          </span>
          <span className="text-2xl font-bold tracking-tight text-ink-1">VerifAI</span>
        </Link>
      </header>

      <div className="grid flex-1 content-center items-center gap-8 pb-8 sm:gap-10 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] lg:gap-14 lg:pb-12">
        <section className="order-1 mx-auto min-w-0 w-full max-w-md animate-fade-up">
          <Card className="rounded-3xl border-line/80 shadow-[0_24px_70px_-38px_rgba(19,38,61,0.35)]">
            <CardContent className="p-6 sm:p-8">
              <h1 className="text-3xl font-bold tracking-tight text-ink-1">{title}</h1>
              <p className="mt-2 text-sm leading-6 text-ink-2">{subtitle}</p>
              {children}
              {alternateAction}
            </CardContent>
          </Card>
        </section>

        <aside
          className="hidden min-w-0 w-full max-w-2xl animate-fade-up lg:block"
          aria-label="Illustrative VerifAI media analysis"
        >
          <div className="relative overflow-hidden rounded-[2rem] border border-line/80 bg-surface-1 p-3 shadow-[0_30px_90px_-46px_rgba(49,93,232,0.35)] sm:p-4">
            <div className="mb-3 flex items-center justify-between gap-3 rounded-2xl bg-surface-2 px-4 py-3 sm:mb-4 sm:px-5">
              <div className="flex min-w-0 items-center gap-3">
                <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-accent/10 text-accent">
                  <ScanFace className="h-5 w-5" aria-hidden />
                </span>
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-ink-1">VerifAI analysis</p>
                  <p className="truncate text-xs text-ink-2">A closer look at digital media</p>
                </div>
              </div>
              <span className="shrink-0 rounded-full bg-surface-1 px-3 py-1.5 text-xs font-semibold text-ink-2">
                Illustrative
              </span>
            </div>

            <div className="relative overflow-hidden rounded-[1.5rem]">
              <Image
                src="/illustrations/detection-scan.svg"
                alt="Illustrative robotic face scan with video frames and spatial-temporal analysis concepts"
                width={960}
                height={720}
                priority
                className="h-auto w-full animate-image-settle"
              />
              <div className="pointer-events-none absolute right-4 top-4 animate-float rounded-full border border-white/80 bg-white/90 p-2.5 text-accent shadow-lg sm:right-6 sm:top-6">
                <ScanFace className="h-5 w-5" aria-hidden />
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
