"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Fingerprint,
  Languages,
  LogIn,
  LogOut,
  Menu,
  Moon,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { useTheme } from "@/lib/theme/provider";
import { useAuth } from "@/lib/auth/context";
import { inferenceMode } from "@/lib/inference/provider";

export function SiteChrome({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const isAuthPage = pathname === "/login" || pathname === "/register";

  if (isAuthPage) {
    return <main className="min-h-screen">{children}</main>;
  }

  return (
    <div className="flex min-h-screen flex-col">
      <SiteHeader />
      <main className="flex-1">{children}</main>
      <SiteFooter />
    </div>
  );
}

export function SiteHeader() {
  const { t, locale, setLocale } = useI18n();
  const { theme, setTheme } = useTheme();
  const { user, signOut } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const [menuOpen, setMenuOpen] = useState(false);
  const hfMode = inferenceMode() !== "fastapi";
  const navigation = [
    { label: t.navDashboard, href: "/dashboard" },
    { label: t.navWorkspace, href: "/" },
    { label: t.navAnalyze, href: "/analyze" },
    { label: "About us", href: "/#about-us" },
  ];

  useEffect(() => setMenuOpen(false), [pathname]);

  const onSignOut = async () => {
    try {
      await signOut();
    } finally {
      router.replace("/login");
    }
  };

  const linkClass = (href: string) => {
    const active = href === "/"
      ? pathname === "/"
      : href === "/analyze"
        ? pathname.startsWith("/analyze")
        : href === "/dashboard" && pathname.startsWith("/dashboard");
    return `rounded-md px-2 py-2 text-sm font-medium transition-colors hover:text-ink-1 ${
      active ? "text-ink-1" : "text-ink-2"
    }`;
  };

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-surface-1/95 backdrop-blur">
      <div className="mx-auto flex h-[68px] max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <Link href="/" className="flex shrink-0 items-center gap-2.5" aria-label="VerifAI home">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent/10 text-accent">
            <ShieldCheck className="h-5 w-5" aria-hidden />
          </span>
          <span className="text-lg font-bold tracking-tight text-ink-1">{t.siteName}</span>
        </Link>

        <nav className="hidden items-center gap-1 lg:flex" aria-label="Main navigation">
          {navigation.map((item) => (
            <Link key={item.label} href={item.href} className={linkClass(item.href)}>
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="flex items-center gap-2">
          {!user && !hfMode ? (
            <Link
              href="/login"
              className="hidden h-9 items-center gap-1.5 rounded-lg border border-line px-2.5 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink-1 sm:inline-flex"
            >
              <LogIn className="h-4 w-4 rtl:rotate-180" aria-hidden />
              <span>{t.signIn}</span>
            </Link>
          ) : null}
          <button
            type="button"
            onClick={() => setLocale(locale === "en" ? "ur" : "en")}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line px-2.5 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink-1"
            aria-label={t.languageLabel}
          >
            <Languages className="h-4 w-4" aria-hidden />
            <span>{locale === "en" ? "اردو" : "EN"}</span>
          </button>
          <button
            type="button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            className="hidden h-9 w-9 items-center justify-center rounded-lg border border-line text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink-1 sm:inline-flex"
            aria-label={t.themeLabel}
          >
            {theme === "dark" ? <Sun className="h-4 w-4" aria-hidden /> : <Moon className="h-4 w-4" aria-hidden />}
          </button>
          {user && (
            <button
              type="button"
              onClick={onSignOut}
              className="hidden h-9 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-line px-2.5 text-sm text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink-1 lg:inline-flex"
              aria-label={t.signOut}
              title={t.signOut}
            >
              <LogOut className="h-4 w-4 rtl:rotate-180" aria-hidden />
              <span className="hidden xl:inline">{t.signOut}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setMenuOpen((open) => !open)}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line text-ink-2 hover:bg-surface-2 lg:hidden"
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            aria-controls="mobile-navigation"
          >
            {menuOpen ? <X className="h-5 w-5" aria-hidden /> : <Menu className="h-5 w-5" aria-hidden />}
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav
          id="mobile-navigation"
          className="border-t border-line bg-surface-1 px-4 py-3 lg:hidden"
          aria-label="Mobile navigation"
        >
          <div className="mx-auto flex max-w-7xl flex-col gap-1">
            {navigation.map((item) => (
              <Link
                key={item.label}
                href={item.href}
                onClick={() => setMenuOpen(false)}
                className={linkClass(item.href)}
              >
                {item.label}
              </Link>
            ))}
            {user ? (
              <>
                <Link href="/history" onClick={() => setMenuOpen(false)} className={linkClass("/history")}>{t.navHistory}</Link>
                <button type="button" onClick={onSignOut} className="flex items-center gap-2 px-2 py-2 text-left text-sm text-ink-2">
                  <LogOut className="h-4 w-4" aria-hidden />{t.signOut}
                </button>
              </>
            ) : !hfMode ? (
              <Link href="/login" className={linkClass("/login")}>{t.signIn}</Link>
            ) : null}
          </div>
        </nav>
      )}
    </header>
  );
}

export function SiteFooter() {
  const { t } = useI18n();
  const columns = [
    {
      title: "Product",
      links: [
        { label: "Home", href: "/" },
        { label: "Video analysis", href: "/analyze" },
        { label: t.homeSecondaryCta, href: "/#how-it-works" },
      ],
    },
    {
      title: "Workspace",
      links: [
        { label: t.navDashboard, href: "/dashboard" },
        { label: t.navHistory, href: "/history" },
        { label: "Research", href: "/#research" },
      ],
    },
    {
      title: "About",
      links: [
        { label: "About VerifAI", href: "/#about-us" },
        { label: "Frequently asked questions", href: "/#faq" },
        { label: "Responsible use", href: "/#responsible-use" },
      ],
    },
  ];

  return (
    <footer className="border-t border-line bg-surface-1">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="grid gap-10 sm:grid-cols-2 lg:grid-cols-[1.4fr_repeat(3,1fr)]">
          <div className="max-w-xs">
            <Link href="/" className="inline-flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent/10 text-accent">
                <Fingerprint className="h-5 w-5" aria-hidden />
              </span>
              <span className="text-lg font-bold tracking-tight">{t.siteName}</span>
            </Link>
            <p className="mt-3 text-sm text-ink-2">{t.tagline}</p>
            <p className="mt-5 text-xs leading-relaxed text-ink-3">
              AI assessments are indicative only, can be wrong, and should not be treated as proof.
            </p>
          </div>
          {columns.map((column) => (
            <div key={column.title}>
              <h2 className="text-sm font-semibold text-ink-1">{column.title}</h2>
              <ul className="mt-4 space-y-3">
                {column.links.map((item) => (
                  <li key={item.label}>
                    <Link href={item.href} className="text-sm text-ink-2 transition-colors hover:text-accent">
                      {item.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="mt-10 flex flex-col gap-2 border-t border-line pt-5 text-xs text-ink-3 sm:flex-row sm:items-center sm:justify-between">
          <span>© {new Date().getFullYear()} VerifAI</span>
          <span>{t.footerNote}</span>
        </div>
      </div>
    </footer>
  );
}
