"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { AtSign, CheckCircle2, LockKeyhole, LogIn } from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { useAuth } from "@/lib/auth/context";
import { ApiError } from "@/lib/api/client";
import { Alert, Button, ButtonLink } from "@/components/ui/primitives";
import { AuthLayout } from "@/components/auth/auth-layout";

export default function LoginPage() {
  const { t } = useI18n();
  const { signIn } = useAuth();
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [registrationToast, setRegistrationToast] = useState(false);

  useEffect(() => {
    const url = new URL(window.location.href);
    if (url.searchParams.get("registered") !== "1") return;

    setRegistrationToast(true);
    url.searchParams.delete("registered");
    window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
    const timeout = window.setTimeout(() => setRegistrationToast(false), 6000);
    return () => window.clearTimeout(timeout);
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await signIn(email, password);
      const next = new URLSearchParams(window.location.search).get("next");
      router.push(next || "/dashboard");
    } catch (err) {
      const apiErr = err as ApiError;
      // plain Error (local demo accounts) shows its own message
      setError(apiErr.detail || (err instanceof Error ? err.message : '') || t.invalidCredentials);
      setBusy(false);
    }
  };

  return (
    <>
      {registrationToast && (
        <div
          role="status"
          aria-live="polite"
          className="animate-fade-up fixed inset-x-4 top-4 z-[60] mx-auto flex max-w-md items-start gap-3 rounded-xl border border-verdict-real/30 bg-surface-1 px-4 py-3 text-sm text-ink-1 shadow-xl"
        >
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-verdict-real" aria-hidden="true" />
          <div>
            <p className="font-semibold">{t.accountCreatedTitle}</p>
            <p className="mt-0.5 text-ink-2">{t.accountCreatedMessage}</p>
          </div>
        </div>
      )}
      <AuthLayout
        title={t.loginTitle}
        subtitle={t.signInPrompt}
        alternateAction={
          <p className="mt-6 text-center text-sm text-ink-2">
            {t.needAccount}{" "}
            <ButtonLink href="/register" variant="ghost" size="sm" className="font-semibold text-accent">
              {t.signUp}
            </ButtonLink>
          </p>
        }
      >
        <form onSubmit={submit} className="mt-6 grid gap-5">
          <div>
            <label htmlFor="email" className="mb-2 block text-sm font-semibold leading-5 text-ink-1">
              {t.emailLabel}
            </label>
            <div className="relative">
              <AtSign className="pointer-events-none absolute start-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-3" aria-hidden />
              <input
                id="email" type="email" required autoComplete="email"
                value={email} onChange={(e) => setEmail(e.target.value)}
                placeholder={t.emailPlaceholder}
                dir="ltr"
                className="h-12 w-full rounded-xl border border-line bg-surface-2 ps-10 pe-3 text-sm transition-colors placeholder:text-ink-3 focus-visible:border-accent focus-visible:bg-surface-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/20"
              />
            </div>
          </div>
          <div>
            <label htmlFor="password" className="mb-2 block text-sm font-semibold leading-5 text-ink-1">
              {t.passwordLabel}
            </label>
            <div className="relative">
              <LockKeyhole className="pointer-events-none absolute start-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-3" aria-hidden />
              <input
                id="password" type="password" required autoComplete="current-password"
                value={password} onChange={(e) => setPassword(e.target.value)}
                placeholder={t.passwordPlaceholder}
                dir="ltr"
                className="h-12 w-full rounded-xl border border-line bg-surface-2 ps-10 pe-3 text-sm transition-colors placeholder:text-ink-3 focus-visible:border-accent focus-visible:bg-surface-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/20"
              />
            </div>
          </div>
          {error && <Alert tone="danger">{error}</Alert>}
          <Button type="submit" size="lg" disabled={busy} className="mt-1 w-full rounded-xl shadow-lg shadow-accent/15">
            <LogIn className="h-4 w-4 rtl:rotate-180" aria-hidden />
            {busy ? t.signingIn : t.signIn}
          </Button>
        </form>
      </AuthLayout>
    </>
  );
}
