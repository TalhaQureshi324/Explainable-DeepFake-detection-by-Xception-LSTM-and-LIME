"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { AtSign, LockKeyhole, UserPlus } from "lucide-react";
import { useI18n } from "@/lib/i18n/context";
import { useAuth } from "@/lib/auth/context";
import { ApiError } from "@/lib/api/client";
import { Alert, Button, ButtonLink } from "@/components/ui/primitives";
import { AuthLayout } from "@/components/auth/auth-layout";

export default function RegisterPage() {
  const { t } = useI18n();
  const { signUp } = useAuth();
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    if (password.length < 8) {
      setError(t.passwordHint);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await signUp(email, password);
      router.replace("/login?registered=1");
    } catch (err) {
      const apiErr = err as ApiError;
      // plain Error (local demo accounts) shows its own message
      setError(apiErr.detail || (err instanceof Error ? err.message : '') || t.emailTaken);
      setBusy(false);
    }
  };

  return (
    <AuthLayout
      title={t.registerTitle}
      subtitle={t.registerPrompt}
      alternateAction={
        <p className="mt-6 text-center text-sm text-ink-2">
          {t.haveAccount}{" "}
          <ButtonLink href="/login" variant="ghost" size="sm" className="font-semibold text-accent">
            {t.signIn}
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
              id="password" type="password" required autoComplete="new-password" minLength={8}
              value={password} onChange={(e) => setPassword(e.target.value)}
              aria-describedby="password-hint"
              placeholder={t.passwordPlaceholder}
              dir="ltr"
              className="h-12 w-full rounded-xl border border-line bg-surface-2 ps-10 pe-3 text-sm transition-colors placeholder:text-ink-3 focus-visible:border-accent focus-visible:bg-surface-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/20"
            />
          </div>
          <p id="password-hint" className="mt-2 text-xs text-ink-3">{t.passwordHint}</p>
        </div>
        {error && <Alert tone="danger">{error}</Alert>}
        <Button type="submit" size="lg" disabled={busy} className="mt-1 w-full rounded-xl shadow-lg shadow-accent/15">
          <UserPlus className="h-4 w-4 rtl:rotate-180" aria-hidden />
          {busy ? t.creatingAccount : t.signUp}
        </Button>
      </form>
    </AuthLayout>
  );
}
