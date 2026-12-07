"use client";

/**
 * Auth context: local demo accounts.
 *
 * The deployed site has no backend of its own (the FastAPI auth endpoints only
 * exist when uvicorn is running on someone's laptop), so sign-in is validated
 * locally against three hard-coded project accounts and the session is kept in
 * localStorage. Only these accounts can sign in or sign up:
 *
 *   bscs21078@itu.edu.pk / 12345678
 *   bscs21085@itu.edu.pk / 12345678
 *   bscs21100@itu.edu.pk / 12345678
 *
 * When Supabase is connected later, signIn/signUp switch back to the API
 * without touching the pages (they only use this context).
 */

import {
  createContext, useCallback, useContext, useEffect, useMemo, useState,
} from "react";
import type { AuthUser } from "@/lib/api/types";

export interface DemoAccount {
  email: string;
  password: string;
  id: string;
}

export const DEMO_ACCOUNTS: DemoAccount[] = [
  { email: "bscs21078@itu.edu.pk", password: "12345678", id: "bscs21078" },
  { email: "bscs21085@itu.edu.pk", password: "12345678", id: "bscs21085" },
  { email: "bscs21100@itu.edu.pk", password: "12345678", id: "bscs21100" },
];

const STORAGE_KEY = "fyp.local_user";

function readStoredUser(): AuthUser | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as AuthUser;
    return parsed && typeof parsed.id === "string" ? parsed : null;
  } catch {
    return null;
  }
}

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  signIn: (email: string, password: string) => Promise<void>;
  signUp: (email: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
  refresh: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    setUser(readStoredUser());
    setLoading(false);
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const startSession = useCallback((account: DemoAccount) => {
    const session: AuthUser = { id: account.id, email: account.email };
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
    } catch {
      /* private mode: session lives for the tab only */
    }
    setUser(session);
  }, []);

  const signIn = useCallback(
    async (email: string, password: string) => {
      const account = DEMO_ACCOUNTS.find(
        (a) => a.email === email.trim().toLowerCase() && a.password === password,
      );
      if (!account) {
        throw new Error(
          "Invalid email or password. Only the three project accounts can sign in.",
        );
      }
      startSession(account);
    },
    [startSession],
  );

  const signUp = useCallback(
    async (email: string, password: string) => {
      const account = DEMO_ACCOUNTS.find(
        (a) => a.email === email.trim().toLowerCase() && a.password === password,
      );
      if (!account) {
        throw new Error(
          "Registration is limited to the three project accounts (bscs21078 / bscs21085 / bscs21100 @itu.edu.pk, password 12345678).",
        );
      }
      startSession(account);
    },
    [startSession],
  );

  const signOut = useCallback(async () => {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      /* ignore */
    }
    setUser(null);
  }, []);

  const value = useMemo(
    () => ({ user, loading, signIn, signUp, signOut, refresh }),
    [user, loading, signIn, signUp, signOut, refresh],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}
