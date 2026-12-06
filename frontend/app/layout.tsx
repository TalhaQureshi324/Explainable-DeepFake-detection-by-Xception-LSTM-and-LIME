import type { Metadata } from "next";
import localFont from "next/font/local";
import { Inter } from "next/font/google";
import { Noto_Nastaliq_Urdu } from "next/font/google";
import "./globals.css";
import { LocaleProvider } from "@/lib/i18n/context";
import { AuthProvider } from "@/lib/auth/context";
import { ThemeProvider } from "@/lib/theme/provider";
import { SiteChrome } from "@/components/site/chrome";

const geistSans = localFont({
  src: "./fonts/GeistVF.woff",
  variable: "--font-geist-sans",
  weight: "100 900",
});
const geistMono = localFont({
  src: "./fonts/GeistMonoVF.woff",
  variable: "--font-geist-mono",
  weight: "100 900",
});
const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});
const nastaliq = Noto_Nastaliq_Urdu({
  subsets: ["arabic"],
  weight: ["400", "500"],
  variable: "--font-nastaliq",
});

export const metadata: Metadata = {
  title: {
    default: "VerifAI — See Beyond the Surface",
    template: "%s · VerifAI",
  },
  description:
    "Analyze video with explainable AI. VerifAI pairs Xception-LSTM analysis with LIME visual explanations.",
};

// Prevents a flash of the wrong theme before React hydrates.
const themeScript = `(function(){try{var q=new URLSearchParams(location.search);var t=q.get('theme')||localStorage.getItem('df-theme')||'light';if(t==='dark')document.documentElement.classList.add('dark');var l=q.get('lang')||localStorage.getItem('df-locale');if(l==='ur'){document.documentElement.setAttribute('dir','rtl');document.documentElement.setAttribute('lang','ur');}}catch(e){}})();`;

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" dir="ltr" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body
        className={`${geistSans.variable} ${geistMono.variable} ${inter.variable} ${nastaliq.variable} antialiased`}
        style={{ ["--font-sans" as string]: "var(--font-inter)" }}
      >
        <ThemeProvider>
          <AuthProvider>
          <LocaleProvider>
            <SiteChrome>{children}</SiteChrome>
          </LocaleProvider>
          </AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
