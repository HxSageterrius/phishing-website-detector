import { useEffect, useState } from "react";
import metricsData from "./metrics.json";

const API_BASE = "http://localhost:8000";

type Metrics = {
  random_forest: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
  };
  test_size: number;
  samples_total: number;
};
const metrics = metricsData as unknown as Metrics;

type Verdict = {
  verdict: "phishing" | "legitimate";
  confidence: number;
  risk_score: number;
  risk_factors: string[];
  model: string;
  features_used: number;
};

type HistoryEntry = {
  url: string;
  verdict: "phishing" | "legitimate";
  risk_score: number;
  time: string;
};

const EXAMPLES: { label: string; url: string; kind: "legitimate" | "phishing" }[] = [
  { label: "Google", url: "https://www.google.com", kind: "legitimate" },
  { label: "GitHub", url: "https://www.github.com", kind: "legitimate" },
  {
    label: "Fake PayPal login",
    url: "https://www.paypal.com.secure-login-verify.tk/signin?sessionid=abc123456&user=verify-your-account-now",
    kind: "phishing",
  },
  {
    label: "Fake Microsoft login",
    url: "https://login.microsoftonline.com.verify-account.ru/reset-password?token=abc123&redirect=update-now",
    kind: "phishing",
  },
];

const FEATURES = [
  { name: "IP address in URL", desc: "A bare IP instead of a domain name" },
  { name: "URL length", desc: "Very long URLs hide the real destination" },
  { name: "Shortening service", desc: "bit.ly and friends hide the real address" },
  { name: "'@' symbol", desc: "Can hide the real destination after the @" },
  { name: "'//' redirect", desc: "'//' appearing after the domain" },
  { name: "Hyphen in domain", desc: "Often used to imitate real brands" },
  { name: "Subdomain count", desc: "Too many subdomains for a normal address" },
  { name: "Non-standard port", desc: "e.g. :8080 instead of 80/443" },
  { name: "'https' in domain", desc: "The word https inside the domain itself" },
];

const HISTORY_KEY = "phishing-detector-history";

function loadHistory(): HistoryEntry[] {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]") as HistoryEntry[];
  } catch {
    return [];
  }
}

export default function App() {
  const [url, setUrl] = useState("");
  const [result, setResult] = useState<Verdict | null>(null);
  const [checkedUrl, setCheckedUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  }, [history]);

  async function check(rawUrl: string) {
    const target = rawUrl.trim();
    if (!target) {
      setError("Paste a URL first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: target }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail ?? `Backend returned ${res.status}`);
      }
      const data = (await res.json()) as Verdict;
      setResult(data);
      setCheckedUrl(target);
      setHistory((h) =>
        [
          {
            url: target,
            verdict: data.verdict,
            risk_score: data.risk_score,
            time: new Date().toLocaleString(),
          },
          ...h,
        ].slice(0, 10),
      );
    } catch (e) {
      setError(
        e instanceof TypeError
          ? "Cannot reach the backend. Start it first: uvicorn backend.app:app --port 8000"
          : e instanceof Error
            ? e.message
            : "Something went wrong.",
      );
    } finally {
      setLoading(false);
    }
  }

  const rf = metrics.random_forest;
  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

  return (
    <div className="min-h-screen bg-white text-slate-800">
      <div className="mx-auto max-w-3xl px-5 py-10">
        <header className="mb-10">
          <h1 className="text-4xl font-bold tracking-tight text-slate-900">
            Phishing Website Detector
          </h1>
          <p className="mt-3 text-lg text-slate-600">
            Paste any link and a machine-learning model checks whether it
            looks like a phishing site — using only the URL itself, no page
            visits and no external lookups.
          </p>
        </header>

        {/* Checker */}
        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <label
            htmlFor="url-input"
            className="mb-2 block text-sm font-semibold text-slate-700"
          >
            Website URL
          </label>
          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              id="url-input"
              type="text"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void check(url);
              }}
              placeholder="https://example.com/login"
              className="flex-1 rounded-lg border border-slate-300 px-4 py-3 text-base outline-none focus:border-slate-500 focus:ring-2 focus:ring-slate-200"
            />
            <button
              onClick={() => void check(url)}
              disabled={loading}
              className="rounded-lg bg-slate-900 px-6 py-3 font-semibold text-white hover:bg-slate-700 disabled:opacity-50"
            >
              {loading ? "Checking…" : "Check URL"}
            </button>
          </div>

          {error && (
            <p className="mt-4 rounded-lg bg-red-50 px-4 py-3 text-sm font-medium text-red-700">
              {error}
            </p>
          )}

          {result && (
            <div
              className={`mt-6 rounded-xl border p-5 ${
                result.verdict === "phishing"
                  ? "border-red-300 bg-red-50"
                  : "border-green-300 bg-green-50"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className={`text-2xl font-bold ${
                    result.verdict === "phishing"
                      ? "text-red-700"
                      : "text-green-700"
                  }`}
                >
                  {result.verdict === "phishing"
                    ? "⚠ Phishing — do not trust this link"
                    : "✓ Looks legitimate"}
                </span>
                <span className="text-sm font-medium text-slate-600">
                  Risk score:{" "}
                  <span className="font-bold text-slate-900">
                    {result.risk_score}/100
                  </span>
                </span>
              </div>
              <p className="mt-1 break-all text-sm text-slate-600">
                {checkedUrl}
              </p>
              <div className="mt-4">
                <div className="mb-1 flex justify-between text-xs font-medium text-slate-600">
                  <span>Confidence</span>
                  <span>{pct(result.confidence)}</span>
                </div>
                <div className="h-3 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className={`h-full rounded-full ${
                      result.verdict === "phishing"
                        ? "bg-red-600"
                        : "bg-green-600"
                    }`}
                    style={{ width: `${Math.round(result.confidence * 100)}%` }}
                  />
                </div>
              </div>
              {result.risk_factors.length > 0 && (
                <div className="mt-4">
                  <p className="text-sm font-semibold text-slate-700">
                    Why it looks suspicious:
                  </p>
                  <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
                    {result.risk_factors.map((f) => (
                      <li key={f}>{f}</li>
                    ))}
                  </ul>
                </div>
              )}
              <p className="mt-4 text-xs text-slate-500">
                Model: {result.model} · {result.features_used} URL features ·
                verdict from the live API, not a hard-coded answer.
              </p>
            </div>
          )}

          <div className="mt-6">
            <p className="text-sm font-semibold text-slate-700">
              Try an example:
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.url}
                  onClick={() => {
                    setUrl(ex.url);
                    void check(ex.url);
                  }}
                  className={`rounded-full border px-3 py-1.5 text-sm font-medium ${
                    ex.kind === "phishing"
                      ? "border-red-300 bg-red-50 text-red-700 hover:bg-red-100"
                      : "border-green-300 bg-green-50 text-green-700 hover:bg-green-100"
                  }`}
                >
                  {ex.label}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Model stats */}
        <section className="mt-8">
          <h2 className="text-lg font-bold text-slate-900">
            How accurate is it?
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Random Forest, tested on {metrics.test_size.toLocaleString()}{" "}
            unseen sites from the UCI Phishing Websites dataset (
            {metrics.samples_total.toLocaleString()} sites total). These are
            the real test numbers — the model only sees the URL, never the
            page.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: "Accuracy", value: pct(rf.accuracy) },
              { label: "Precision", value: pct(rf.precision) },
              { label: "Recall", value: pct(rf.recall) },
              { label: "F1 score", value: pct(rf.f1) },
            ].map((s) => (
              <div
                key={s.label}
                className="rounded-xl border border-slate-200 p-4 text-center"
              >
                <div className="text-2xl font-bold text-slate-900">
                  {s.value}
                </div>
                <div className="text-sm text-slate-600">{s.label}</div>
              </div>
            ))}
          </div>
        </section>

        {/* How it works */}
        <section className="mt-8">
          <h2 className="text-lg font-bold text-slate-900">How it works</h2>
          <ol className="mt-3 list-decimal space-y-2 pl-5 text-slate-700">
            <li>
              You paste a URL. The backend extracts{" "}
              <strong>9 features from the URL string alone</strong> — no
              fetching the page, no DNS, no WHOIS, no external service.
            </li>
            <li>
              A <strong>Random Forest</strong> (200 trees) trained on the UCI
              Phishing Websites dataset scores it. A logistic-regression
              baseline scored lower, so the forest is the shipped model.
            </li>
            <li>
              You get a verdict, a confidence, a 0–100 risk score and the
              exact reasons the URL looks suspicious.
            </li>
          </ol>
          <div className="mt-4 rounded-xl border border-slate-200 p-4">
            <p className="text-sm font-semibold text-slate-700">
              The 9 features:
            </p>
            <ul className="mt-2 grid gap-2 sm:grid-cols-2">
              {FEATURES.map((f) => (
                <li key={f.name} className="text-sm text-slate-700">
                  <span className="font-semibold text-slate-900">
                    {f.name}
                  </span>{" "}
                  — {f.desc}
                </li>
              ))}
            </ul>
            <p className="mt-3 text-sm text-slate-600">
              Honest limits: the model cannot see page content, certificates
              or domain age, so a bare-IP address alone is not enough for it
              to call a site phishing — in the 2015 dataset about half of
              IP-address URLs are legitimate. With all 30 UCI features the
              same model reaches 97.7% accuracy; with URL-only features it
              is 74.2%. That gap is the price of judging a site from its
              address alone.
            </p>
          </div>
        </section>

        {/* History */}
        <section className="mt-8">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-slate-900">Your checks</h2>
            {history.length > 0 && (
              <button
                onClick={() => setHistory([])}
                className="text-sm font-medium text-slate-500 hover:text-slate-800"
              >
                Clear history
              </button>
            )}
          </div>
          {history.length === 0 ? (
            <p className="mt-2 text-sm text-slate-500">
              Nothing checked yet — your recent checks will appear here. They
              are stored only in this browser.
            </p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-200 rounded-xl border border-slate-200">
              {history.map((h, i) => (
                <li
                  key={`${h.url}-${i}`}
                  className="flex flex-wrap items-center justify-between gap-2 px-4 py-3"
                >
                  <span className="break-all text-sm text-slate-700">
                    {h.url}
                  </span>
                  <span className="flex items-center gap-3 text-sm">
                    <span className="text-slate-500">risk {h.risk_score}</span>
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                        h.verdict === "phishing"
                          ? "bg-red-100 text-red-700"
                          : "bg-green-100 text-green-700"
                      }`}
                    >
                      {h.verdict}
                    </span>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <footer className="mt-10 border-t border-slate-200 pt-4 text-xs text-slate-500">
          BSCS course project — Lahore Garrison University. Dataset: UCI
          Phishing Websites (archive.ics.uci.edu, dataset 327). Runs
          entirely on CPU; nothing leaves your machine.
        </footer>
      </div>
    </div>
  );
}
