import { useCallback, useEffect, useState } from "react";
import {
  ArrowLeftRight,
  Check,
  Copy,
  Loader2,
  Mic,
  Sparkles,
  Trash2,
  Type,
} from "lucide-react";
import { NumberRoll } from "./components/NumberRoll";
import { VoiceOrbView } from "./components/VoiceOrbView";

type Tab = "voice" | "text";
type Lang = "vi" | "en";

interface BackendInfo {
  id: string;
  label: string;
  available: boolean;
  detail: string;
}

interface SampleItem {
  utt_id: string;
  src_lang: Lang;
  tgt_lang: Lang;
  src_text: string;
  ref_text: string;
}

interface TranslateResult {
  translation: string;
  latency_ms: number;
  backend: string;
  src_lang: Lang;
  tgt_lang: Lang;
  prefix: string;
  word_count: number;
  bleu: number | null;
  chrf: number | null;
}

const LANG_LABEL: Record<Lang, string> = {
  vi: "Vietnamese",
  en: "English",
};

export function App() {
  const [tab, setTab] = useState<Tab>("voice");
  const [srcLang, setSrcLang] = useState<Lang>("vi");
  const [tgtLang, setTgtLang] = useState<Lang>("en");
  const [backends, setBackends] = useState<BackendInfo[]>([]);
  const [backend, setBackend] = useState<string>("ct2_int8");
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [sourceText, setSourceText] = useState<string>("");
  const [referenceText, setReferenceText] = useState<string>("");
  const [showReference, setShowReference] = useState<boolean>(false);
  const [result, setResult] = useState<TranslateResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    fetch("/api/models")
      .then((r) => r.json())
      .then((data) => {
        const list: BackendInfo[] = data.backends ?? [];
        setBackends(list);
        const firstAvailable = list.find((b) => b.available);
        if (firstAvailable) setBackend(firstAvailable.id);
      })
      .catch(() => setError("Cannot reach backend API (/api/models)."));
  }, []);

  useEffect(() => {
    const dir = `${srcLang}-${tgtLang}`;
    fetch(`/api/samples?direction=${dir}&limit=6`)
      .then((r) => r.json())
      .then((data) => setSamples(data.samples ?? []))
      .catch(() => setSamples([]));
  }, [srcLang, tgtLang]);

  const handleTranslate = useCallback(async () => {
    const trimmed = sourceText.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: trimmed,
          src_lang: srcLang,
          tgt_lang: tgtLang,
          backend,
          reference: referenceText.trim() || null,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      setResult(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Translation failed");
    } finally {
      setLoading(false);
    }
  }, [sourceText, srcLang, tgtLang, backend, referenceText]);

  const handleSwap = () => {
    setSrcLang(tgtLang);
    setTgtLang(srcLang);
    if (result?.translation) {
      setSourceText(result.translation);
      setResult(null);
    }
    setReferenceText("");
  };

  const handleCopy = async () => {
    if (!result?.translation) return;
    await navigator.clipboard.writeText(result.translation);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const loadSample = (sample: SampleItem) => {
    setSourceText(sample.src_text);
    setReferenceText(sample.ref_text);
    setShowReference(true);
    setResult(null);
    setError(null);
  };

  const srcWords = sourceText.trim() ? sourceText.trim().split(/\s+/).length : 0;

  return (
    <div className="min-h-screen bg-[#090B0E] text-zinc-100">
      <div className="mx-auto max-w-5xl px-4 py-6 sm:px-6">
        {/* Top Nav */}
        <header className="mb-8 flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
          <div className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-teal-400 shadow-[0_0_12px_rgba(45,212,191,0.8)]" />
            <span className="text-sm font-semibold tracking-tight text-white">
              OneVoice
            </span>
            <span className="text-xs text-zinc-500">Offline S2ST &amp; MT</span>
          </div>

          <div className="inline-flex rounded-xl border border-white/10 bg-white/[0.03] p-1">
            <button
              type="button"
              onClick={() => setTab("voice")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
                tab === "voice"
                  ? "bg-white/15 text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Mic className="h-3.5 w-3.5" />
              Voice Orb
            </button>
            <button
              type="button"
              onClick={() => setTab("text")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
                tab === "text"
                  ? "bg-white/15 text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Type className="h-3.5 w-3.5" />
              Text MT
            </button>
          </div>
        </header>

        {tab === "voice" ? (
          <VoiceOrbView />
        ) : (
          <div>
            {/* Text MT Bar */}
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-1.5 text-sm">
                <span className="w-24 text-center">{LANG_LABEL[srcLang]}</span>
                <button
                  type="button"
                  onClick={handleSwap}
                  className="rounded-md p-1 text-zinc-400 hover:bg-white/10 hover:text-white"
                >
                  <ArrowLeftRight className="h-4 w-4" />
                </button>
                <span className="w-24 text-center">{LANG_LABEL[tgtLang]}</span>
              </div>

              <div className="flex items-center gap-2">
                <select
                  value={backend}
                  onChange={(e) => setBackend(e.target.value)}
                  className="rounded-xl border border-white/10 bg-[#12151B] px-3 py-1.5 text-xs text-zinc-200 focus:border-teal-500 focus:outline-none"
                >
                  {backends.map((b) => (
                    <option key={b.id} value={b.id} disabled={!b.available}>
                      {b.label}
                      {!b.available ? " (missing)" : ""}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => setShowReference((v) => !v)}
                  className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs text-zinc-300 hover:bg-white/10"
                >
                  {showReference ? "Hide Ref" : "+ Reference"}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <section className="flex flex-col rounded-2xl border border-white/10 bg-white/[0.03]">
                <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
                  <span className="text-xs font-medium text-zinc-400 uppercase">
                    Source ({srcLang})
                  </span>
                  {sourceText && (
                    <button
                      type="button"
                      onClick={() => {
                        setSourceText("");
                        setResult(null);
                      }}
                      className="inline-flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-200"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Clear
                    </button>
                  )}
                </div>
                <textarea
                  value={sourceText}
                  onChange={(e) => setSourceText(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                      e.preventDefault();
                      void handleTranslate();
                    }
                  }}
                  placeholder={
                    srcLang === "vi"
                      ? "Nhập câu tiếng Việt cần dịch..."
                      : "Enter English text to translate..."
                  }
                  rows={6}
                  className="w-full resize-none bg-transparent p-4 text-[15px] leading-relaxed text-zinc-100 placeholder:text-zinc-600 focus:outline-none"
                />
                <div className="flex items-center justify-between border-t border-white/10 px-4 py-2.5">
                  <span className="text-xs text-zinc-500 tabular-nums">
                    {srcWords} words
                  </span>
                  <button
                    type="button"
                    disabled={loading || !sourceText.trim()}
                    onClick={() => void handleTranslate()}
                    className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-teal-500 disabled:opacity-40"
                  >
                    {loading ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        Translating…
                      </>
                    ) : (
                      <>Translate · ⌘↵</>
                    )}
                  </button>
                </div>
              </section>

              <section className="flex flex-col rounded-2xl border border-white/10 bg-white/[0.03]">
                <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
                  <span className="text-xs font-medium text-zinc-400 uppercase">
                    Translation ({tgtLang})
                  </span>
                  {result?.translation && (
                    <button
                      type="button"
                      onClick={() => void handleCopy()}
                      className="inline-flex items-center gap-1 text-xs text-zinc-400 hover:text-white"
                    >
                      {copied ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-teal-400" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          Copy
                        </>
                      )}
                    </button>
                  )}
                </div>
                <div className="min-h-[164px] flex-1 p-4 text-[15px] leading-relaxed">
                  {error ? (
                    <p className="text-sm text-red-400">{error}</p>
                  ) : result ? (
                    <p className="whitespace-pre-wrap text-white">
                      {result.translation}
                    </p>
                  ) : (
                    <p className="text-zinc-600">
                      Translation output will appear here.
                    </p>
                  )}
                </div>
                <div className="flex items-center justify-between border-t border-white/10 px-4 py-2.5 text-xs text-zinc-500">
                  <span>{result ? `${result.word_count} words` : "Ready"}</span>
                  {result && (
                    <span className="font-mono text-[11px]">
                      {result.latency_ms.toFixed(1)} ms
                    </span>
                  )}
                </div>
              </section>
            </div>

            {showReference && (
              <div className="mt-4 rounded-2xl border border-white/10 bg-white/[0.03] p-4">
                <input
                  type="text"
                  value={referenceText}
                  onChange={(e) => setReferenceText(e.target.value)}
                  placeholder="Reference translation for BLEU / chrF++..."
                  className="w-full rounded-lg border border-white/10 bg-black/40 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-600 focus:border-teal-500 focus:outline-none"
                />
              </div>
            )}

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3">
                <div className="text-xs text-zinc-500">Latency</div>
                <div className="mt-0.5 text-lg font-semibold">
                  <NumberRoll
                    value={result?.latency_ms ?? null}
                    decimals={1}
                    suffix=" ms"
                  />
                </div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3">
                <div className="text-xs text-zinc-500">Backend</div>
                <div className="mt-0.5 truncate text-sm font-medium">
                  {result ? result.backend : backend}
                </div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3">
                <div className="text-xs text-zinc-500">BLEU</div>
                <div className="mt-0.5 text-lg font-semibold">
                  <NumberRoll value={result?.bleu ?? null} decimals={2} />
                </div>
              </div>
              <div className="rounded-xl border border-white/10 bg-white/[0.02] px-4 py-3">
                <div className="text-xs text-zinc-500">chrF++</div>
                <div className="mt-0.5 text-lg font-semibold">
                  <NumberRoll value={result?.chrf ?? null} decimals={2} />
                </div>
              </div>
            </div>

            {samples.length > 0 && (
              <section className="mt-6">
                <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-zinc-500 uppercase">
                  <Sparkles className="h-3.5 w-3.5 text-teal-400" />
                  FLEURS Samples ({srcLang} → {tgtLang})
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {samples.map((s) => (
                    <button
                      key={s.utt_id}
                      type="button"
                      onClick={() => loadSample(s)}
                      className="rounded-xl border border-white/10 bg-white/[0.02] p-3 text-left hover:border-teal-500/40"
                    >
                      <div className="mb-1 text-[11px] text-zinc-500">
                        utt #{s.utt_id}
                      </div>
                      <p className="line-clamp-2 text-sm text-zinc-300">
                        {s.src_text}
                      </p>
                    </button>
                  ))}
                </div>
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
