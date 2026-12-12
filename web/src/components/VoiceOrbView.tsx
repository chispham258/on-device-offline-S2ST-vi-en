import { useCallback, useEffect, useRef, useState } from "react";
import { Mic, MicOff, RotateCcw, Volume2 } from "lucide-react";
import { NumberRoll } from "./NumberRoll";

type VoiceMode = "offline" | "streaming";
type DirectionMode = "auto" | "vi-en" | "en-vi";
type Lang = "vi" | "en";
type OrbState =
  | "connecting"
  | "loading"
  | "listening"
  | "speaking"
  | "processing"
  | "playing"
  | "muted"
  | "error";

interface Metrics {
  e2s_ms: number;
  rtf: number;
  asr_ms: number;
  mt_ms: number;
  tts_ms: number;
  audio_s: number;
}

const TARGET_SR = 16000;

function downsampleTo16k(input: Float32Array, inputSr: number): Float32Array {
  if (inputSr === TARGET_SR) return input;
  const ratio = inputSr / TARGET_SR;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

function create16kAudioContext(): AudioContext {
  try {
    return new AudioContext({ sampleRate: TARGET_SR });
  } catch {
    return new AudioContext();
  }
}

export function VoiceOrbView() {
  const [mode, setMode] = useState<VoiceMode>("offline");
  const [direction, setDirection] = useState<DirectionMode>("auto");
  const [detectedPair, setDetectedPair] = useState<{
    src: Lang;
    tgt: Lang;
  } | null>(null);
  const [orbState, setOrbState] = useState<OrbState>("connecting");
  const [muted, setMuted] = useState<boolean>(false);
  const [level, setLevel] = useState<number>(0);
  const [asrText, setAsrText] = useState<string>("");
  const [mtText, setMtText] = useState<string>("");
  const [lastWav, setLastWav] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number>(0);
  const mutedRef = useRef<boolean>(false);
  const playingRef = useRef<boolean>(false);
  const currentAudioRef = useRef<HTMLAudioElement | null>(null);

  mutedRef.current = muted;

  const activeSrc: Lang =
    direction === "en-vi"
      ? "en"
      : direction === "vi-en"
        ? "vi"
        : (detectedPair?.src ?? "vi");
  const activeTgt: Lang =
    direction === "en-vi"
      ? "vi"
      : direction === "vi-en"
        ? "en"
        : (detectedPair?.tgt ?? "en");

  const playWavB64 = useCallback((wavB64: string) => {
    if (currentAudioRef.current) {
      currentAudioRef.current.pause();
    }
    const audio = new Audio(`data:audio/wav;base64,${wavB64}`);
    currentAudioRef.current = audio;
    playingRef.current = true;
    setOrbState("playing");

    audio.onended = () => {
      playingRef.current = false;
      setOrbState(mutedRef.current ? "muted" : "listening");
    };
    audio.onerror = () => {
      playingRef.current = false;
      setOrbState(mutedRef.current ? "muted" : "listening");
    };
    audio.play().catch(() => {
      playingRef.current = false;
      setOrbState(mutedRef.current ? "muted" : "listening");
    });
  }, []);

  const stopAudioCapture = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
  }, []);

  const startSession = useCallback(async () => {
    stopAudioCapture();
    setErrorMsg(null);
    setDetectedPair(null);
    setOrbState("connecting");

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/s2st?mode=${mode}&direction=${direction}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "status" && msg.state === "loading") {
        setOrbState("loading");
      } else if (msg.type === "ready") {
        setOrbState(mutedRef.current ? "muted" : "listening");
      } else if (msg.type === "vad") {
        if (msg.state === "speech_start") {
          setOrbState("speaking");
          setAsrText("");
          setMtText("");
          if (direction === "auto") setDetectedPair(null);
        } else if (msg.state === "speech_end") {
          setOrbState("processing");
        }
      } else if (msg.type === "lid") {
        setDetectedPair({ src: msg.src_lang, tgt: msg.tgt_lang });
      } else if (msg.type === "asr_partial") {
        setAsrText(msg.text);
      } else if (msg.type === "asr_final") {
        setAsrText(msg.text || "(no speech detected)");
      } else if (msg.type === "mt_partial") {
        setMtText(msg.text);
      } else if (msg.type === "mt_final") {
        setMtText(msg.text);
      } else if (msg.type === "tts_audio") {
        setLastWav(msg.wav_b64);
        playWavB64(msg.wav_b64);
      } else if (msg.type === "metrics") {
        setMetrics(msg);
        if (!playingRef.current) {
          setOrbState(mutedRef.current ? "muted" : "listening");
        }
      } else if (msg.type === "error") {
        setErrorMsg(msg.detail || "Pipeline error");
        setOrbState("error");
      }
    };

    ws.onerror = () => {
      setErrorMsg("WebSocket connection failed.");
      setOrbState("error");
    };

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      const ctx = create16kAudioContext();
      audioCtxRef.current = ctx;
      if (ctx.state === "suspended") {
        await ctx.resume();
      }

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      const processor = ctx.createScriptProcessor(2048, 1, 1);
      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(ctx.destination);

      const pcmAcc: number[] = [];
      processor.onaudioprocess = (e) => {
        if (
          mutedRef.current ||
          playingRef.current ||
          ws.readyState !== WebSocket.OPEN
        ) {
          return;
        }
        const input = e.inputBuffer.getChannelData(0);
        const down = downsampleTo16k(input, ctx.sampleRate);
        for (let i = 0; i < down.length; i++) {
          pcmAcc.push(down[i]);
        }
        while (pcmAcc.length >= 512) {
          const frame = new Float32Array(pcmAcc.splice(0, 512));
          ws.send(frame.buffer);
        }
      };

      const freqData = new Uint8Array(analyser.frequencyBinCount);
      const animate = () => {
        if (analyserRef.current && !mutedRef.current && !playingRef.current) {
          analyserRef.current.getByteTimeDomainData(freqData);
          let sumSq = 0;
          for (let i = 0; i < freqData.length; i++) {
            const v = (freqData[i] - 128) / 128;
            sumSq += v * v;
          }
          const rms = Math.sqrt(sumSq / freqData.length);
          setLevel((prev) => prev * 0.55 + Math.min(1, rms * 4.5) * 0.45);
        } else if (playingRef.current) {
          setLevel(0.28 + Math.sin(performance.now() * 0.012) * 0.14);
        } else {
          setLevel((prev) => prev * 0.8);
        }
        rafRef.current = requestAnimationFrame(animate);
      };
      rafRef.current = requestAnimationFrame(animate);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Microphone error: ${err.message}`
          : "Microphone access denied."
      );
      setOrbState("error");
    }
  }, [mode, direction, playWavB64, stopAudioCapture]);

  useEffect(() => {
    void startSession();
    return () => stopAudioCapture();
  }, [startSession, stopAudioCapture]);

  const toggleMute = async () => {
    if (audioCtxRef.current && audioCtxRef.current.state === "suspended") {
      await audioCtxRef.current.resume();
    }
    const next = !muted;
    setMuted(next);
    setOrbState(next ? "muted" : "listening");
  };

  const handleManualFlush = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "flush" }));
    }
  };

  const orbScale = 1 + level * 0.34;
  const ringScale = 1.18 + level * 0.65;

  const statusText: Record<OrbState, string> = {
    connecting: "Connecting pipeline…",
    loading: `Loading ${mode === "offline" ? "Gipformer / Whisper + EnViT5" : "Zipformer + LA-2"}…`,
    listening:
      direction === "auto"
        ? "Listening (Auto-LID vi ↔ en) — speak naturally"
        : `Listening (${direction.toUpperCase()}) — speak naturally`,
    speaking: "Hearing speech…",
    processing: "Translating & synthesizing…",
    playing: "Speaking translation…",
    muted: "Mic paused — tap orb to resume",
    error: errorMsg || "Error",
  };

  const accentGradient =
    mode === "streaming"
      ? "from-cyan-400 via-teal-400 to-indigo-500"
      : "from-emerald-400 via-teal-500 to-sky-500";

  return (
    <div className="flex flex-col items-center">
      {/* Top Control Strip */}
      <div className="mb-8 flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/10 bg-white/[0.03] px-4 py-2.5 backdrop-blur-md">
        {/* 2-Mode Switch */}
        <div className="inline-flex rounded-xl bg-black/40 p-1">
          <button
            type="button"
            onClick={() => setMode("offline")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
              mode === "offline"
                ? "bg-white/15 text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Offline · Gipformer
          </button>
          <button
            type="button"
            onClick={() => setMode("streaming")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
              mode === "streaming"
                ? "bg-cyan-500/25 text-cyan-200 shadow-sm"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Streaming · Zipformer
          </button>
        </div>

        {/* Direction + Auto-LID */}
        <div className="inline-flex rounded-xl bg-black/40 p-1">
          {(
            [
              ["auto", "Auto (LID)"],
              ["vi-en", "VI → EN"],
              ["en-vi", "EN → VI"],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              onClick={() => setDirection(val)}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition-all ${
                direction === val
                  ? "bg-teal-500/25 text-teal-200"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => void startSession()}
          title="Reconnect"
          className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-zinc-400 transition-colors hover:bg-white/10 hover:text-white"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>
      </div>

      {/* Center Siri-Style Mic Orb */}
      <div className="relative my-4 flex h-56 w-56 items-center justify-center">
        <div
          style={{
            transform: `scale(${ringScale})`,
            opacity: muted ? 0.08 : 0.22 + level * 0.45,
          }}
          className={`pointer-events-none absolute h-40 w-40 rounded-full bg-gradient-to-tr ${accentGradient} blur-2xl transition-transform duration-75`}
        />
        <div
          style={{
            transform: `scale(${1 + level * 0.48})`,
            opacity:
              orbState === "speaking" || orbState === "playing" ? 0.55 : 0.15,
          }}
          className="pointer-events-none absolute h-36 w-36 rounded-full border border-teal-300/40 transition-transform duration-75"
        />

        <button
          type="button"
          onClick={() => void toggleMute()}
          style={{ transform: `scale(${orbScale})` }}
          className={`relative z-10 flex h-32 w-32 flex-col items-center justify-center rounded-full bg-gradient-to-br ${
            muted
              ? "from-zinc-700 to-zinc-900 opacity-70"
              : orbState === "error"
                ? "from-red-500 to-rose-700"
                : accentGradient
          } shadow-[0_0_50px_rgba(20,184,166,0.35)] transition-transform duration-75 focus:outline-none`}
        >
          <div className="flex h-[120px] w-[120px] flex-col items-center justify-center rounded-full bg-[#090B0E]/85 backdrop-blur-md">
            {muted ? (
              <MicOff className="h-7 w-7 text-zinc-400" />
            ) : orbState === "playing" ? (
              <Volume2 className="h-7 w-7 animate-pulse text-teal-300" />
            ) : (
              <Mic className="h-7 w-7 text-white" />
            )}

            <div className="mt-2 flex h-4 items-center gap-1">
              {[0.55, 0.9, 1.0, 0.85, 0.5].map((mult, idx) => {
                const h = muted
                  ? 3
                  : Math.max(3, Math.min(16, 3 + level * 18 * mult));
                return (
                  <span
                    key={idx}
                    style={{ height: `${h}px` }}
                    className="w-1 rounded-full bg-teal-300 transition-all duration-75"
                  />
                );
              })}
            </div>
          </div>
        </button>
      </div>

      {/* Status + Detected LID badge + Manual Flush */}
      <div className="mb-6 flex flex-wrap items-center justify-center gap-2.5">
        <span className="text-xs font-medium tracking-wide text-zinc-400">
          {statusText[orbState]}
        </span>
        {detectedPair && (
          <span className="rounded-full border border-teal-500/30 bg-teal-500/10 px-2.5 py-0.5 text-[11px] font-medium text-teal-300 uppercase">
            LID: {detectedPair.src} → {detectedPair.tgt}
          </span>
        )}
        {orbState === "speaking" && (
          <button
            type="button"
            onClick={handleManualFlush}
            className="rounded-full border border-white/15 bg-white/10 px-2.5 py-0.5 text-[11px] text-zinc-200 hover:bg-white/20"
          >
            End &amp; Translate
          </button>
        )}
      </div>

      {/* Live Recognized Text (ASR) + Translated Text (MT) */}
      <div className="w-full max-w-2xl space-y-3">
        <div className="min-h-[76px] rounded-2xl border border-white/10 bg-white/[0.03] px-5 py-4">
          <div className="mb-1 text-[11px] font-medium tracking-wider text-zinc-500 uppercase">
            Recognized ({activeSrc})
          </div>
          <p className="text-base leading-relaxed text-zinc-100">
            {asrText || (
              <span className="text-zinc-600">
                {mode === "streaming"
                  ? "Live words will appear here as you speak…"
                  : "Speech transcript will appear after you pause…"}
              </span>
            )}
          </p>
        </div>

        <div className="min-h-[88px] rounded-2xl border border-teal-500/25 bg-teal-950/20 px-5 py-4">
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] font-medium tracking-wider text-teal-400/80 uppercase">
              Translation ({activeTgt})
            </span>
            {lastWav && (
              <button
                type="button"
                onClick={() => playWavB64(lastWav)}
                className="inline-flex items-center gap-1 rounded-md bg-teal-500/15 px-2 py-0.5 text-[11px] font-medium text-teal-300 hover:bg-teal-500/25"
              >
                <Volume2 className="h-3 w-3" />
                Replay Audio
              </button>
            )}
          </div>
          <p className="text-lg font-medium leading-relaxed text-white">
            {mtText || (
              <span className="text-base font-normal text-zinc-600">
                Translated text &amp; voice will play automatically…
              </span>
            )}
          </p>
        </div>
      </div>

      {/* Metrics Strip */}
      <div className="mt-4 grid w-full max-w-2xl grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">End-to-Speech</div>
          <div className="mt-0.5 text-base font-semibold text-white">
            <NumberRoll
              value={metrics?.e2s_ms ?? null}
              decimals={0}
              suffix=" ms"
            />
          </div>
        </div>
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">Pipeline RTF</div>
          <div className="mt-0.5 text-base font-semibold text-teal-300">
            <NumberRoll value={metrics?.rtf ?? null} decimals={3} />
          </div>
        </div>
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">ASR / MT / TTS</div>
          <div className="mt-0.5 truncate font-mono text-xs text-zinc-300 tabular-nums">
            {metrics
              ? `${metrics.asr_ms.toFixed(0)} / ${metrics.mt_ms.toFixed(0)} / ${metrics.tts_ms.toFixed(0)} ms`
              : "—"}
          </div>
        </div>
        <div className="rounded-xl border border-white/10 bg-white/[0.02] px-3.5 py-2.5">
          <div className="text-[11px] text-zinc-500">Speech Audio</div>
          <div className="mt-0.5 text-base font-semibold text-white">
            <NumberRoll
              value={metrics?.audio_s ?? null}
              decimals={2}
              suffix=" s"
            />
          </div>
        </div>
      </div>
    </div>
  );
}
