import { useEffect, useRef, useState } from "react";

interface NumberRollProps {
  value: number | null;
  decimals?: number;
  suffix?: string;
  placeholder?: string;
}

/** Smoothly interpolates numeric metric changes (Hairline-style micro-interaction). */
export function NumberRoll({
  value,
  decimals = 1,
  suffix = "",
  placeholder = "—",
}: NumberRollProps) {
  const [display, setDisplay] = useState<number | null>(value);
  const prevRef = useRef<number>(value ?? 0);

  useEffect(() => {
    if (value === null) {
      setDisplay(null);
      prevRef.current = 0;
      return;
    }

    const start = prevRef.current;
    const end = value;
    const duration = 280;
    const t0 = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(start + (end - start) * eased);
      if (p < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        prevRef.current = end;
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value]);

  if (display === null) {
    return <span className="tabular-nums text-zinc-400">{placeholder}</span>;
  }

  return (
    <span className="tabular-nums">
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}
