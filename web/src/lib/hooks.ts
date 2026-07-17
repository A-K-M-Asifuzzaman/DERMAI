import { useEffect, useRef, useState } from "react";

/** Reveal-on-scroll. Returns a ref and whether it has entered the viewport once. */
export function useInView<T extends HTMLElement = HTMLDivElement>(
  opts: IntersectionObserverInit = { threshold: 0.2 },
) {
  const ref = useRef<T>(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // Respect users who asked the OS to reduce motion: reveal immediately.
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setInView(true);
      return;
    }
    const obs = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setInView(true);
        obs.disconnect(); // once revealed, stay revealed
      }
    }, opts);
    obs.observe(el);

    // Safety net: content must never be permanently invisible because the observer
    // was slow or never fired (some headless/embedded browsers don't deliver the
    // initial callback). Force-reveal after a short grace period regardless.
    const fallback = window.setTimeout(() => setInView(true), 1500);

    return () => {
      obs.disconnect();
      clearTimeout(fallback);
    };
  }, [opts]);

  return { ref, inView };
}

/**
 * Count from 0 to `target` once `active`. Eased so big numbers decelerate into place.
 * Returns the current value; format at the call site.
 */
export function useCountUp(target: number, active: boolean, durationMs = 1400) {
  const [value, setValue] = useState(0);
  const started = useRef(false);

  useEffect(() => {
    if (!active || started.current) return;
    started.current = true;

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setValue(target);
      return;
    }

    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min((now - t0) / durationMs, 1);
      const eased = 1 - Math.pow(1 - p, 3); // easeOutCubic
      setValue(target * eased);
      if (p < 1) raf = requestAnimationFrame(tick);
      else setValue(target);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, target, durationMs]);

  return value;
}
