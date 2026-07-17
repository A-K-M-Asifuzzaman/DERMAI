import type { ReactNode } from "react";
import { useCountUp, useInView } from "../../lib/hooks";

// Editorial palette. Keys kept (cyan/violet/green/amber/rose/blue) so existing
// pages recolor without edits; values are the clinical accents.
const TONE: Record<string, string> = {
  cyan: "#0f7d5f", // primary accent (emerald)
  blue: "#3b6fb0",
  green: "#0f7d5f",
  amber: "#b06a1c",
  rose: "#bd3b30",
  violet: "#6a4fb0",
};
const TRACK = "#ece9e3";

/** Glassmorphic HUD panel with optional corner brackets. */
export function GlowCard({
  children,
  className = "",
  brackets = false,
}: {
  children: ReactNode;
  className?: string;
  brackets?: boolean;
}) {
  void brackets;
  return <div className={`panel ${className}`}>{children}</div>;
}

/** Small uppercase mono chip, e.g. a status or section tag. */
export function Chip({ children, tone }: { children: ReactNode; tone?: string }) {
  return (
    <span className="chip" style={tone ? { color: TONE[tone], borderColor: `${TONE[tone]}55` } : undefined}>
      {children}
    </span>
  );
}

/**
 * Circular HUD gauge (the reference's 90-bpm rings). Animates its arc and centre
 * value into place when scrolled into view.
 */
export function Gauge({
  value,
  display,
  label,
  sub,
  tone = "cyan",
  size = 168,
}: {
  value: number; // 0..1
  display: string;
  label: string;
  sub?: string;
  tone?: string;
  size?: number;
}) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const color = TONE[tone] ?? TONE.cyan;
  const r = size / 2 - 10;
  const circ = 2 * Math.PI * r;
  const shown = useCountUp(value, inView, 1200);
  const offset = circ * (1 - shown);

  return (
    <div ref={ref} className="flex flex-col items-center">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size}>
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={TRACK} strokeWidth={5} />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={r}
            fill="none"
            stroke={color}
            strokeWidth={5}
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={offset}
            transform={`rotate(-90 ${size / 2} ${size / 2})`}
            style={{ transition: "stroke-dashoffset 0.1s linear" }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="display text-[26px] font-semibold text-ink">{display}</span>
          {sub && <span className="mono mt-0.5 text-[10px] text-mute">{sub}</span>}
        </div>
      </div>
      <span className="mt-3 text-xs font-medium uppercase tracking-wide text-dim">{label}</span>
    </div>
  );
}

/**
 * Training-curve sparkline with a gradient fill. Path is drawn on reveal via a
 * stroke-dashoffset animation, so the curve "writes" itself in.
 */
export function Sparkline({
  data,
  tone = "cyan",
  width = 220,
  height = 60,
}: {
  data: number[];
  tone?: string;
  width?: number;
  height?: number;
}) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const color = TONE[tone] ?? TONE.cyan;
  if (data.length < 2) return <div ref={ref} style={{ width, height }} />;

  const min = Math.min(...data) - 0.02;
  const max = Math.max(...data) + 0.02;
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - ((v - min) / (max - min)) * height;
    return [x, y] as const;
  });
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = `${line} L${width},${height} L0,${height} Z`;
  const id = `spark-${tone}-${Math.round(data[0] * 1000)}`;

  return (
    <div ref={ref} style={{ width, height }}>
      <svg width={width} height={height}>
        <defs>
          <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.28} />
            <stop offset="100%" stopColor={color} stopOpacity={0} />
          </linearGradient>
        </defs>
        <path d={area} fill={`url(#${id})`} opacity={inView ? 1 : 0} style={{ transition: "opacity 0.8s 0.3s" }} />
        <path
          d={line}
          fill="none"
          stroke={color}
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
          style={{
            strokeDasharray: 1000,
            strokeDashoffset: inView ? 0 : 1000,
            transition: "stroke-dashoffset 1.4s cubic-bezier(0.16,1,0.3,1)",
          }}
        />
        {pts.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={i === pts.length - 1 ? 3 : 0} fill={color} opacity={inView ? 1 : 0} />
        ))}
      </svg>
    </div>
  );
}

/** Animated horizontal meter with a value label. */
export function Meter({ value, tone = "cyan", label, right }: { value: number; tone?: string; label: string; right?: string }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const color = TONE[tone] ?? TONE.cyan;
  return (
    <div ref={ref}>
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-sm text-dim">{label}</span>
        {right && <span className="mono text-xs" style={{ color }}>{right}</span>}
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ background: TRACK }}>
        <div
          className="h-full rounded-full"
          style={{
            width: inView ? `${Math.max(value * 100, 2)}%` : "0%",
            background: color,
            transition: "width 1.1s cubic-bezier(0.16,1,0.3,1)",
          }}
        />
      </div>
    </div>
  );
}

/** Compact KPI tile. */
export function StatTile({ value, label, sub, tone = "cyan" }: { value: string; label: string; sub?: string; tone?: string }) {
  const color = TONE[tone] ?? TONE.cyan;
  return (
    <div className="panel p-4">
      <div className="display text-2xl font-semibold" style={{ color }}>{value}</div>
      <div className="mt-1 text-[11px] font-medium uppercase tracking-wide text-mute">{label}</div>
      {sub && <div className="mt-1 text-xs text-dim">{sub}</div>}
    </div>
  );
}

/** Two-column key/value readout table. */
export function ProbeTable({ rows }: { rows: { label: string; value: string }[] }) {
  return (
    <div className="divide-y divide-[color:var(--border)]">
      {rows.map((r) => (
        <div key={r.label} className="flex items-center justify-between py-2">
          <span className="text-[13px] text-dim">{r.label}</span>
          <span className="mono text-[13px] text-ink">{r.value}</span>
        </div>
      ))}
    </div>
  );
}

/** Page header with an eyebrow tag + optional trailing content. */
export function PageHeader({ tag, title, children, right }: { tag: string; title: React.ReactNode; children?: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-9 flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-2xl">
        <span className="mb-3 block text-[11px] font-semibold uppercase tracking-[0.14em] text-cyan">{tag}</span>
        <h1 className="display text-[34px] leading-[1.1] text-ink sm:text-[42px]">{title}</h1>
        {children && <p className="mt-4 text-[15.5px] leading-relaxed text-dim">{children}</p>}
      </div>
      {right}
    </div>
  );
}

export { TONE };
