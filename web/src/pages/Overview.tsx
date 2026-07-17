import { Link } from "react-router-dom";
import type { HealthResponse } from "../types";
import { COUNTERS, HEADLINE_METRICS, PIPELINE } from "../lib/data";
import { useCountUp, useInView } from "../lib/hooks";
import { Gauge, TONE } from "../components/hud/primitives";

const CARDS = [
  { to: "/architecture", title: "Architecture", desc: "The cascade, the retrieval layer, the safety design." },
  { to: "/models", title: "Models", desc: "Four models, per-epoch curves, full training configs." },
  { to: "/dataset", title: "Dataset", desc: "21 classes, the 27→20 merge, source provenance." },
  { to: "/forensics", title: "Forensics", desc: "The shortcuts the data offered — and the probes that caught them." },
  { to: "/metrics", title: "Metrics", desc: "Calibration, confusion, per-class recall, skin-tone fairness." },
  { to: "/analyze", title: "Analyzer", desc: "Run the live cascade with per-prediction explainability." },
];

export function Overview({ svc }: { svc: HealthResponse | null }) {
  return (
    <div className="space-y-12">
      {/* editorial hero */}
      <header className="border-b border-line pb-10">
        <span className="text-[11px] font-semibold uppercase tracking-[0.16em] text-cyan">
          {svc?.status === "ok" ? "System online" : "Research build"}
        </span>
        <h1 className="display mt-4 max-w-3xl text-[44px] leading-[1.08] text-ink sm:text-[56px]">
          Skin-disease triage that <span className="serif-i text-cyan">shows its reasoning</span>.
        </h1>
        <p className="mt-5 max-w-2xl text-lg leading-relaxed text-dim">
          A cascaded pipeline — an out-of-distribution gate, a calibrated classifier over
          21 conditions, and a retrieval-grounded reasoning layer — built on 104,814
          forensically-cleaned images. Every prediction comes with the evidence behind it.
        </p>
        <div className="mt-7 flex flex-wrap gap-3">
          <Link to="/analyze" className="btn-glow px-6 py-2.5 text-sm">Launch the analyzer</Link>
          <Link to="/forensics" className="btn-ghost px-6 py-2.5 text-sm">Read the investigation</Link>
        </div>
      </header>

      {/* counters */}
      <div className="grid grid-cols-2 gap-6 sm:grid-cols-4">
        {COUNTERS.map((c) => <Counter key={c.label} {...c} />)}
      </div>

      {/* headline metrics */}
      <section>
        <SectionLabel>Headline results</SectionLabel>
        <div className="panel grid grid-cols-2 gap-8 p-8 lg:grid-cols-4">
          {HEADLINE_METRICS.map((m) => (
            <Gauge key={m.label} value={m.value} display={m.display} label={m.label} sub={m.sub} tone={m.tone} size={148} />
          ))}
        </div>
      </section>

      {/* pipeline */}
      <section>
        <SectionLabel>The pipeline</SectionLabel>
        <div className="flex flex-wrap items-center gap-2.5">
          {PIPELINE.map((s, i) => (
            <div key={s.id} className="flex items-center gap-2.5">
              <span className="panel px-4 py-2.5 text-sm text-ink">
                <span className="mono mr-2 text-xs text-mute">{s.n}</span>{s.title}
              </span>
              {i < PIPELINE.length - 1 && <span className="text-mute">→</span>}
            </div>
          ))}
        </div>
      </section>

      {/* explore */}
      <section>
        <SectionLabel>Explore</SectionLabel>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {CARDS.map((c, i) => <NavCard key={c.to} {...c} i={i} />)}
        </div>
      </section>
    </div>
  );
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return <div className="mb-4 text-[11px] font-semibold uppercase tracking-[0.14em] text-mute">{children}</div>;
}

function Counter({ value, label }: { value: number; label: string }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const n = useCountUp(value, inView, 1400);
  const shown = value >= 1000 ? Math.round(n).toLocaleString() : Math.round(n).toString();
  return (
    <div ref={ref}>
      <div className="display text-3xl font-semibold text-ink sm:text-4xl">{shown}</div>
      <div className="mt-1.5 text-[12px] leading-tight text-mute">{label}</div>
    </div>
  );
}

function NavCard({ to, title, desc, i }: { to: string; title: string; desc: string; i: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  void TONE;
  return (
    <Link to={to} ref={ref as never} className={`reveal d${(i % 6) + 1} ${inView ? "in" : ""} panel group p-5 transition-shadow hover:shadow-md`}>
      <div className="flex items-center justify-between">
        <div className="display text-lg text-ink group-hover:text-cyan">{title}</div>
        <span className="text-mute transition-transform group-hover:translate-x-0.5 group-hover:text-cyan">→</span>
      </div>
      <div className="mt-2 text-sm leading-relaxed text-dim">{desc}</div>
    </Link>
  );
}
