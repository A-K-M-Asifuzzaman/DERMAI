import { Link } from "react-router-dom";
import type { HealthResponse } from "../types";
import { COUNTERS, HEADLINE_METRICS, PIPELINE } from "../lib/data";
import { useCountUp, useInView } from "../lib/hooks";
import { Gauge, TONE } from "../components/hud/primitives";
import { HeroCore } from "../components/hud/HeroCore";

const CARDS = [
  { to: "/architecture", icon: "⧉", title: "Architecture", desc: "The cascade, the RAG layer, the safety design." },
  { to: "/models", icon: "◈", title: "Models", desc: "Four models, per-epoch curves, full configs." },
  { to: "/dataset", icon: "▤", title: "Dataset", desc: "21 classes, the 27→20 merge, source provenance." },
  { to: "/forensics", icon: "⚠", title: "Forensics", desc: "The shortcuts the data offered — and the probes." },
  { to: "/metrics", icon: "◫", title: "Metrics", desc: "Calibration, per-class recall, skin-tone fairness." },
  { to: "/analyze", icon: "⊹", title: "Analyzer", desc: "Run the live cascade with full explainability." },
];

export function Overview({ svc }: { svc: HealthResponse | null }) {
  return (
    <div className="space-y-10">
      {/* hero band */}
      <div className="grid items-center gap-8 lg:grid-cols-[1.3fr_0.7fr]">
        <div>
          <span className="chip mb-4" style={{ color: TONE.green, borderColor: "#34e0a155" }}>
            ● {svc?.status === "ok" ? "system online" : "research build"}
          </span>
          <h1 className="display text-4xl font-extrabold leading-[1.05] sm:text-5xl">
            <span className="glow-text text-cyan">DERM</span>
            <span className="text-white">AI</span>
          </h1>
          <p className="mt-4 max-w-xl text-lg leading-relaxed text-dim">
            A cascaded skin-diagnosis pipeline — an out-of-distribution gate, a calibrated
            classifier over <span className="text-cyan">21 conditions</span>, and a
            retrieval-grounded reasoning layer — built on{" "}
            <span className="text-white">104,814 forensically-cleaned images</span>.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to="/analyze" className="btn-glow px-6 py-2.5 text-sm">▸ Launch Analyzer</Link>
            <Link to="/forensics" className="chip px-5 py-2.5" style={{ fontSize: 12 }}>Read the investigation →</Link>
          </div>
        </div>
        <div className="hidden justify-center lg:flex">
          <HeroCore size={320} />
        </div>
      </div>

      {/* counters */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        {COUNTERS.map((c) => <Counter key={c.label} {...c} />)}
      </div>

      {/* headline gauges */}
      <div className="panel edge brackets grid grid-cols-2 gap-6 p-8 lg:grid-cols-4">
        {HEADLINE_METRICS.map((m) => (
          <Gauge key={m.label} value={m.value} display={m.display} label={m.label} sub={m.sub} tone={m.tone} size={150} />
        ))}
      </div>

      {/* pipeline glance */}
      <div>
        <div className="mb-3 mono text-xs uppercase tracking-widest text-mute">the pipeline</div>
        <div className="flex flex-wrap items-center gap-2">
          {PIPELINE.map((s, i) => (
            <div key={s.id} className="flex items-center gap-2">
              <span className="panel px-3 py-2 text-sm text-white" style={{ borderColor: `${TONE[s.tone]}44` }}>
                <span className="mono mr-2 text-[10px]" style={{ color: TONE[s.tone] }}>{s.n}</span>{s.title}
              </span>
              {i < PIPELINE.length - 1 && <span className="text-mute">→</span>}
            </div>
          ))}
        </div>
      </div>

      {/* nav cards */}
      <div>
        <div className="mb-3 mono text-xs uppercase tracking-widest text-mute">explore</div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {CARDS.map((c, i) => <NavCard key={c.to} {...c} i={i} />)}
        </div>
      </div>
    </div>
  );
}

function Counter({ value, label }: { value: number; label: string }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const n = useCountUp(value, inView, 1500);
  const shown = value >= 1000 ? Math.round(n).toLocaleString() : Math.round(n).toString();
  return (
    <div ref={ref} className="panel edge p-4">
      <div className="display text-2xl font-bold text-cyan sm:text-3xl">{shown}</div>
      <div className="mono mt-1 text-[10px] uppercase leading-tight tracking-wider text-mute">{label}</div>
    </div>
  );
}

function NavCard({ to, icon, title, desc, i }: { to: string; icon: string; title: string; desc: string; i: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  return (
    <Link to={to} ref={ref as never} className={`reveal d${(i % 6) + 1} ${inView ? "in" : ""} panel edge group p-5 transition-transform hover:-translate-y-0.5`}>
      <div className="flex items-start gap-3">
        <span className="flex h-10 w-10 items-center justify-center rounded-lg text-lg text-cyan" style={{ border: "1px solid var(--line)" }}>{icon}</span>
        <div>
          <div className="display text-base font-semibold text-white group-hover:text-cyan">{title}</div>
          <div className="mt-1 text-sm text-dim">{desc}</div>
        </div>
      </div>
    </Link>
  );
}
