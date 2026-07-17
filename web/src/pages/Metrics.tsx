import { useEffect, useState } from "react";
import { HEADLINE_METRICS, PER_CLASS, SKIN_TONE, TOPK } from "../lib/data";
import { metrics as fetchMetrics } from "../api";
import type { MetricsResponse } from "../types";
import { useInView } from "../lib/hooks";
import { Gauge, Meter, PageHeader, TONE } from "../components/hud/primitives";
import { ConfusionHeatmap, Radar } from "../components/hud/charts";
import { CM_LABELS, CONFUSION } from "../lib/confusion";

export function Metrics() {
  const [live, setLive] = useState<MetricsResponse | null>(null);
  useEffect(() => {
    const poll = () => fetchMetrics().then(setLive).catch(() => setLive(null));
    poll();
    const id = setInterval(poll, 5000);
    return () => clearInterval(id);
  }, []);

  return (
    <div>
      <PageHeader tag="05 · evaluation" title="Measured honestly, reported in full">
        Balanced accuracy over plain accuracy. Bootstrap confidence intervals on every headline.
        Calibration and per-skin-tone fairness — reported, not averaged away.
      </PageHeader>

      {/* gauges */}
      <div className="panel edge brackets grid grid-cols-2 gap-6 p-8 lg:grid-cols-4">
        {HEADLINE_METRICS.map((m) => (
          <Gauge key={m.label} value={m.value} display={m.display} label={m.label} sub={m.sub} tone={m.tone} size={150} />
        ))}
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-2">
        {/* top-k */}
        <div className="panel edge p-6">
          <h3 className="display mb-1 text-lg font-bold text-white">Top-k accuracy</h3>
          <p className="mb-4 text-sm text-dim">The UI shows three ranked suggestions — top-3 is what the product actually promises.</p>
          <div className="space-y-4">
            {TOPK.map((t) => (
              <Meter key={t.k} value={t.acc} label={t.k} right={`${(t.acc * 100).toFixed(1)}%`} tone={t.k === "Top-3" ? "green" : "cyan"} />
            ))}
          </div>
        </div>

        {/* calibration */}
        <div className="panel edge p-6">
          <h3 className="display mb-1 text-lg font-bold text-white">Calibration</h3>
          <p className="mb-4 text-sm text-dim">Temperature scaling on validation cut ECE 42% at zero accuracy cost.</p>
          <div className="grid grid-cols-2 gap-4">
            <div className="rounded-lg border border-line bg-[color:var(--bg-1)] p-4 text-center">
              <div className="display text-2xl font-bold text-rose">0.040</div>
              <div className="mono mt-1 text-[10px] uppercase tracking-wider text-mute">ECE · uncalibrated</div>
            </div>
            <div className="rounded-lg border border-line bg-[color:var(--bg-1)] p-4 text-center">
              <div className="display text-2xl font-bold text-green">0.023</div>
              <div className="mono mt-1 text-[10px] uppercase tracking-wider text-mute">ECE · T = 0.87</div>
            </div>
          </div>
          <p className="mono mt-4 text-[11px] leading-relaxed text-mute">
            T &lt; 1 means the model was <span className="text-amber">under</span>-confident — a
            side-effect of label smoothing. Temperature sharpened it back.
          </p>
        </div>
      </div>

      {/* confusion heatmap + radar */}
      <div className="mt-6 grid gap-5 lg:grid-cols-[1.3fr_0.7fr]">
        <div className="panel edge p-6">
          <h3 className="display text-lg font-bold text-white">Confusion matrix · row-normalised</h3>
          <p className="mt-1 mb-4 text-sm text-dim">
            The confusions are clinically plausible — Fungal↔Eczema, Sun Damage→Eczema,
            Lupus→Actinic Keratosis — pairs a dermatologist also finds hard. That is evidence
            the model learned dermatology, not noise.
          </p>
          <ConfusionHeatmap labels={CM_LABELS} matrix={CONFUSION} />
        </div>
        <div className="panel edge p-6">
          <h3 className="display text-lg font-bold text-white">Recall radar</h3>
          <p className="mt-1 mb-2 text-sm text-dim">All 21 classes at a glance — the notch is where the source-confounded easy classes bulge out.</p>
          <Radar data={PER_CLASS.map((c) => ({ name: c.name, recall: c.recall }))} />
        </div>
      </div>

      {/* per-class recall */}
      <div className="mt-6 panel edge p-6">
        <div className="mb-4 flex items-baseline justify-between">
          <h3 className="display text-lg font-bold text-white">Per-class recall · all 21</h3>
          <span className="mono text-[11px] text-mute">green &gt; 0.85 · amber &lt; 0.65</span>
        </div>
        <div className="grid gap-x-8 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
          {PER_CLASS.map((c) => (
            <Meter key={c.name} value={c.recall} label={`${c.name} (n=${c.n})`} right={c.recall.toFixed(2)}
              tone={c.recall > 0.85 ? "green" : c.recall > 0.65 ? "cyan" : "amber"} />
          ))}
        </div>
        <p className="mono mt-4 text-[11px] leading-relaxed text-mute">
          Melanoma &amp; BCC lead at 0.97 — but that recall is partly the source confound
          (Forensics §04), not pure dermatology.
        </p>
      </div>

      {/* skin-tone fairness */}
      <div className="mt-6 panel edge p-6">
        <h3 className="display text-lg font-bold text-white">Skin-tone fairness · ITA strata</h3>
        <p className="mt-1 mb-5 text-sm text-dim">
          Dermatology AI usually drops 10–20pp on darker skin. Here the spread is
          <span className="text-green"> 1.6pp</span>, with overlapping confidence intervals.
        </p>
        <ToneBars />
        <p className="mono mt-4 text-[11px] text-mute">overall 0.724 · darkest 0.704 · very-light 0.720 · no detectable disparity</p>
      </div>

      {/* live telemetry */}
      <div className="mt-6 panel edge p-6">
        <div className="mb-4 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full anim-breathe" style={{ background: live ? "#34e0a1" : "#5b6d90", boxShadow: live ? "0 0 8px #34e0a1" : "none" }} />
          <h3 className="display text-lg font-bold text-white">Live serving telemetry</h3>
        </div>
        {live ? (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <Live label="requests" value={String(live.counters.requests_total ?? 0)} />
            <Live label="gate rejects" value={`${((live.rates.gate_reject_rate ?? 0) * 100).toFixed(0)}%`} />
            <Live label="abstentions" value={`${((live.rates.abstain_rate ?? 0) * 100).toFixed(0)}%`} />
            <Live label="cascade p50" value={live.latency_seconds.cascade?.p50 ? `${(live.latency_seconds.cascade.p50 * 1000).toFixed(0)}ms` : "—"} />
          </div>
        ) : (
          <p className="mono text-sm text-mute">backend offline — start the API to see live counters, latency and prediction drift.</p>
        )}
      </div>
    </div>
  );
}

function ToneBars() {
  const { ref, inView } = useInView<HTMLDivElement>();
  return (
    <div ref={ref} className="flex items-end justify-between gap-2" style={{ height: 180 }}>
      {SKIN_TONE.map((t, i) => {
        const h = ((t.acc - 0.6) / 0.2) * 100;
        return (
          <div key={t.tone} className="flex flex-1 flex-col items-center">
            <span className="mono mb-1 text-[10px] text-cyan">{t.acc.toFixed(2)}</span>
            <div className="w-full rounded-t" style={{
              height: inView ? `${h}%` : "0%",
              background: "linear-gradient(#22d3ee, #22d3ee44)",
              boxShadow: "0 0 12px #22d3ee55",
              transition: `height 0.9s cubic-bezier(0.16,1,0.3,1) ${i * 70}ms`,
            }} />
            <span className="mono mt-2 text-center text-[9px] leading-tight text-mute">{t.tone}<br />n={t.n}</span>
          </div>
        );
      })}
    </div>
  );
}

function Live({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-line bg-[color:var(--bg-1)] p-3">
      <div className="display text-xl font-bold text-cyan">{value}</div>
      <div className="mono mt-0.5 text-[10px] uppercase tracking-wider text-mute">{label}</div>
    </div>
  );
}

void TONE;
