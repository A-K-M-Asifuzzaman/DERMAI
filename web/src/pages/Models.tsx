import { Link } from "react-router-dom";
import { MODELS, type ModelSpec } from "../lib/data";
import { useInView } from "../lib/hooks";
import { PageHeader, Sparkline, TONE } from "../components/hud/primitives";
import { ScalingScatter } from "../components/hud/charts";

const STATUS: Record<ModelSpec["status"], { label: string; tone: string }> = {
  deployed: { label: "DEPLOYED", tone: "green" },
  baseline: { label: "BASELINE", tone: "cyan" },
  training: { label: "● TRAINING", tone: "amber" },
  retired: { label: "RETIRED", tone: "rose" },
  ablation: { label: "ABLATION", tone: "amber" },
};

export function Models() {
  return (
    <div>
      <PageHeader tag="02 · model registry" title="Four models, three trained on-device">
        Every card is live telemetry from the actual runs — parameter counts, backbones, and the
        real per-epoch validation curve. Click any model for its full configuration and training
        trace.
      </PageHeader>

      <div className="grid gap-5 md:grid-cols-2">
        {MODELS.map((m, i) => <Card key={m.id} model={m} i={i} />)}
      </div>

      {/* scaling scatter */}
      <div className="mt-6 panel edge p-6">
        <h3 className="display text-lg font-bold text-ink">Parameters vs accuracy</h3>
        <p className="mt-1 mb-4 max-w-2xl text-sm text-dim">
          The scaling result, now measured: 5× the parameters (B0 → ConvNeXt-Small) leaves
          balanced accuracy unchanged (0.724 → 0.721, CIs overlap). The ceiling is label noise,
          not capacity. The gate sits far higher on an easier task.
        </p>
        <ScalingScatter points={[
          { name: "Gate", params: 5.5, acc: 0.99, tone: "cyan" },
          { name: "B0", params: 5.3, acc: 0.724, tone: "violet" },
          { name: "ConvNeXt-S", params: 28, acc: 0.721, tone: "amber" },
        ]} />
        <p className="mono mt-2 text-[11px] text-mute">Both classifier points are final test balanced-accuracy (leakage-free splits).</p>
      </div>
    </div>
  );
}

function Card({ model, i }: { model: ModelSpec; i: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const color = TONE[model.tone];
  const status = STATUS[model.status];
  return (
    <Link to={`/models/${model.id}`} ref={ref as never} className={`reveal d${(i % 4) + 1} ${inView ? "in" : ""} panel edge brackets group block p-6 transition-transform hover:-translate-y-1`}>
      <div className="flex items-start justify-between">
        <div>
          <div className="mono text-[11px] uppercase tracking-widest text-mute">{model.stage} · {model.role}</div>
          <h3 className="display mt-1 text-xl font-bold text-ink group-hover:text-cyan">{model.name}</h3>
        </div>
        <span className="chip" style={{ color: TONE[status.tone], borderColor: `${TONE[status.tone]}66` }}>{status.label}</span>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3">
        <Spec label="Backbone" value={model.backbone} />
        <Spec label="Params" value={model.params} />
      </div>

      {model.curve.length > 1 ? (
        <div className="mt-4">
          <div className="mb-2 flex items-baseline justify-between">
            <span className="mono text-[11px] uppercase tracking-wider text-mute">
              {model.status === "training" ? "val curve · live" : "val balanced-acc / epoch"}
            </span>
            <span className="display text-lg font-bold" style={{ color }}>{(model.metric * 100).toFixed(1)}%</span>
          </div>
          <Sparkline data={model.curve} tone={model.tone} width={480} height={60} />
        </div>
      ) : (
        <div className="mt-4 flex items-center justify-between rounded-lg border border-dashed p-3" style={{ borderColor: `${color}44` }}>
          <span className="mono text-xs text-dim">{model.metricLabel}</span>
          <span className="display text-lg font-bold" style={{ color }}>zero-shot ✓</span>
        </div>
      )}

      <p className="mt-3 text-sm leading-relaxed text-dim">{model.summary}</p>
      <div className="mono mt-3 text-[11px] text-cyan opacity-0 transition-opacity group-hover:opacity-100">view configuration →</div>
    </Link>
  );
}

function Spec({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-line bg-[color:var(--bg-1)] px-3 py-2">
      <div className="mono text-[10px] uppercase tracking-wider text-mute">{label}</div>
      <div className="mt-0.5 text-sm font-semibold text-ink">{value}</div>
    </div>
  );
}
