import { Link, useParams } from "react-router-dom";
import { MODELS } from "../lib/data";
import { PageHeader, ProbeTable, TONE } from "../components/hud/primitives";

export function ModelDetail() {
  const { id } = useParams();
  const model = MODELS.find((m) => m.id === id);

  if (!model) {
    return (
      <div className="panel edge p-8 text-center">
        <div className="display text-lg text-white">Model not found</div>
        <Link to="/models" className="mono mt-3 inline-block text-sm text-cyan">← back to registry</Link>
      </div>
    );
  }

  const color = TONE[model.tone];
  const best = model.curve.length ? Math.max(...model.curve) : 0;

  return (
    <div>
      <Link to="/models" className="mono mb-4 inline-block text-xs text-mute hover:text-cyan">← model registry</Link>
      <PageHeader
        tag={`${model.stage} · ${model.role}`}
        title={model.name}
        right={<span className="chip self-start" style={{ color, borderColor: `${color}66` }}>{model.status.toUpperCase()}</span>}
      >
        {model.summary}
      </PageHeader>

      <div className="grid gap-5 lg:grid-cols-[1fr_1.4fr]">
        {/* left: config */}
        <div className="space-y-5">
          <div className="panel edge p-5">
            <div className="mono mb-3 text-[11px] uppercase tracking-widest text-cyan">training configuration</div>
            <ProbeTable rows={model.config} />
          </div>
          {model.test && (
            <div className="panel edge p-5">
              <div className="mono mb-3 text-[11px] uppercase tracking-widest text-green">test results</div>
              <div className="grid grid-cols-2 gap-3">
                {model.test.map((t) => (
                  <div key={t.label} className="rounded-lg border border-line bg-[color:var(--bg-1)] p-3">
                    <div className="display text-xl font-bold" style={{ color }}>{t.value}</div>
                    <div className="mono mt-0.5 text-[10px] uppercase tracking-wider text-mute">{t.label}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* right: curve + epochs */}
        <div className="space-y-5">
          {model.curve.length > 1 ? (
            <div className="panel edge brackets p-6">
              <div className="mb-4 flex items-baseline justify-between">
                <div className="mono text-[11px] uppercase tracking-widest text-mute">validation balanced-accuracy</div>
                <div className="display text-2xl font-bold" style={{ color }}>{(best * 100).toFixed(1)}%<span className="ml-1 text-xs text-mute">best</span></div>
              </div>
              <BigCurve data={model.curve} color={color} />
              <div className="mt-5 overflow-x-auto">
                <table className="w-full text-left">
                  <thead>
                    <tr className="mono text-[10px] uppercase tracking-wider text-mute">
                      <th className="pb-2 pr-4 font-normal">epoch</th>
                      {model.curve.map((_, i) => <th key={i} className="pb-2 px-1.5 text-right font-normal">{i + 1}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="mono text-xs">
                      <td className="py-1 pr-4 text-dim">bal-acc</td>
                      {model.curve.map((v, i) => (
                        <td key={i} className="px-1.5 py-1 text-right tabular-nums" style={{ color: v === best ? color : "var(--text-dim)" }}>
                          {v.toFixed(2).slice(1)}
                        </td>
                      ))}
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="panel edge p-8 text-center">
              <div className="display text-2xl font-bold" style={{ color }}>zero-shot</div>
              <div className="mono mt-1 text-xs text-mute">no training — used off the shelf</div>
            </div>
          )}

          <div className="panel edge p-5">
            <div className="mono mb-3 text-[11px] uppercase tracking-widest text-amber">notes</div>
            <ul className="space-y-2.5">
              {model.bullets.map((b, i) => (
                <li key={i} className="flex gap-2 text-sm leading-relaxed text-dim">
                  <span style={{ color }}>▸</span><span>{b}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* prev/next */}
      <div className="mt-8 flex justify-between">
        {MODELS.map((m) => m.id).indexOf(model.id) > 0 ? (
          <Link to={`/models/${MODELS[MODELS.findIndex((m) => m.id === model.id) - 1].id}`} className="mono text-sm text-mute hover:text-cyan">← {MODELS[MODELS.findIndex((m) => m.id === model.id) - 1].name}</Link>
        ) : <span />}
        {MODELS.findIndex((m) => m.id === model.id) < MODELS.length - 1 && (
          <Link to={`/models/${MODELS[MODELS.findIndex((m) => m.id === model.id) + 1].id}`} className="mono text-sm text-mute hover:text-cyan">{MODELS[MODELS.findIndex((m) => m.id === model.id) + 1].name} →</Link>
        )}
      </div>
    </div>
  );
}

function BigCurve({ data, color }: { data: number[]; color: string }) {
  const W = 640, H = 180, pad = 8;
  const min = Math.min(...data) - 0.03;
  const max = Math.max(...data) + 0.03;
  const pts = data.map((v, i) => {
    const x = pad + (i / (data.length - 1)) * (W - pad * 2);
    const y = H - pad - ((v - min) / (max - min)) * (H - pad * 2);
    return [x, y] as const;
  });
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = `${line} L${W - pad},${H - pad} L${pad},${H - pad} Z`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxHeight: 200 }}>
      <defs>
        <linearGradient id="bc" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={0.3} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      {[0.25, 0.5, 0.75].map((g) => (
        <line key={g} x1={pad} x2={W - pad} y1={pad + g * (H - pad * 2)} y2={pad + g * (H - pad * 2)} stroke="rgba(120,150,200,0.08)" />
      ))}
      <path d={area} fill="url(#bc)" />
      <path d={line} fill="none" stroke={color} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" style={{ filter: `drop-shadow(0 0 5px ${color}88)` }} />
      {pts.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={2.5} fill={color} />)}
    </svg>
  );
}
