import type { AnalyseResponse, ExplainResponse, Urgency } from "../types";
import { TONE } from "./hud/primitives";

const URGENCY: Record<Urgency, { label: string; tone: string; blurb: string }> = {
  urgent: { label: "SEE A DOCTOR PROMPTLY", tone: "rose", blurb: "This pattern can be associated with skin cancer. Arrange an in-person assessment; don't rely on this tool to rule cancer in or out." },
  "see-clinician": { label: "WORTH A MEDICAL ASSESSMENT", tone: "amber", blurb: "Conditions like this can involve more than the skin and often need medical assessment." },
  monitor: { label: "KEEP AN EYE ON IT", tone: "cyan", blurb: "Usually benign, but changes in size, shape, colour, bleeding or itching are worth getting checked." },
  routine: { label: "USUALLY MANAGED IN PRIMARY CARE", tone: "green", blurb: "If it's painful, spreading, not improving, or affecting daily life, see a doctor." },
};

export function ExplainPanel({
  data,
  saliency,
  advising,
  originalPreview,
}: {
  data: AnalyseResponse;
  saliency: ExplainResponse | null;
  advising: boolean;
  originalPreview: string | null;
}) {
  // Gate rejection
  if (!data.is_skin) {
    return (
      <div className="panel edge brackets p-6">
        <div className="mono text-[11px] uppercase tracking-widest text-rose">✕ stage 1 · gate rejected</div>
        <h3 className="display mt-2 text-xl font-bold text-white">Not a skin photo</h3>
        <p className="mt-2 text-sm leading-relaxed text-dim">{data.reason}</p>
        <div className="mono mt-4 rounded-lg border border-line bg-[color:var(--bg-1)] p-3 text-xs text-mute">
          The out-of-distribution gate scored <span className="text-rose">p(skin) = {data.p_skin.toFixed(3)}</span>,
          below the 0.5 threshold — so the classifier never ran. This is the gate doing its job:
          a softmax over skin conditions would otherwise answer with a confident diagnosis.
        </div>
      </div>
    );
  }

  const top = data.predictions[0];
  const second = data.predictions[1];
  const spread = top && second ? top.probability - second.probability : 1;
  const u = data.urgency ? URGENCY[data.urgency] : null;

  // Confidence interpretation
  const conf =
    data.abstained ? { text: "below the confidence floor — the model declined to name a condition", tone: "amber" }
    : spread < 0.15 ? { text: "the top candidates are close — treat the ranking as uncertain", tone: "amber" }
    : top.probability > 0.7 ? { text: "a clear leading prediction", tone: "green" }
    : { text: "a moderate leading prediction", tone: "cyan" };

  return (
    <div className="space-y-5">
      {/* urgency banner */}
      {u && (
        <div className="panel p-4" style={{ borderColor: `${TONE[u.tone]}66` }}>
          <div className="flex items-center gap-2.5">
            <span className="h-2 w-2 rounded-full anim-breathe" style={{ background: TONE[u.tone], boxShadow: `0 0 10px ${TONE[u.tone]}` }} />
            <span className="mono text-xs font-semibold tracking-wider" style={{ color: TONE[u.tone] }}>{u.label}</span>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-dim">{u.blurb}</p>
        </div>
      )}

      {/* WHERE — Grad-CAM */}
      <div className="panel edge brackets p-6">
        <div className="mono mb-3 text-[11px] uppercase tracking-widest text-cyan">◈ where the model looked · grad-cam</div>
        <div className="grid grid-cols-2 gap-4">
          <figure>
            {originalPreview && <img src={originalPreview} alt="original" className="w-full rounded-lg border border-line object-cover" style={{ aspectRatio: "1" }} />}
            <figcaption className="mono mt-1.5 text-center text-[10px] uppercase tracking-wider text-mute">original</figcaption>
          </figure>
          <figure>
            {saliency ? (
              <img src={saliency.overlay} alt="saliency" className="w-full rounded-lg border object-cover" style={{ aspectRatio: "1", borderColor: "var(--line-bright)" }} />
            ) : (
              <div className="flex items-center justify-center rounded-lg border border-dashed border-line" style={{ aspectRatio: "1" }}>
                <span className="mono animate-pulse text-[11px] text-mute">computing saliency…</span>
              </div>
            )}
            <figcaption className="mono mt-1.5 text-center text-[10px] uppercase tracking-wider text-cyan">attention · {top?.label}</figcaption>
          </figure>
        </div>
        <p className="mt-3 text-xs leading-relaxed text-dim">
          {saliency?.note ?? "Warmer regions drove the top prediction. Attention on the lesion is reassuring; on a ruler or watermark, a shortcut. Saliency shows where, not why."}
        </p>
      </div>

      {/* WHY — ranking */}
      <div className="panel edge p-6">
        <div className="mb-3 flex items-baseline justify-between">
          <span className="mono text-[11px] uppercase tracking-widest text-violet">◈ why it ranked · distribution</span>
          <span className="mono text-[11px] text-mute">p(skin) {data.p_skin.toFixed(2)}</span>
        </div>

        {data.abstained && (
          <div className="mono mb-3 rounded border border-dashed border-line p-3 text-xs text-amber">◈ abstained — {data.reason}</div>
        )}

        <ul className="space-y-3.5">
          {data.predictions.map((p, i) => {
            const color = i === 0 ? TONE.cyan : "rgba(145,166,202,0.7)";
            return (
              <li key={p.label}>
                <div className="mb-1.5 flex items-baseline justify-between">
                  <span className="text-sm" style={{ color: i === 0 ? "#fff" : "var(--text-dim)", fontWeight: i === 0 ? 600 : 400 }}>
                    {i === 0 && "▸ "}{p.label}
                  </span>
                  <span className="mono text-xs" style={{ color }}>{(p.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full" style={{ background: "rgba(120,150,200,0.12)" }}>
                  <div className="h-full rounded-full" style={{ width: `${Math.max(p.probability * 100, 2)}%`, background: color, boxShadow: i === 0 ? `0 0 10px ${color}` : "none", transition: "width 0.7s" }} />
                </div>
              </li>
            );
          })}
        </ul>

        <div className="mt-4 flex items-center gap-2 border-t border-line pt-3">
          <span className="h-1.5 w-1.5 rounded-full" style={{ background: TONE[conf.tone] }} />
          <span className="mono text-[11px]" style={{ color: TONE[conf.tone] }}>{conf.text}</span>
        </div>
        <p className="mono mt-2 text-[11px] leading-relaxed text-mute">
          confidence is temperature-calibrated (ECE 0.023) — the percentage is meaningful, not
          just a rank. These are ranked possibilities, not a diagnosis.
        </p>
      </div>

      {/* guidance skeleton / content */}
      {advising && !data.guidance && (
        <div className="panel edge p-6">
          <span className="mono text-[11px] uppercase tracking-widest text-amber">◈ reasoning</span>
          <div className="mt-3 space-y-2">
            {[100, 92, 96, 60].map((w, i) => <div key={i} className="h-3 animate-pulse rounded" style={{ width: `${w}%`, background: "rgba(120,150,200,0.12)", animationDelay: `${i * 120}ms` }} />)}
          </div>
          <p className="mono mt-3 text-[11px] text-mute">gpt-5 reading photo + symptoms + retrieved sources…</p>
        </div>
      )}
      {data.guidance && (
        <div className="panel edge p-6">
          <span className="mono text-[11px] uppercase tracking-widest text-amber">◈ grounded guidance</span>
          <div className="mt-3 space-y-3 text-sm leading-relaxed text-dim">
            {data.guidance.split("\n\n").map((p, i) => <p key={i}>{p}</p>)}
          </div>
        </div>
      )}

      {/* WHAT GROUNDS IT — sources */}
      {data.citations.length > 0 && (
        <div className="panel edge p-6">
          <span className="mono text-[11px] uppercase tracking-widest text-green">◈ what grounds it · sources</span>
          <ul className="mt-3 space-y-2">
            {data.citations.map((c) => {
              const m = c.match(/^(.*) \((https?:\/\/.*)\)$/);
              return (
                <li key={c} className="flex items-center gap-2 text-sm">
                  <span className="text-green">↳</span>
                  {m ? <a href={m[2]} target="_blank" rel="noreferrer" className="text-cyan underline decoration-[rgba(34,211,238,0.4)] underline-offset-2 hover:text-white">{m[1]}</a> : <span className="text-dim">{c}</span>}
                </li>
              );
            })}
          </ul>
          <p className="mono mt-3 text-[11px] leading-relaxed text-mute">
            the assistant may assert nothing these passages don&apos;t support.
          </p>
        </div>
      )}

      <div className="mono flex flex-wrap gap-x-4 gap-y-1 px-1 text-[10px] text-mute">
        <span>{data.request_id}</span>
        {Object.entries(data.timings_ms).map(([k, v]) => <span key={k}>{k} {v}ms</span>)}
      </div>
    </div>
  );
}
