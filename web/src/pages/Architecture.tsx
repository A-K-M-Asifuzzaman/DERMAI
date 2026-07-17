import { PIPELINE } from "../lib/data";
import { PageHeader, TONE } from "../components/hud/primitives";

export function Architecture() {
  return (
    <div>
      <PageHeader tag="01 · architecture" title="A cascade, not a black box">
        Each stage is accountable. The gate can reject, the classifier can abstain, and the
        language model may assert nothing a retrieved source doesn&apos;t support. Two stages,
        not three — a third would multiply error rates and a mistake would be unrecoverable.
      </PageHeader>

      {/* vertical stage flow */}
      <div className="relative space-y-4">
        {PIPELINE.map((s, i) => {
          const color = TONE[s.tone];
          return (
            <div key={s.id} className="panel edge relative p-6">
              <div className="flex items-start gap-5">
                <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-xl" style={{ border: `1.5px solid ${color}`, boxShadow: `0 0 18px ${color}44`, color }}>
                  <span className="display text-xl font-bold">{s.n}</span>
                </div>
                <div className="flex-1">
                  <div className="flex flex-wrap items-baseline gap-3">
                    <h3 className="display text-lg font-bold text-white">{s.title}</h3>
                    <span className="mono text-xs text-mute">{s.detail}</span>
                  </div>
                  <p className="mt-2 text-[15px] leading-relaxed text-dim">{s.long}</p>
                </div>
              </div>
              {i < PIPELINE.length - 1 && (
                <div className="absolute -bottom-4 left-[43px] z-10 text-mute">↓</div>
              )}
            </div>
          );
        })}
      </div>

      {/* design decisions */}
      <div className="mt-10 grid gap-4 md:grid-cols-3">
        <Decision title="Why two stages, not three" color={TONE.cyan}
          body="A separate diseased-vs-healthy binary would multiply error rates (0.95³ ≈ 0.77 end-to-end) and a mistake there is unrecoverable. Healthy is instead the 21st class, competing against every condition in one softmax." />
        <Decision title="Why the gate is load-bearing" color={TONE.violet}
          body="Stage 2 is a softmax over skin conditions — hand it a cat and it must answer with a disease. The gate is what makes 'not skin' expressible at all." />
        <Decision title="Why the LLM only communicates" color={TONE.amber}
          body="The CNN produces the calibrated, auditable number. The LLM reconciles it with the photo and symptoms and grounds every claim in a source — but it never invents a diagnosis." />
      </div>

      {/* RAG detail */}
      <div className="mt-6 panel edge p-6">
        <h3 className="display text-lg font-bold text-white">The retrieval layer</h3>
        <div className="mt-4 grid gap-6 md:grid-cols-2">
          <div>
            <div className="mono mb-2 text-[11px] uppercase tracking-wider text-cyan">hybrid retrieval</div>
            <p className="text-sm leading-relaxed text-dim">
              BM25 catches rare clinical tokens (<span className="text-white">molluscum</span>,
              a drug name) where exact match beats embeddings; dense retrieval catches paraphrase
              (&ldquo;itchy patches behind my knees&rdquo; → eczema). Fused with Reciprocal Rank
              Fusion so the two score scales never need reconciling.
            </p>
          </div>
          <div>
            <div className="mono mb-2 text-[11px] uppercase tracking-wider text-green">two-tier corpus</div>
            <p className="text-sm leading-relaxed text-dim">
              <span className="text-white">MedlinePlus</span> (public-domain, clinically
              reviewed) is tier 1. Where it has no page — lichen planus, molluscum —{" "}
              <span className="text-white">Wikipedia</span> fills the gap, labelled in every
              citation. 235 chunks, <span className="text-green">zero coverage gaps</span> across
              all 21 classes.
            </p>
          </div>
        </div>
      </div>

      {/* safety */}
      <div className="mt-6 panel edge p-6" style={{ borderColor: "#ff5d7a33" }}>
        <h3 className="display text-lg font-bold text-white">Safety architecture</h3>
        <div className="mt-4 grid gap-4 sm:grid-cols-3">
          {[
            ["Static floor", "URGENCY_GUIDANCE is version-controlled text injected by tier — it cannot drift, and tests assert the malignant tiers say 'see a doctor'."],
            ["Grounding constraint", "The system prompt forbids any clinical claim a retrieved passage doesn't support, and requires saying so when coverage is absent."],
            ["Abstention", "Below 30% top-1 confidence the cascade declines to name a condition — a confident wrong answer is worse than 'I'm not sure'."],
          ].map(([t, b]) => (
            <div key={t}>
              <div className="mono text-[11px] uppercase tracking-wider text-rose">{t}</div>
              <p className="mt-1.5 text-sm leading-relaxed text-dim">{b}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Decision({ title, body, color }: { title: string; body: string; color: string }) {
  return (
    <div className="panel edge p-5">
      <div className="mb-2 h-1 w-8 rounded" style={{ background: color, boxShadow: `0 0 10px ${color}` }} />
      <h4 className="display text-sm font-semibold text-white">{title}</h4>
      <p className="mt-2 text-sm leading-relaxed text-dim">{body}</p>
    </div>
  );
}
