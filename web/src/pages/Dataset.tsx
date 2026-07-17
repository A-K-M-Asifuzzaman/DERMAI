import { MERGES, DROPS, PER_CLASS, PIPELINE_STEPS, URGENCY_TIERS } from "../lib/data";
import { PageHeader, StatTile, TONE } from "../components/hud/primitives";

const SRC_TONE: Record<string, string> = { dermoscopic: "rose", clinical: "cyan", mixed: "violet", curated: "green" };

export function Dataset() {
  const total = PER_CLASS.reduce((s, c) => s + c.n, 0);
  return (
    <div>
      <PageHeader tag="03 · dataset" title="From 27 scraped folders to 21 clean classes">
        The raw folders weren&apos;t a taxonomy — they were the union of several scrapes, with
        synonyms and umbrella terms. Here&apos;s the cleaning: the merge, the drops, the curated
        Healthy class, and the source provenance behind each condition.
      </PageHeader>

      {/* pipeline stats */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {PIPELINE_STEPS.map((s) => <StatTile key={s.label} value={s.n} label={s.label} sub={s.detail} tone="cyan" />)}
      </div>

      {/* class roster */}
      <div className="mt-8 panel edge p-6">
        <div className="mb-4 flex items-baseline justify-between">
          <h3 className="display text-lg font-bold text-white">Class roster · 21 conditions</h3>
          <span className="mono text-xs text-mute">{total.toLocaleString()} test images</span>
        </div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {PER_CLASS.map((c) => (
            <div key={c.name} className="flex items-center justify-between rounded-lg border border-line bg-[color:var(--bg-1)] px-3 py-2">
              <div className="flex items-center gap-2">
                <span className="h-1.5 w-1.5 rounded-full" style={{ background: TONE[SRC_TONE[c.source]] }} />
                <span className="text-sm text-white">{c.name}</span>
              </div>
              <span className="mono text-[11px] text-mute">n={c.n}</span>
            </div>
          ))}
        </div>
        <div className="mt-4 flex flex-wrap gap-4">
          {Object.entries(SRC_TONE).map(([src, tone]) => (
            <span key={src} className="flex items-center gap-1.5 mono text-[11px] text-dim">
              <span className="h-2 w-2 rounded-full" style={{ background: TONE[tone] }} />{src}
            </span>
          ))}
        </div>
      </div>

      {/* merge + drop */}
      <div className="mt-6 grid gap-5 lg:grid-cols-2">
        <div className="panel edge p-6">
          <h3 className="display text-lg font-bold text-white">Synonym merges</h3>
          <p className="mt-1 mb-4 text-sm text-dim">Each a synonym or strict subset — no model can separate a synonym pair.</p>
          <div className="space-y-3">
            {MERGES.map((m) => (
              <div key={m.to} className="rounded-lg border border-line bg-[color:var(--bg-1)] p-3">
                <div className="flex flex-wrap items-center gap-2 text-sm">
                  <span className="mono text-mute">{m.from.join(" + ")}</span>
                  <span className="text-cyan">→</span>
                  <span className="font-semibold text-white">{m.to}</span>
                </div>
                <div className="mt-1 text-xs text-dim">{m.why}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-5">
          <div className="panel edge p-6" style={{ borderColor: "#ff5d7a33" }}>
            <h3 className="display text-lg font-bold text-white">Dropped umbrella folders</h3>
            <p className="mt-1 mb-4 text-sm text-dim">~1,984 real photos. Worth it — they poison the malignant boundary that matters most.</p>
            <div className="space-y-3">
              {DROPS.map((d) => (
                <div key={d.folder} className="rounded-lg border p-3" style={{ borderColor: "#ff5d7a22" }}>
                  <div className="mono text-sm text-rose">{d.folder}</div>
                  <div className="mt-1 text-xs text-dim">{d.why}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="panel edge p-6">
            <h3 className="display text-lg font-bold text-white">Urgency tiers</h3>
            <p className="mt-1 mb-4 text-sm text-dim">The product acts on the tier, not the fine class.</p>
            <div className="space-y-2">
              {URGENCY_TIERS.map((t) => (
                <div key={t.tier} className="flex items-center gap-3">
                  <span className="mono w-28 shrink-0 text-[11px] uppercase tracking-wider" style={{ color: TONE[t.tone] }}>{t.tier}</span>
                  <span className="text-xs text-dim">{t.classes.length} classes</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
