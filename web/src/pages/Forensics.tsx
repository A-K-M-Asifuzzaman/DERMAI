import { FINDINGS, type Finding } from "../lib/data";
import { useCountUp, useInView } from "../lib/hooks";
import { PageHeader, ProbeTable } from "../components/hud/primitives";

const VERDICT: Record<Finding["verdict"], { label: string; color: string }> = {
  killed: { label: "REMOVED", color: "#34e0a1" },
  reduced: { label: "REDUCED", color: "#fbbf24" },
  confound: { label: "OPEN · DOCUMENTED", color: "#ff5d7a" },
};

export function Forensics() {
  return (
    <div>
      <PageHeader tag="04 · data forensics" title="The dataset would have lied">
        The real contribution isn&apos;t the accuracy — it&apos;s proving the published 95%
        results on this data measure leakage and shortcuts, with the probes that catch them.
        Three defects, each found by looking, then measured.
      </PageHeader>

      <div className="space-y-5">
        {FINDINGS.map((f, i) => <Row key={f.headline} f={f} i={i} />)}
      </div>

      <div className="mt-8 panel edge brackets p-6">
        <div className="mono mb-2 text-[11px] uppercase tracking-widest text-cyan">the method that survives</div>
        <p className="text-lg leading-relaxed text-white">
          A metadata probe is necessary but not sufficient. Canonicalisation removes the
          fingerprint you can measure and leaves the one you can&apos;t — and Grad-CAM can&apos;t
          see it either. Only an adversarial source probe catches the pixel-level confound. Two
          popular explainability checks both pass a model that is exploiting provenance.
        </p>
      </div>

      {/* the payoff */}
      <div className="mt-6 panel edge p-6">
        <h3 className="display text-lg font-bold text-white">The payoff: the gate&apos;s accuracy is earned</h3>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="mono text-[11px] uppercase tracking-wider text-mute">
                <th className="pb-2 pr-4 font-normal">corpus</th>
                <th className="pb-2 px-3 text-right font-normal">metadata probe</th>
                <th className="pb-2 pl-3 text-right font-normal">trained CNN</th>
              </tr>
            </thead>
            <tbody className="mono">
              <tr className="border-t border-line">
                <td className="py-2 pr-4 text-dim">gate · raw images</td>
                <td className="px-3 py-2 text-right text-rose">98.9%</td>
                <td className="py-2 pl-3 text-right text-mute">~99% (worthless)</td>
              </tr>
              <tr className="border-t border-line">
                <td className="py-2 pr-4 text-dim">gate · canonical images</td>
                <td className="px-3 py-2 text-right text-green">58.5%</td>
                <td className="py-2 pl-3 text-right text-cyan">99.6%</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm leading-relaxed text-dim">
          On raw data a 99% gate was matched by a decision tree on file size. On canonical data
          the probe collapses to 58.5% while the CNN still reaches 99.6% — so the accuracy is now
          <span className="text-cyan"> earned from pixels</span>, not headers.
        </p>
      </div>
    </div>
  );
}

function Row({ f, i }: { f: Finding; i: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const v = VERDICT[f.verdict];
  const num = parseFloat(f.value);
  const counted = useCountUp(isNaN(num) ? 0 : num, inView, 1200);
  const suffix = f.value.replace(/^[\d.]+/, "");
  return (
    <div ref={ref} className={`reveal ${inView ? "in" : ""} panel edge grid gap-6 p-6 lg:grid-cols-[220px_1fr]`}>
      <div className="border-b border-line pb-4 lg:border-b-0 lg:border-r lg:pb-0 lg:pr-6">
        <span className="mono text-[11px] text-mute">FINDING {String(i + 1).padStart(2, "0")}</span>
        <div className="display mt-1 text-4xl font-extrabold" style={{ color: v.color }}>
          {isNaN(num) ? f.value : counted.toFixed(f.value.includes(".") ? 1 : 0)}{suffix}
        </div>
        <span className="mono mt-2 inline-block text-[10px] uppercase tracking-widest" style={{ color: v.color }}>{v.label}</span>
        {f.probe && <div className="mt-4"><ProbeTable rows={f.probe} /></div>}
      </div>
      <div>
        <h3 className="display text-lg font-bold text-white">{f.headline}</h3>
        <p className="mono mt-1 text-xs text-dim">{f.floor}</p>
        <p className="mt-3 text-[15px] leading-relaxed text-dim">{f.body}</p>
      </div>
    </div>
  );
}
