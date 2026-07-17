import { useState } from "react";
import { analyse, explain } from "../api";
import type { AnalyseResponse, ExplainResponse, Urgency } from "../types";
import { PageHeader, TONE } from "../components/hud/primitives";
import { ScanUploader } from "../components/ScanUploader";
import { ExplainPanel } from "../components/ExplainPanel";

export function Analyze() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [symptoms, setSymptoms] = useState("");
  const [busy, setBusy] = useState(false);
  const [advising, setAdvising] = useState(false);
  const [result, setResult] = useState<AnalyseResponse | null>(null);
  const [saliency, setSaliency] = useState<ExplainResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onFile = (f: File | null) => {
    setFile(f);
    setResult(null);
    setSaliency(null);
    setError(null);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return f ? URL.createObjectURL(f) : null;
    });
  };

  const run = async () => {
    if (!file) return;
    setBusy(true); setError(null); setResult(null); setSaliency(null); setAdvising(false);
    try {
      const fast = await analyse(file, symptoms, false);
      setResult(fast);
      if (!fast.is_skin) return;
      // fetch Grad-CAM and LLM guidance in parallel — both need the skin verdict
      explain(file, fast.predictions[0]?.label ?? "").then(setSaliency).catch(() => {});
      setAdvising(true);
      setResult(await analyse(file, symptoms, true));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setBusy(false); setAdvising(false);
    }
  };

  return (
    <div>
      <PageHeader tag="06 · live console" title="Run the cascade — with the reasoning shown">
        Upload a photo, add what you&apos;re noticing, and watch it flow through the real
        pipeline. Every prediction comes with its evidence: what the model looked at, why it
        ranked the way it did, and the sources behind the guidance.
      </PageHeader>

      <div className="grid gap-6 lg:grid-cols-[0.85fr_1.15fr]">
        {/* input */}
        <div className="panel edge brackets h-fit space-y-5 p-6">
          <ScanUploader file={file} onFile={onFile} scanning={busy} />
          <div>
            <label htmlFor="sx" className="mono mb-2 block text-[11px] uppercase tracking-widest text-dim">
              symptom log <span className="text-mute">/ optional</span>
            </label>
            <textarea
              id="sx" value={symptoms} onChange={(e) => setSymptoms(e.target.value)} rows={4}
              placeholder="Duration, itch, pain, spread, changes… the photo can't tell the model these."
              className="w-full resize-none rounded-lg border border-line bg-[color:var(--bg-1)] px-3.5 py-2.5 text-sm text-white placeholder:text-mute focus:border-[color:var(--line-bright)] focus:outline-none"
            />
          </div>
          <button onClick={run} disabled={!file || busy} className="btn-glow w-full py-3 text-sm">
            {advising ? "◈ reasoning…" : busy ? "◈ scanning…" : "▸ analyze"}
          </button>
          {error && (
            <div className="rounded-lg border p-3 text-sm" style={{ borderColor: "#ff5d7a55", color: "#ff9db0", background: "rgba(255,93,122,0.08)" }}>{error}</div>
          )}
          <p className="mono text-[10px] leading-relaxed text-mute">educational demo · not a medical device · not clinically validated</p>
        </div>

        {/* output */}
        <div>
          {result ? (
            <ExplainPanel data={result} saliency={saliency} advising={advising} originalPreview={preview} />
          ) : (
            <div className="panel edge flex h-full min-h-[380px] items-center justify-center p-6">
              <div className="text-center">
                <div className="mono text-sm text-mute">{busy ? "◈ running cascade…" : "awaiting specimen"}</div>
                <div className="mono mt-2 text-[11px] text-mute">predictions + explainability render here</div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* what "explainable" means here */}
      <div className="mt-8 grid gap-4 sm:grid-cols-3">
        {[
          ["Where it looked", TONE.cyan, "A Grad-CAM overlay shows the pixels that drove the top prediction. Attention on the lesion is reassuring; on a ruler or watermark, a red flag."],
          ["Why it ranked", TONE.violet, "The full probability distribution, its confidence, and whether the top candidates are close enough that the model is genuinely unsure."],
          ["What grounds it", TONE.green, "Every clinical sentence traces to a retrieved MedlinePlus or Wikipedia passage — listed, linked, and checkable."],
        ].map(([t, c, b]) => (
          <div key={t as string} className="panel edge p-5">
            <div className="mb-2 h-1 w-8 rounded" style={{ background: c as string, boxShadow: `0 0 10px ${c}` }} />
            <div className="display text-sm font-semibold text-white">{t}</div>
            <p className="mt-1.5 text-sm leading-relaxed text-dim">{b}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export const URGENCY_META: Record<Urgency, { label: string; tone: string }> = {
  urgent: { label: "SEE A DOCTOR PROMPTLY", tone: "rose" },
  "see-clinician": { label: "WORTH A MEDICAL ASSESSMENT", tone: "amber" },
  monitor: { label: "KEEP AN EYE ON IT", tone: "cyan" },
  routine: { label: "USUALLY MANAGED IN PRIMARY CARE", tone: "green" },
};
