import { useCallback, useRef, useState } from "react";

/** Microscope-style upload target with an animated scan line while analysing. */
export function ScanUploader({
  file,
  onFile,
  scanning,
}: {
  file: File | null;
  onFile: (f: File | null) => void;
  scanning?: boolean;
}) {
  const [over, setOver] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const accept = useCallback(
    (f: File | undefined) => {
      if (!f || !f.type.startsWith("image/")) return;
      onFile(f);
      setPreview((old) => {
        if (old) URL.revokeObjectURL(old);
        return URL.createObjectURL(f);
      });
    },
    [onFile],
  );

  const clear = () => {
    onFile(null);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return null;
    });
    if (inputRef.current) inputRef.current.value = "";
  };

  if (file && preview) {
    return (
      <div className="relative overflow-hidden rounded-xl border border-[color:var(--line-bright)]">
        <img src={preview} alt="specimen" className="max-h-72 w-full object-contain bg-black" />
        {/* microscope reticle */}
        <div className="pointer-events-none absolute inset-0">
          <div className="absolute left-1/2 top-0 h-full w-px -translate-x-1/2" style={{ background: "rgba(34,211,238,0.25)" }} />
          <div className="absolute left-0 top-1/2 h-px w-full -translate-y-1/2" style={{ background: "rgba(34,211,238,0.25)" }} />
          {scanning && (
            <span
              className="absolute inset-x-0 top-0 h-16"
              style={{ background: "linear-gradient(rgba(34,211,238,0.35), transparent)", animation: "scan-y 2s linear infinite" }}
            />
          )}
        </div>
        <div className="flex items-center justify-between border-t border-[color:var(--line)] bg-[rgba(6,10,20,0.7)] px-4 py-2">
          <span className="mono truncate text-[11px] text-mute">
            {file.name} · {(file.size / 1024).toFixed(0)}KB
          </span>
          <button onClick={clear} className="mono text-[11px] uppercase tracking-wider text-dim hover:text-cyan">
            eject
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); accept(e.dataTransfer.files[0]); }}
      onClick={() => inputRef.current?.click()}
      className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition-colors"
      style={{ borderColor: over ? "var(--line-bright)" : "var(--line)", background: over ? "rgba(34,211,238,0.05)" : "transparent" }}
    >
      <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={(e) => accept(e.target.files?.[0])} />
      <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-full" style={{ border: "1.5px solid var(--line-bright)", boxShadow: "0 0 18px rgba(34,211,238,0.3)" }}>
        <span className="text-2xl text-cyan">⊹</span>
      </div>
      <p className="display text-sm font-semibold text-white">Drop specimen for analysis</p>
      <p className="mono mt-1 text-[11px] text-mute">click to browse · JPEG / PNG · ≤ 12MB</p>
    </div>
  );
}
