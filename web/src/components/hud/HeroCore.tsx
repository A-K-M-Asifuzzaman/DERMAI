/**
 * The hero centrepiece: concentric rotating HUD rings around a stylised skin-layer
 * core, with pulsing scan rings. Pure SVG/CSS so it stays crisp and cheap. Motifs
 * blend the four requested themes -- medical HUD rings, an anatomy/skin cross-section
 * at the centre, a microscope aperture, and orbiting neural nodes.
 */
export function HeroCore({ size = 460 }: { size?: number }) {
  const c = size / 2;
  const orbit = Array.from({ length: 8 });

  return (
    <div className="relative anim-float" style={{ width: size, height: size }}>
      {/* pulsing rings */}
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="absolute rounded-full"
          style={{
            inset: size * 0.16,
            border: "1px solid rgba(34,211,238,0.4)",
            animation: `pulse-ring 3.6s ease-out ${i * 1.2}s infinite`,
          }}
        />
      ))}

      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ filter: "drop-shadow(0 0 24px rgba(34,211,238,0.25))" }}>
        <defs>
          <radialGradient id="core-glow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity={0.5} />
            <stop offset="55%" stopColor="#4f8cff" stopOpacity={0.12} />
            <stop offset="100%" stopColor="#4f8cff" stopOpacity={0} />
          </radialGradient>
          <linearGradient id="ring-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#22d3ee" />
            <stop offset="100%" stopColor="#9d8cff" />
          </linearGradient>
        </defs>

        <circle cx={c} cy={c} r={c * 0.9} fill="url(#core-glow)" />

        {/* outer dashed ring — slow spin */}
        <g className="anim-spin-slow" style={{ transformOrigin: "center" }}>
          <circle cx={c} cy={c} r={c * 0.86} fill="none" stroke="rgba(90,200,255,0.25)" strokeWidth={1} strokeDasharray="2 8" />
          <circle cx={c} cy={c} r={c * 0.78} fill="none" stroke="url(#ring-grad)" strokeWidth={2} strokeDasharray="60 18 12 18" opacity={0.8} />
        </g>

        {/* mid ring — reverse spin, with node markers (neural motif) */}
        <g className="anim-spin-rev" style={{ transformOrigin: "center" }}>
          <circle cx={c} cy={c} r={c * 0.64} fill="none" stroke="rgba(157,140,255,0.4)" strokeWidth={1} strokeDasharray="1 6" />
          {orbit.map((_, i) => {
            const a = (i / orbit.length) * Math.PI * 2;
            return <circle key={i} cx={c + Math.cos(a) * c * 0.64} cy={c + Math.sin(a) * c * 0.64} r={3} fill="#9d8cff" />;
          })}
        </g>

        {/* aperture ticks (microscope motif) */}
        <g className="anim-spin-slow" style={{ transformOrigin: "center" }}>
          {Array.from({ length: 60 }).map((_, i) => {
            const a = (i / 60) * Math.PI * 2;
            const long = i % 5 === 0;
            return (
              <line
                key={i}
                x1={c + Math.cos(a) * c * 0.5}
                y1={c + Math.sin(a) * c * 0.5}
                x2={c + Math.cos(a) * c * (long ? 0.44 : 0.47)}
                y2={c + Math.sin(a) * c * (long ? 0.44 : 0.47)}
                stroke="rgba(120,200,255,0.35)"
                strokeWidth={long ? 1.5 : 1}
              />
            );
          })}
        </g>

        {/* central skin cross-section (anatomy motif) */}
        <g transform={`translate(${c}, ${c})`}>
          <circle r={c * 0.34} fill="rgba(8,14,28,0.7)" stroke="rgba(34,211,238,0.5)" strokeWidth={1.5} />
          {[0.34, 0.26, 0.18, 0.1].map((rr, i) => (
            <circle
              key={i}
              r={c * rr}
              fill="none"
              stroke={["#22d3ee", "#4f8cff", "#9d8cff", "#34e0a1"][i]}
              strokeWidth={1}
              opacity={0.35 + i * 0.15}
              strokeDasharray={i % 2 ? "3 5" : undefined}
            />
          ))}
          {/* a lesion-like nucleus that breathes */}
          <circle r={c * 0.05} fill="#22d3ee" className="anim-breathe" style={{ filter: "blur(1px)" }} />
        </g>
      </svg>

      {/* HUD readouts pinned around the core */}
      <Readout className="left-0 top-8" label="SCAN" value="ACTIVE" tone="#34e0a1" />
      <Readout className="right-0 top-16" label="CLASSES" value="21" tone="#22d3ee" />
      <Readout className="bottom-16 left-2" label="GATE" value="0.99" tone="#9d8cff" />
      <Readout className="bottom-8 right-4" label="TOP-3" value="0.92" tone="#fbbf24" />
    </div>
  );
}

function Readout({ className, label, value, tone }: { className: string; label: string; value: string; tone: string }) {
  return (
    <div className={`absolute ${className} anim-flicker`}>
      <div className="mono text-[9px] tracking-widest text-mute">{label}</div>
      <div className="mono text-sm font-semibold" style={{ color: tone }}>
        {value}
      </div>
    </div>
  );
}
