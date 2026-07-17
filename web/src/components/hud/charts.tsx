import { useState } from "react";
import { useInView } from "../../lib/hooks";
import { TONE } from "./primitives";

/**
 * Row-normalised confusion-matrix heatmap. Sequential blue ramp (magnitude → one
 * hue light-to-dark, never a rainbow). Hovering a cell reads out true/pred/share.
 */
export function ConfusionHeatmap({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null);
  const n = labels.length;
  const cell = 26;
  const pad = 92;

  const color = (v: number) => {
    if (v <= 0) return "rgba(120,150,200,0.04)";
    // light→dark blue by magnitude
    const t = Math.min(v, 1);
    const l = 82 - t * 52;
    return `hsl(197 85% ${l}% / ${0.25 + t * 0.75})`;
  };

  return (
    <div className="overflow-x-auto">
      <svg width={pad + n * cell + 8} height={pad + n * cell + 8} className="mono">
        {/* y labels */}
        {labels.map((l, i) => (
          <text key={"y" + i} x={pad - 6} y={pad + i * cell + cell / 2 + 3} textAnchor="end" fontSize={9} fill={hover?.i === i ? "#22d3ee" : "var(--text-mute)"}>{l}</text>
        ))}
        {/* x labels (rotated) */}
        {labels.map((l, j) => (
          <text key={"x" + j} x={pad + j * cell + cell / 2} y={pad - 6} fontSize={9} fill={hover?.j === j ? "#22d3ee" : "var(--text-mute)"} transform={`rotate(-55 ${pad + j * cell + cell / 2} ${pad - 6})`}>{l}</text>
        ))}
        {matrix.map((row, i) =>
          row.map((v, j) => (
            <rect
              key={`${i}-${j}`}
              x={pad + j * cell} y={pad + i * cell} width={cell - 2} height={cell - 2} rx={2}
              fill={color(v)}
              stroke={i === j ? "rgba(34,211,238,0.5)" : hover?.i === i && hover?.j === j ? "#fff" : "transparent"}
              strokeWidth={i === j ? 1 : 1}
              onMouseEnter={() => setHover({ i, j })}
              onMouseLeave={() => setHover(null)}
            />
          )),
        )}
        <text x={pad} y={pad + n * cell + 6} fontSize={9} fill="var(--text-mute)"></text>
      </svg>
      <div className="mt-2 flex items-center justify-between">
        <div className="mono text-[11px] text-mute">
          {hover ? (
            <span>true <span className="text-cyan">{labels[hover.i]}</span> → pred <span className="text-cyan">{labels[hover.j]}</span> · <span className="text-white">{(matrix[hover.i][hover.j] * 100).toFixed(0)}%</span></span>
          ) : (
            <span>diagonal = recall · off-diagonal = confusion · hover a cell</span>
          )}
        </div>
        <div className="flex items-center gap-1 mono text-[10px] text-mute">
          0
          <span className="h-2 w-24 rounded" style={{ background: "linear-gradient(90deg, hsl(197 85% 82% / 0.25), hsl(197 85% 30%))" }} />
          1
        </div>
      </div>
    </div>
  );
}

/** Radar / spider chart — per-class recall across all classes at once. */
export function Radar({ data, size = 340 }: { data: { name: string; recall: number }[]; size?: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const c = size / 2;
  const R = c - 54;
  const n = data.length;
  const angle = (i: number) => (i / n) * Math.PI * 2 - Math.PI / 2;
  const pt = (i: number, r: number) => [c + Math.cos(angle(i)) * R * r, c + Math.sin(angle(i)) * R * r] as const;
  const poly = data.map((d, i) => pt(i, inView ? d.recall : 0).join(",")).join(" ");

  return (
    <div ref={ref} className="flex justify-center">
      <svg width={size} height={size}>
        {[0.25, 0.5, 0.75, 1].map((g) => (
          <polygon key={g} points={data.map((_, i) => pt(i, g).join(",")).join(" ")} fill="none" stroke="rgba(120,150,200,0.12)" />
        ))}
        {data.map((_, i) => <line key={i} x1={c} y1={c} x2={pt(i, 1)[0]} y2={pt(i, 1)[1]} stroke="rgba(120,150,200,0.1)" />)}
        <polygon points={poly} fill="rgba(34,211,238,0.18)" stroke="#22d3ee" strokeWidth={2} style={{ transition: "all 1s cubic-bezier(0.16,1,0.3,1)", filter: "drop-shadow(0 0 6px #22d3ee66)" }} />
        {data.map((d, i) => {
          const [x, y] = pt(i, 1.14);
          return <text key={i} x={x} y={y} textAnchor="middle" dominantBaseline="middle" fontSize={7.5} className="mono" fill="var(--text-mute)">{d.name.length > 10 ? d.name.slice(0, 9) + "…" : d.name}</text>;
        })}
      </svg>
    </div>
  );
}

/** Parameter-count vs accuracy scatter — the scaling story. */
export function ScalingScatter({ points, width = 520, height = 260 }: { points: { name: string; params: number; acc: number; tone: string }[]; width?: number; height?: number }) {
  const { ref, inView } = useInView<HTMLDivElement>();
  const padL = 44, padB = 34, padT = 12, padR = 12;
  const xs = points.map((p) => p.params);
  const minX = Math.min(...xs) * 0.6, maxX = Math.max(...xs) * 1.3;
  const minY = 0.68, maxY = 1.0;
  const px = (v: number) => padL + ((Math.log10(v) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * (width - padL - padR);
  const py = (v: number) => height - padB - ((v - minY) / (maxY - minY)) * (height - padT - padB);

  return (
    <div ref={ref}>
      <svg width={width} height={height} className="mono">
        {[0.7, 0.8, 0.9, 1.0].map((g) => (
          <g key={g}>
            <line x1={padL} x2={width - padR} y1={py(g)} y2={py(g)} stroke="rgba(120,150,200,0.1)" />
            <text x={padL - 6} y={py(g) + 3} textAnchor="end" fontSize={9} fill="var(--text-mute)">{g.toFixed(2)}</text>
          </g>
        ))}
        {[5, 28, 151].map((g) => (
          <text key={g} x={px(g)} y={height - padB + 14} textAnchor="middle" fontSize={9} fill="var(--text-mute)">{g}M</text>
        ))}
        <text x={(width) / 2} y={height - 2} textAnchor="middle" fontSize={9} fill="var(--text-mute)">parameters (log)</text>
        {points.map((p, i) => (
          <g key={p.name} style={{ opacity: inView ? 1 : 0, transition: `opacity 0.5s ${i * 120}ms` }}>
            <circle cx={px(p.params)} cy={py(p.acc)} r={6} fill={TONE[p.tone]} style={{ filter: `drop-shadow(0 0 6px ${TONE[p.tone]})` }} />
            <text x={px(p.params)} y={py(p.acc) - 12} textAnchor="middle" fontSize={9} fill="var(--text-dim)">{p.name}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}
