import { NavLink } from "react-router-dom";
import type { HealthResponse } from "../types";

// Hospital-dashboard-style sidebar (per the reference). Each route is an icon + label.
const NAV = [
  { to: "/", label: "Overview", icon: "◉", end: true },
  { to: "/architecture", label: "Architecture", icon: "⧉" },
  { to: "/models", label: "Models", icon: "◈" },
  { to: "/dataset", label: "Dataset", icon: "▤" },
  { to: "/forensics", label: "Forensics", icon: "⚠" },
  { to: "/metrics", label: "Metrics", icon: "◫" },
  { to: "/analyze", label: "Analyzer", icon: "⊹" },
];

export function Sidebar({ svc, open, onClose }: { svc: HealthResponse | null; open: boolean; onClose: () => void }) {
  const statusColor = svc?.status === "ok" ? "#34e0a1" : svc ? "#fbbf24" : "#ff5d7a";
  const statusText = svc?.status === "ok" ? "online" : svc ? "degraded" : "offline";

  return (
    <>
      {/* mobile backdrop */}
      {open && <div className="fixed inset-0 z-30 bg-black/60 lg:hidden" onClick={onClose} />}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-[color:var(--sidebar)] transition-transform lg:translate-x-0 ${open ? "translate-x-0" : "-translate-x-full"}`}
      >
        <div className="flex items-center gap-2.5 px-6 py-5">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg text-cyan" style={{ border: "1px solid var(--line-bright)", boxShadow: "0 0 14px rgba(34,211,238,0.35)" }}>⬡</span>
          <div>
            <div className="display text-sm font-bold tracking-widest text-white">DERMAI</div>
            <div className="mono text-[9px] uppercase tracking-wider text-mute">skin intelligence lab</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-2">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.end}
              onClick={onClose}
              className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}
            >
              <span className="w-5 text-center text-base">{n.icon}</span>
              <span>{n.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-line px-6 py-4">
          <div className="flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: statusColor, boxShadow: `0 0 8px ${statusColor}` }} />
            <span className="mono text-[10px] uppercase tracking-wider text-dim">api {statusText}</span>
          </div>
          {svc?.status === "ok" && (
            <div className="mono mt-2 text-[9px] leading-relaxed text-mute">
              cascade · retriever · {svc.llm === "configured" ? "gpt-5" : "no llm"}
            </div>
          )}
          <div className="mono mt-3 text-[9px] leading-relaxed text-mute">
            research demo · not a medical device
          </div>
        </div>
      </aside>
    </>
  );
}
