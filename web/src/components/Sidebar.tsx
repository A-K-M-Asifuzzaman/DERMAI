import { NavLink } from "react-router-dom";
import type { HealthResponse } from "../types";

const NAV = [
  { to: "/", label: "Overview", icon: "○", end: true },
  { to: "/architecture", label: "Architecture", icon: "◇" },
  { to: "/models", label: "Models", icon: "◈" },
  { to: "/dataset", label: "Dataset", icon: "▤" },
  { to: "/forensics", label: "Forensics", icon: "△" },
  { to: "/metrics", label: "Metrics", icon: "▧" },
  { to: "/analyze", label: "Analyzer", icon: "✦" },
];

export function Sidebar({ svc, open, onClose }: { svc: HealthResponse | null; open: boolean; onClose: () => void }) {
  const dot = svc?.status === "ok" ? "#0f7d5f" : svc ? "#b06a1c" : "#bd3b30";
  const statusText = svc?.status === "ok" ? "online" : svc ? "degraded" : "offline";

  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/20 lg:hidden" onClick={onClose} />}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-[color:var(--surface)] transition-transform lg:translate-x-0 ${open ? "translate-x-0" : "-translate-x-full"}`}
      >
        <div className="px-6 py-6">
          <div className="display text-xl font-semibold tracking-tight text-ink">DermAI</div>
          <div className="mt-0.5 text-[11px] font-medium uppercase tracking-[0.12em] text-mute">Skin Intelligence Lab</div>
        </div>

        <nav className="flex-1 space-y-0.5 px-3">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} onClick={onClose} className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              <span className="w-4 text-center text-[13px] opacity-70">{n.icon}</span>
              <span>{n.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-line px-6 py-5">
          <div className="flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: dot }} />
            <span className="text-[11px] font-medium uppercase tracking-wide text-dim">API {statusText}</span>
          </div>
          {svc?.status === "ok" && (
            <div className="mono mt-1.5 text-[10px] leading-relaxed text-mute">
              cascade · retriever · {svc.llm === "configured" ? "gpt-5" : "no llm"}
            </div>
          )}
          <div className="mt-3 text-[10px] leading-relaxed text-mute">research demo · not a medical device</div>
        </div>
      </aside>
    </>
  );
}
