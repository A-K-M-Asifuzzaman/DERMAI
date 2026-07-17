import { useEffect, useState } from "react";
import { Routes, Route, useLocation } from "react-router-dom";
import { health } from "./api";
import type { HealthResponse } from "./types";
import { NeuralBackground } from "./components/hud/NeuralBackground";
import { Sidebar } from "./components/Sidebar";
import { Overview } from "./pages/Overview";
import { Architecture } from "./pages/Architecture";
import { Models } from "./pages/Models";
import { ModelDetail } from "./pages/ModelDetail";
import { Dataset } from "./pages/Dataset";
import { Forensics } from "./pages/Forensics";
import { Metrics } from "./pages/Metrics";
import { Analyze } from "./pages/Analyze";

export default function App() {
  const [svc, setSvc] = useState<HealthResponse | null>(null);
  const [navOpen, setNavOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    const poll = () => health().then(setSvc).catch(() => setSvc(null));
    poll();
    const id = setInterval(poll, 15000); // live status
    return () => clearInterval(id);
  }, []);

  // Scroll main content to top on route change.
  useEffect(() => {
    document.getElementById("main-scroll")?.scrollTo(0, 0);
  }, [location.pathname]);

  return (
    <div className="min-h-screen">
      <NeuralBackground />
      <div className="pointer-events-none fixed inset-0 grid-texture" aria-hidden />

      <Sidebar svc={svc} open={navOpen} onClose={() => setNavOpen(false)} />

      {/* mobile top bar */}
      <button
        onClick={() => setNavOpen(true)}
        className="fixed left-4 top-4 z-20 rounded-lg border border-line bg-[color:var(--panel)] px-3 py-2 text-cyan lg:hidden"
        aria-label="Open navigation"
      >
        ☰
      </button>

      <main id="main-scroll" className="relative z-10 h-screen overflow-y-auto lg:ml-64">
        <div key={location.pathname} className="route-enter mx-auto max-w-6xl px-6 py-10 lg:px-10">
          <Routes location={location}>
            <Route path="/" element={<Overview svc={svc} />} />
            <Route path="/architecture" element={<Architecture />} />
            <Route path="/models" element={<Models />} />
            <Route path="/models/:id" element={<ModelDetail />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/forensics" element={<Forensics />} />
            <Route path="/metrics" element={<Metrics />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="*" element={<Overview svc={svc} />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}
