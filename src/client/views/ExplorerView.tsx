import React, { useEffect, useState } from "react";
import { HandLandmarkSvg } from "../components/HandLandmarkSvg.tsx";
import type { HandLandmarks } from "../types.ts";

interface StaticCatalogItem {
  name: string;
  curls: number[];
  landmarks: HandLandmarks;
  featureDim?: number;
}

interface DynamicCatalogItem {
  name: string;
  frames: HandLandmarks[];
}

export const ExplorerView: React.FC = () => {
  const [staticShapes, setStaticShapes] = useState<StaticCatalogItem[]>([]);
  const [binaryShapes, setBinaryShapes] = useState<StaticCatalogItem[]>([]);
  const [dynamicShapes, setDynamicShapes] = useState<DynamicCatalogItem[]>([]);
  const [tab, setTab] = useState<"static" | "binary" | "dynamic">("static");
  const [selectedName, setSelectedName] = useState<string>("HS_OPEN");
  const [frameIdx, setFrameIdx] = useState<number>(0);

  useEffect(() => {
    fetch("/api/gestures/catalog")
      .then((r) => r.json())
      .then((d) => {
        setStaticShapes(d.staticShapes ?? []);
        setBinaryShapes(d.binaryShapes ?? []);
        setDynamicShapes(d.dynamicShapes ?? []);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (tab !== "dynamic" || dynamicShapes.length === 0) return;
    const activeDyn = dynamicShapes.find((d) => d.name === selectedName) ?? dynamicShapes[0];
    if (!activeDyn) return;
    const timer = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % activeDyn.frames.length);
    }, 80);
    return () => clearInterval(timer);
  }, [tab, selectedName, dynamicShapes]);

  const activeStatic =
    tab === "static"
      ? staticShapes.find((s) => s.name === selectedName) ?? staticShapes[0]
      : binaryShapes.find((s) => s.name === selectedName) ?? binaryShapes[0];

  const activeDynamic = dynamicShapes.find((d) => d.name === selectedName) ?? dynamicShapes[0];

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Gesture Explorer</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Inspect kinematic synthetic placeholder handshapes (HS_*), 32-class binary curl lattice,
            and dynamic DTW trajectories (DYN_*).
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 rounded-lg bg-[var(--cd-surface-alt)] border border-[var(--cd-border)]">
          {(["static", "binary", "dynamic"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                setTab(t);
                setFrameIdx(0);
                if (t === "static" && staticShapes[0]) setSelectedName(staticShapes[0].name);
                if (t === "binary" && binaryShapes[0]) setSelectedName(binaryShapes[0].name);
                if (t === "dynamic" && dynamicShapes[0]) setSelectedName(dynamicShapes[0].name);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer ${
                tab === t
                  ? "bg-[var(--cd-surface)] text-[var(--cd-ink)]"
                  : "text-[var(--cd-ink-muted)] hover:text-[var(--cd-ink)]"
              }`}
            >
              {t === "static" ? "9 Base Shapes" : t === "binary" ? "32 Binary Lattice" : "4 Dynamic Trajectories"}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3 content-start">
          {tab !== "dynamic"
            ? (tab === "static" ? staticShapes : binaryShapes).map((item) => (
                <button
                  key={item.name}
                  type="button"
                  onClick={() => setSelectedName(item.name)}
                  className={`rounded-xl border p-3 text-left cursor-pointer transition-colors ${
                    activeStatic?.name === item.name
                      ? "border-[var(--cd-accent)] bg-[var(--cd-surface)]"
                      : "border-[var(--cd-border)] bg-[var(--cd-surface)] hover:border-[var(--cd-ink-muted)]"
                  }`}
                >
                  <div className="font-mono-tabular text-xs font-medium text-[var(--cd-ink)]">
                    {item.name}
                  </div>
                  <div className="mt-1 font-mono-tabular text-[11px] text-[var(--cd-ink-muted)]">
                    [{item.curls.join(", ")}]
                  </div>
                </button>
              ))
            : dynamicShapes.map((item) => (
                <button
                  key={item.name}
                  type="button"
                  onClick={() => {
                    setSelectedName(item.name);
                    setFrameIdx(0);
                  }}
                  className={`rounded-xl border p-3 text-left cursor-pointer transition-colors ${
                    activeDynamic?.name === item.name
                      ? "border-[var(--cd-accent)] bg-[var(--cd-surface)]"
                      : "border-[var(--cd-border)] bg-[var(--cd-surface)] hover:border-[var(--cd-ink-muted)]"
                  }`}
                >
                  <div className="font-mono-tabular text-xs font-medium text-[var(--cd-ink)]">
                    {item.name}
                  </div>
                  <div className="mt-1 font-mono-tabular text-[11px] text-[var(--cd-ink-muted)]">
                    {item.frames.length} frames
                  </div>
                </button>
              ))}
        </div>

        <div className="lg:col-span-5 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-6 flex flex-col items-center justify-center space-y-4">
          {tab !== "dynamic" && activeStatic ? (
            <>
              <HandLandmarkSvg landmarks={activeStatic.landmarks} title={activeStatic.name} size={260} />
              <div className="w-full border-t border-[var(--cd-border)] pt-4 space-y-2 text-xs">
                <div className="flex justify-between">
                  <span className="text-[var(--cd-ink-muted)]">Placeholder Label</span>
                  <span className="font-mono-tabular text-[var(--cd-ink)]">{activeStatic.name}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--cd-ink-muted)]">Finger Curls (T,I,M,R,P)</span>
                  <span className="font-mono-tabular text-[var(--cd-ink)]">
                    {activeStatic.curls.join(" · ")}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--cd-ink-muted)]">Feature Vector</span>
                  <span className="font-mono-tabular text-[var(--cd-ink)]">85-d normalized</span>
                </div>
              </div>
            </>
          ) : null}

          {tab === "dynamic" && activeDynamic ? (
            <>
              <HandLandmarkSvg
                landmarks={activeDynamic.frames[frameIdx % activeDynamic.frames.length]}
                title={`${activeDynamic.name} (Frame ${frameIdx + 1}/${activeDynamic.frames.length})`}
                size={260}
              />
              <p className="text-xs text-[var(--cd-ink-muted)] text-center">
                Dynamic sequences normalize wrist displacement relative to hand scale plus 5 curl
                proxies and match via Sakoe-Chiba banded DTW.
              </p>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
};
