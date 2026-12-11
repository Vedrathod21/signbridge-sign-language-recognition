import React from "react";
import type { HandLandmarks } from "../types.ts";

const CHAINS: number[][] = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16],
  [0, 17, 18, 19, 20],
];

const TIPS = new Set([4, 8, 12, 16, 20]);

interface Props {
  landmarks: HandLandmarks | null;
  title?: string;
  normalized?: boolean;
  size?: number;
}

export const HandLandmarkSvg: React.FC<Props> = ({
  landmarks,
  title,
  normalized = false,
  size = 240,
}) => {
  if (!landmarks || landmarks.length !== 21) {
    return (
      <div
        className="flex items-center justify-center rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] text-xs text-[var(--cd-ink-muted)]"
        style={{ width: size, height: size }}
      >
        No landmarks
      </div>
    );
  }

  const validPts = landmarks.filter(
    (p) => Number.isFinite(p[0]) && Number.isFinite(p[1]),
  );

  let mapX = (x: number) => x * (size - 32) + 16;
  let mapY = (y: number) => y * (size - 32) + 16;

  if (normalized && validPts.length > 0) {
    const xs = validPts.map((p) => p[0]);
    const ys = validPts.map((p) => p[1]);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const span = Math.max(maxX - minX, maxY - minY, 0.25);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const scale = (size * 0.72) / span;
    mapX = (x: number) => size / 2 + (x - cx) * scale;
    mapY = (y: number) => size / 2 - (y - cy) * scale;
  }

  return (
    <div className="inline-flex flex-col items-center gap-2">
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className="rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface-alt)]"
        role="img"
        aria-label={title || "21-point hand landmark visualization"}
      >
        {CHAINS.map((chain, cIdx) =>
          chain.slice(0, -1).map((a, segIdx) => {
            const b = chain[segIdx + 1];
            const pa = landmarks[a];
            const pb = landmarks[b];
            if (
              !Number.isFinite(pa[0]) ||
              !Number.isFinite(pa[1]) ||
              !Number.isFinite(pb[0]) ||
              !Number.isFinite(pb[1])
            ) {
              return null;
            }
            return (
              <line
                key={`${cIdx}-${segIdx}`}
                x1={mapX(pa[0])}
                y1={mapY(pa[1])}
                x2={mapX(pb[0])}
                y2={mapY(pb[1])}
                stroke="var(--cd-blue)"
                strokeWidth={2.2}
                strokeLinecap="round"
                opacity={0.85}
              />
            );
          }),
        )}

        {landmarks.map((pt, idx) => {
          if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
            return null;
          }
          const isTip = TIPS.has(idx);
          const isWrist = idx === 0;
          return (
            <circle
              key={idx}
              cx={mapX(pt[0])}
              cy={mapY(pt[1])}
              r={isWrist ? 5 : isTip ? 4.2 : 3.2}
              fill={isWrist ? "var(--cd-ink)" : isTip ? "var(--cd-accent)" : "var(--cd-blue)"}
              stroke="var(--cd-surface)"
              strokeWidth={1.2}
            />
          );
        })}
      </svg>
      {title ? (
        <span className="font-mono-tabular text-xs text-[var(--cd-ink-muted)]">{title}</span>
      ) : null}
    </div>
  );
};
