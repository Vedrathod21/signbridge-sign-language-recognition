/** Hand-landmark geometry (MediaPipe 21-point layout), quality checks, stabilization, and 85-d feature extraction. */

export type Point3 = [number, number, number];
export type HandLandmarks = Point3[];

export const N_LANDMARKS = 21;
export const FEATURE_DIM = 85;
export const TIPS: readonly number[] = [4, 8, 12, 16, 20];

export const FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"] as const;
export type FingerName = (typeof FINGER_ORDER)[number];

export const FINGERS: Record<FingerName, [number, number, number, number]> = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};

function norm3(v: Point3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function sub3(a: Point3, b: Point3): Point3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot3(a: Point3, b: Point3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function validateLandmarks(lm: unknown): HandLandmarks {
  if (!Array.isArray(lm) || lm.length !== N_LANDMARKS) {
    throw new Error(`expected landmarks of shape (21, 3), got length ${Array.isArray(lm) ? lm.length : typeof lm}`);
  }
  const out: HandLandmarks = new Array(N_LANDMARKS);
  for (let i = 0; i < N_LANDMARKS; i++) {
    const pt = lm[i];
    if (!Array.isArray(pt) || pt.length !== 3) {
      throw new Error(`expected landmarks of shape (21, 3), invalid point at index ${i}`);
    }
    const x = Number(pt[0]);
    const y = Number(pt[1]);
    const z = Number(pt[2]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new Error("landmarks contain NaN or inf");
    }
    out[i] = [x, y, z];
  }
  return out;
}

export function mirrorLeftToRight(lm: HandLandmarks): HandLandmarks {
  const arr = validateLandmarks(lm);
  return arr.map(([x, y, z]) => [1.0 - x, y, z]);
}

export function handScale(lm: HandLandmarks): number {
  const arr = validateLandmarks(lm);
  return norm3(sub3(arr[9], arr[0]));
}

export function normalizeHand(lm: HandLandmarks, align = true): HandLandmarks {
  const raw = validateLandmarks(lm);
  const w = raw[0];
  const p: HandLandmarks = raw.map(([x, y, z]) => [x - w[0], y - w[1], z - w[2]]);
  const s = norm3(p[9]);
  if (s < 1e-6) {
    throw new Error("degenerate hand: wrist and middle MCP coincide");
  }
  for (let i = 0; i < N_LANDMARKS; i++) {
    p[i] = [p[i][0] / s, p[i][1] / s, p[i][2] / s];
  }
  if (align) {
    const a = Math.atan2(p[9][0], p[9][1]);
    const c = Math.cos(a);
    const sn = Math.sin(a);
    for (let i = 0; i < N_LANDMARKS; i++) {
      const x = p[i][0];
      const y = p[i][1];
      p[i][0] = c * x - sn * y;
      p[i][1] = sn * x + c * y;
    }
  }
  return p;
}

function angle3(a: Point3, b: Point3, c: Point3): number {
  const v1 = sub3(a, b);
  const v2 = sub3(c, b);
  const d = norm3(v1) * norm3(v2);
  if (d < 1e-9) {
    return Math.PI;
  }
  const cos = Math.max(-1, Math.min(1, dot3(v1, v2) / d));
  return Math.acos(cos);
}

export function jointAngles(p: HandLandmarks): number[] {
  const out: number[] = [];
  for (const name of FINGER_ORDER) {
    const [a, b, c, d] = FINGERS[name];
    out.push(angle3(p[0], p[a], p[b]), angle3(p[a], p[b], p[c]), angle3(p[b], p[c], p[d]));
  }
  return out;
}

export function curlProxy(lm: HandLandmarks): number[] {
  const ang = jointAngles(normalizeHand(lm, false));
  const out: number[] = [];
  for (let f = 0; f < 5; f++) {
    const meanAng = (ang[f * 3] + ang[f * 3 + 1] + ang[f * 3 + 2]) / 3;
    out.push((Math.PI - meanAng) / Math.PI);
  }
  return out;
}

export function handFeatures(lm: HandLandmarks, align = true): number[] {
  const p = normalizeHand(lm, align);
  const out: number[] = [];
  for (let i = 1; i < N_LANDMARKS; i++) {
    out.push(p[i][0], p[i][1], p[i][2]);
  }
  for (let i = 0; i < TIPS.length; i++) {
    for (let j = i + 1; j < TIPS.length; j++) {
      out.push(norm3(sub3(p[TIPS[i]], p[TIPS[j]])));
    }
  }
  out.push(...jointAngles(p));
  return out;
}

export interface LandmarkQualityReport {
  valid: boolean;
  issues: string[];
  scale: number;
  spanX: number;
  spanY: number;
  finiteRatio: number;
  estimatedJitter: number;
}

export function assessLandmarkQuality(
  lm: unknown,
  prevLm?: HandLandmarks | null,
): LandmarkQualityReport {
  const issues: string[] = [];
  if (!Array.isArray(lm) || lm.length !== N_LANDMARKS) {
    return {
      valid: false,
      issues: ["Expected 21 landmarks"],
      scale: 0,
      spanX: 0,
      spanY: 0,
      finiteRatio: 0,
      estimatedJitter: 0,
    };
  }
  let finitePts = 0;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  const pts: HandLandmarks = [];
  for (let i = 0; i < N_LANDMARKS; i++) {
    const p = lm[i];
    if (Array.isArray(p) && p.length === 3 && p.every((v) => Number.isFinite(Number(v)))) {
      finitePts++;
      const pt: Point3 = [Number(p[0]), Number(p[1]), Number(p[2])];
      pts.push(pt);
      if (pt[0] < minX) minX = pt[0];
      if (pt[0] > maxX) maxX = pt[0];
      if (pt[1] < minY) minY = pt[1];
      if (pt[1] > maxY) maxY = pt[1];
    } else {
      pts.push([NaN, NaN, NaN]);
    }
  }
  const finiteRatio = finitePts / N_LANDMARKS;
  if (finiteRatio < 1) {
    issues.push(`${N_LANDMARKS - finitePts} non-finite or dropped landmarks`);
  }
  const scale =
    finitePts === N_LANDMARKS ? norm3(sub3(pts[9], pts[0])) : 0;
  if (finitePts === N_LANDMARKS && scale < 1e-4) {
    issues.push("Degenerate hand scale (wrist and middle MCP coincide)");
  }
  const spanX = Number.isFinite(minX) ? maxX - minX : 0;
  const spanY = Number.isFinite(minY) ? maxY - minY : 0;
  if (finitePts === N_LANDMARKS && spanX < 0.01 && spanY < 0.01) {
    issues.push("Collapsed hand bounding box");
  }
  let estimatedJitter = 0;
  if (prevLm && finitePts === N_LANDMARKS) {
    let sum = 0;
    for (let i = 0; i < N_LANDMARKS; i++) {
      sum += norm3(sub3(pts[i], prevLm[i]));
    }
    estimatedJitter = sum / (N_LANDMARKS * Math.max(scale, 1e-6));
  }
  return {
    valid: issues.length === 0,
    issues,
    scale,
    spanX,
    spanY,
    finiteRatio,
    estimatedJitter,
  };
}

export function handPositionAndOrientation(lm: HandLandmarks): {
  wrist: Point3;
  palmCenter: Point3;
  inPlaneAngleDeg: number;
  handSize: number;
} {
  const arr = validateLandmarks(lm);
  const palmIndices = [0, 1, 5, 9, 13, 17];
  const palmCenter: Point3 = [0, 0, 0];
  for (const idx of palmIndices) {
    palmCenter[0] += arr[idx][0] / palmIndices.length;
    palmCenter[1] += arr[idx][1] / palmIndices.length;
    palmCenter[2] += arr[idx][2] / palmIndices.length;
  }
  const dx = arr[9][0] - arr[0][0];
  const dy = arr[9][1] - arr[0][1];
  const inPlaneAngleDeg = (Math.atan2(dx, dy) * 180) / Math.PI;
  return {
    wrist: [...arr[0]],
    palmCenter,
    inPlaneAngleDeg,
    handSize: norm3(sub3(arr[9], arr[0])),
  };
}

export class TemporalLandmarkStabilizer {
  alpha: number;
  private prev: HandLandmarks | null = null;

  constructor(alpha = 0.65) {
    this.alpha = alpha;
  }

  reset(): void {
    this.prev = null;
  }

  update(lm: HandLandmarks | null): HandLandmarks | null {
    if (lm === null) {
      this.prev = null;
      return null;
    }
    const cur = validateLandmarks(lm);
    if (!this.prev) {
      this.prev = cur.map(([x, y, z]) => [x, y, z]);
      return this.prev;
    }
    const a = this.alpha;
    const smoothed: HandLandmarks = cur.map((pt, i) => [
      a * pt[0] + (1 - a) * this.prev![i][0],
      a * pt[1] + (1 - a) * this.prev![i][1],
      a * pt[2] + (1 - a) * this.prev![i][2],
    ]);
    this.prev = smoothed;
    return smoothed;
  }
}
