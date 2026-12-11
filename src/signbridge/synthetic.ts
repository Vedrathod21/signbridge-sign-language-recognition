/** Synthetic hand generator (kinematic model in MediaPipe 21-point layout).
 * IMPORTANT: handshape/gesture labels here (HS_*, DYN_*) are GENERIC PLACEHOLDERS used to
 * test software. They are not ISL signs and must never be presented as such.
 */
import type { HandLandmarks, Point3 } from "./landmarks.ts";

export class SeededRng {
  private state: number;
  private spare: number | null = null;

  constructor(seed = 0) {
    this.state = (seed >>> 0) || 1;
  }

  next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  uniform(low: number, high: number): number {
    return low + (high - low) * this.next();
  }

  normal(mean = 0, std = 1): number {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return mean + std * v;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = this.next();
    while (v === 0) v = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    this.spare = mag * Math.sin(2.0 * Math.PI * v);
    return mean + std * (mag * Math.cos(2.0 * Math.PI * v));
  }

  int(low: number, highExclusive: number): number {
    return Math.floor(this.uniform(low, highExclusive));
  }

  choice<T>(items: readonly T[], k: number): T[] {
    const copy = [...items];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = this.int(0, i + 1);
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy.slice(0, k);
  }
}

export const HANDSHAPES: Record<string, [number, number, number, number, number]> = {
  HS_FIST: [1, 1, 1, 1, 1],
  HS_OPEN: [0, 0, 0, 0, 0],
  HS_POINT: [1, 0, 1, 1, 1],
  HS_PEACE: [1, 0, 0, 1, 1],
  HS_THUMBS: [0, 1, 1, 1, 1],
  HS_PINKY: [1, 1, 1, 1, 0],
  HS_THREE: [0, 0, 0, 0, 1],
  HS_CALL: [0, 1, 1, 1, 0],
  HS_CLAW: [0.4, 0.5, 0.5, 0.5, 0.5],
};

export const DYNAMIC = ["DYN_WAVE", "DYN_CIRCLE", "DYN_SWIPE", "DYN_HOLD"] as const;

const MCP: Record<string, Point3> = {
  index: [-0.28, 0.95, 0.0],
  middle: [-0.02, 1.0, 0.0],
  ring: [0.22, 0.95, 0.0],
  pinky: [0.42, 0.82, 0.0],
};
const SPLAY: Record<string, number> = { index: -0.1, middle: -0.02, ring: 0.06, pinky: 0.16 };
const LENS: Record<string, [number, number, number]> = {
  index: [0.42, 0.26, 0.22],
  middle: [0.46, 0.29, 0.23],
  ring: [0.42, 0.27, 0.22],
  pinky: [0.34, 0.2, 0.19],
};
const BENDS = [65, 75, 45].map((d) => (d * Math.PI) / 180);
const FIRST: Record<string, number> = { index: 5, middle: 9, ring: 13, pinky: 17 };

function clip(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function handModel(curls: readonly number[]): HandLandmarks {
  const pts: HandLandmarks = Array.from({ length: 21 }, () => [0, 0, 0]);
  const fingerOrder = ["index", "middle", "ring", "pinky"] as const;
  for (let fi = 0; fi < fingerOrder.length; fi++) {
    const name = fingerOrder[fi];
    const i0 = FIRST[name];
    let pos: Point3 = [...MCP[name]];
    let th = 0.0;
    const sp = SPLAY[name];
    pts[i0] = [...pos];
    for (let k = 0; k < 3; k++) {
      th += clip(curls[fi + 1], 0, 1.2) * BENDS[k];
      const d: Point3 = [Math.sin(sp) * Math.cos(th), Math.cos(sp) * Math.cos(th), Math.sin(th)];
      pos = [pos[0] + LENS[name][k] * d[0], pos[1] + LENS[name][k] * d[1], pos[2] + LENS[name][k] * d[2]];
      pts[i0 + 1 + k] = [...pos];
    }
  }
  let pos: Point3 = [-0.15, 0.15, 0.0];
  let phi = (120 * Math.PI) / 180;
  pts[1] = [...pos];
  const thumbLens = [0.3, 0.3, 0.25];
  const thumbBends = [25, 35, 35].map((d) => (d * Math.PI) / 180);
  for (let k = 0; k < 3; k++) {
    const c0 = clip(curls[0], 0, 1.2);
    phi -= c0 * thumbBends[k];
    pos = [
      pos[0] + thumbLens[k] * Math.cos(phi),
      pos[1] + thumbLens[k] * Math.sin(phi),
      pos[2] + thumbLens[k] * (0.15 * c0),
    ];
    pts[2 + k] = [...pos];
  }
  return pts;
}

function rotatePoint(p: Point3, ax: number, ay: number, az: number): Point3 {
  const [x0, y0, z0] = p;
  const cx = Math.cos(ax), sx = Math.sin(ax);
  const cy = Math.cos(ay), sy = Math.sin(ay);
  const cz = Math.cos(az), sz = Math.sin(az);
  // Rx
  const y1 = cx * y0 - sx * z0;
  const z1 = sx * y0 + cx * z0;
  const x1 = x0;
  // Ry
  const x2 = cy * x1 + sy * z1;
  const z2 = -sy * x1 + cy * z1;
  const y2 = y1;
  // Rz
  return [cz * x2 - sz * y2, sz * x2 + cz * y2, z2];
}

export interface SignerProfile {
  signerId: string;
  scale: number;
  rotZ: number;
  tilt: [number, number];
  curlBias: [number, number, number, number, number];
  curlNoise: number;
  jitter: number;
  amp: number;
}

export function makeSigner(rng: SeededRng, signerId: string, jitterScale = 1.0): SignerProfile {
  const deg = (d: number) => (d * Math.PI) / 180;
  return {
    signerId,
    scale: rng.uniform(0.1, 0.2),
    rotZ: deg(rng.uniform(-25, 25)),
    tilt: [deg(rng.uniform(-14, 14)), deg(rng.uniform(-14, 14))],
    curlBias: [rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.05)],
    curlNoise: rng.uniform(0.04, 0.1),
    jitter: 0.008 * jitterScale,
    amp: rng.uniform(0.8, 1.2),
  };
}

export function renderHand(
  curls: readonly number[],
  prof: SignerProfile,
  rng: SeededRng,
  pos: [number, number] = [0.5, 0.6],
): HandLandmarks {
  const c = curls.map((v, i) => clip(v + prof.curlBias[i] + rng.normal(0, prof.curlNoise), 0, 1.15));
  const model = handModel(c);
  return model.map((pt) => {
    const r = rotatePoint(pt, prof.tilt[0], prof.tilt[1], prof.rotZ);
    return [
      pos[0] + prof.scale * r[0] + rng.normal(0, prof.jitter),
      pos[1] + prof.scale * r[1] + rng.normal(0, prof.jitter),
      prof.scale * r[2] + rng.normal(0, prof.jitter),
    ];
  });
}

export function binaryHandshapes(): Record<string, [number, number, number, number, number]> {
  const out: Record<string, [number, number, number, number, number]> = {};
  for (let mask = 0; mask < 32; mask++) {
    const bits: [number, number, number, number, number] = [
      (mask >> 4) & 1,
      (mask >> 3) & 1,
      (mask >> 2) & 1,
      (mask >> 1) & 1,
      mask & 1,
    ];
    out["B" + bits.join("")] = bits;
  }
  return out;
}

export function staticDataset(
  nSigners = 12,
  perClass = 20,
  seed = 0,
  jitterScale = 1.0,
  handshapes: Record<string, readonly number[]> = HANDSHAPES,
): { landmarks: HandLandmarks[]; labels: string[]; signers: string[] } {
  const rng = new SeededRng(seed);
  const landmarks: HandLandmarks[] = [];
  const labels: string[] = [];
  const signers: string[] = [];
  const entries = Object.entries(handshapes);
  for (let s = 0; s < nSigners; s++) {
    const prof = makeSigner(rng, `S${String(s).padStart(2, "0")}`, jitterScale);
    for (const [label, curls] of entries) {
      for (let k = 0; k < perClass; k++) {
        const pos: [number, number] = [rng.uniform(0.3, 0.7), rng.uniform(0.4, 0.8)];
        landmarks.push(renderHand(curls, prof, rng, pos));
        labels.push(label);
        signers.push(prof.signerId);
      }
    }
  }
  return { landmarks, labels, signers };
}

function trajectory(kind: string, u: number[], amp: number): [number, number][] {
  if (kind === "DYN_WAVE") {
    return u.map((t) => [amp * Math.sin(4 * Math.PI * t), 0.1 * amp * t]);
  }
  if (kind === "DYN_CIRCLE") {
    return u.map((t) => [amp * (Math.cos(2 * Math.PI * t) - 1), amp * Math.sin(2 * Math.PI * t)]);
  }
  if (kind === "DYN_SWIPE") {
    return u.map((t) => [0, 2 * amp * t]);
  }
  return u.map(() => [0, 0]);
}

export function dynamicDataset(
  nSigners = 10,
  perClass = 10,
  seed = 0,
  jitterScale = 1.0,
): { sequences: HandLandmarks[][]; labels: string[]; signers: string[] } {
  const rng = new SeededRng(seed);
  const sequences: HandLandmarks[][] = [];
  const labels: string[] = [];
  const signers: string[] = [];
  for (let s = 0; s < nSigners; s++) {
    const prof = makeSigner(rng, `D${String(s).padStart(2, "0")}`, jitterScale);
    for (const kind of DYNAMIC) {
      for (let k = 0; k < perClass; k++) {
        const T = rng.int(24, 41);
        const warp = rng.uniform(0.8, 1.25);
        const u = Array.from({ length: T }, (_, i) => Math.pow(i / (T - 1), warp));
        const traj = trajectory(kind, u, prof.amp).map(([x, y]) => [x * prof.scale * 2.5, y * prof.scale * 2.5]);
        const p0x = rng.uniform(0.35, 0.65);
        const p0y = rng.uniform(0.4, 0.7);
        const frames = traj.map(([dx, dy]) =>
          renderHand(HANDSHAPES.HS_OPEN, prof, rng, [clip(p0x + dx, 0, 1), clip(p0y + dy, 0, 1)]),
        );
        sequences.push(frames);
        labels.push(kind);
        signers.push(prof.signerId);
      }
    }
  }
  return { sequences, labels, signers };
}
