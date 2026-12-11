/** Non-manual and two-hand features: face (MediaPipe 478-pt), upper-body pose (33-pt), and two-hand fusion.
 * Synthetic generators below are test fixtures only, not linguistic models of ISL grammar.
 */
import { FEATURE_DIM, handFeatures, validateLandmarks } from "./landmarks.ts";
import type { HandLandmarks, Point3 } from "./landmarks.ts";
import { SeededRng } from "./synthetic.ts";

export const F_IOD = [33, 263] as const;
export const F_LIP = [13, 14] as const;
export const F_MOUTH = [61, 291] as const;
export const F_LTOP = 159;
export const F_LBOT = 145;
export const F_RTOP = 386;
export const F_RBOT = 374;
export const F_LBROW = 105;
export const F_RBROW = 334;

export const P_NOSE = 0;
export const P_LSH = 11;
export const P_RSH = 12;
export const P_LEL = 13;
export const P_REL = 14;
export const P_LWR = 15;
export const P_RWR = 16;

export const FACE_DIM = 7;
export const POSE_DIM = 8;
export const TWO_HAND_DIM = 2 * FEATURE_DIM + 2 + 4;

function dist2(a: Point3, b: Point3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function norm3(a: Point3, b: Point3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function faceFeatures(face: Point3[]): number[] {
  const need = [...F_IOD, ...F_LIP, ...F_MOUTH, F_LTOP, F_LBOT, F_RTOP, F_RBOT, F_LBROW, F_RBROW];
  if (!Array.isArray(face) || face.length < 478) {
    throw new Error("face mesh invalid or missing required landmarks");
  }
  for (const idx of need) {
    const pt = face[idx];
    if (!Array.isArray(pt) || pt.length < 2 || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error("face mesh invalid or missing required landmarks");
    }
  }
  const iod = dist2(face[F_IOD[1]], face[F_IOD[0]]);
  if (iod < 1e-6) {
    throw new Error("degenerate face");
  }
  const d = (a: number, b: number) => dist2(face[a], face[b]) / iod;
  const roll = Math.atan2(face[F_IOD[1]][1] - face[F_IOD[0]][1], face[F_IOD[1]][0] - face[F_IOD[0]][0]);
  return [
    d(F_LIP[0], F_LIP[1]),
    d(F_MOUTH[0], F_MOUTH[1]),
    d(F_LBROW, F_LTOP),
    d(F_RBROW, F_RTOP),
    d(F_LTOP, F_LBOT),
    d(F_RTOP, F_RBOT),
    roll,
  ];
}

export function poseFeatures(pose: Point3[]): number[] {
  const need = [P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR];
  if (!Array.isArray(pose) || pose.length < 33) {
    throw new Error("pose invalid or missing required landmarks");
  }
  for (const idx of need) {
    const pt = pose[idx];
    if (!Array.isArray(pt) || pt.length < 2 || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error("pose invalid or missing required landmarks");
    }
  }
  const cx = (pose[P_LSH][0] + pose[P_RSH][0]) / 2;
  const cy = (pose[P_LSH][1] + pose[P_RSH][1]) / 2;
  const w = dist2(pose[P_LSH], pose[P_RSH]);
  if (w < 1e-6) {
    throw new Error("degenerate shoulders");
  }
  const ang = (a: number, b: number, c: number) => {
    const v1x = pose[a][0] - pose[b][0];
    const v1y = pose[a][1] - pose[b][1];
    const v2x = pose[c][0] - pose[b][0];
    const v2y = pose[c][1] - pose[b][1];
    const den = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-12;
    return Math.acos(Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / den)));
  };
  const lwX = (pose[P_LWR][0] - cx) / w;
  const lwY = (pose[P_LWR][1] - cy) / w;
  const rwX = (pose[P_RWR][0] - cx) / w;
  const rwY = (pose[P_RWR][1] - cy) / w;
  return [
    lwX,
    lwY,
    rwX,
    rwY,
    ang(P_LSH, P_LEL, P_LWR),
    ang(P_RSH, P_REL, P_RWR),
    (pose[P_LWR][1] - pose[P_NOSE][1]) / w,
    (pose[P_RWR][1] - pose[P_NOSE][1]) / w,
  ];
}

export function twoHandFeatures(left: HandLandmarks | null = null, right: HandLandmarks | null = null): number[] {
  const out = new Array(TWO_HAND_DIM).fill(0);
  const presL = left !== null ? 1 : 0;
  const presR = right !== null ? 1 : 0;
  if (left !== null) {
    const fl = handFeatures(left);
    for (let i = 0; i < FEATURE_DIM; i++) out[i] = fl[i];
  }
  if (right !== null) {
    const fr = handFeatures(right);
    for (let i = 0; i < FEATURE_DIM; i++) out[FEATURE_DIM + i] = fr[i];
  }
  out[2 * FEATURE_DIM] = presL;
  out[2 * FEATURE_DIM + 1] = presR;
  if (left !== null && right !== null) {
    const l = validateLandmarks(left);
    const r = validateLandmarks(right);
    const s = Math.max((norm3(l[9], l[0]) + norm3(r[9], r[0])) / 2, 1e-6);
    const vx = (r[0][0] - l[0][0]) / s;
    const vy = (r[0][1] - l[0][1]) / s;
    const vz = (r[0][2] - l[0][2]) / s;
    out[TWO_HAND_DIM - 4] = vx;
    out[TWO_HAND_DIM - 3] = vy;
    out[TWO_HAND_DIM - 2] = vz;
    out[TWO_HAND_DIM - 1] = Math.hypot(vx, vy, vz);
  }
  return out;
}

export function multimodalFuse(opts: {
  left?: HandLandmarks | null;
  right?: HandLandmarks | null;
  face?: Point3[] | null;
  pose?: Point3[] | null;
  handConfidence?: number;
}): { vector: number[]; modalitiesActive: string[] } {
  const handWeight = Math.max(0, Math.min(1, opts.handConfidence ?? 1));
  const twoHand = twoHandFeatures(opts.left ?? null, opts.right ?? null).map((v) => v * handWeight);
  const modalitiesActive: string[] = [];
  if (opts.left) modalitiesActive.push("left_hand");
  if (opts.right) modalitiesActive.push("right_hand");

  let faceVec = new Array(FACE_DIM).fill(0);
  if (opts.face) {
    try {
      faceVec = faceFeatures(opts.face);
      modalitiesActive.push("face");
    } catch {
      // Keep zeroed when face landmarks are degraded
    }
  }
  let poseVec = new Array(POSE_DIM).fill(0);
  if (opts.pose) {
    try {
      poseVec = poseFeatures(opts.pose);
      modalitiesActive.push("pose");
    } catch {
      // Keep zeroed when pose landmarks are degraded
    }
  }
  return {
    vector: [...twoHand, ...faceVec, ...poseVec],
    modalitiesActive,
  };
}

export const EXPRESSIONS: Record<string, [number, number, number, number]> = {
  neutral: [0.55, 0.28, 0.02, 0.95],
  question: [0.95, 0.4, 0.05, 0.95],
  negation: [0.3, 0.22, 0.02, 0.8],
  wh_open: [0.65, 0.34, 0.22, 0.9],
};

export function renderFace(
  expr: string,
  rng: SeededRng,
  roll = 0.0,
  center: [number, number] = [0.5, 0.35],
  size = 0.25,
): Point3[] {
  const base = EXPRESSIONS[expr] ?? EXPRESSIONS.neutral;
  const brow = base[0] * (1 + rng.normal(0, 0.06));
  const eye = base[1] * (1 + rng.normal(0, 0.06));
  const mo = base[2] * (1 + rng.normal(0, 0.06));
  const mw = base[3] * (1 + rng.normal(0, 0.06));
  const f: Point3[] = Array.from({ length: 478 }, () => [0, 0, 0]);
  const pts: Record<number, [number, number]> = {
    33: [-0.5, 0],
    263: [0.5, 0],
    [F_LTOP]: [-0.3, -eye / 2],
    [F_LBOT]: [-0.3, eye / 2],
    [F_RTOP]: [0.3, -eye / 2],
    [F_RBOT]: [0.3, eye / 2],
    [F_LBROW]: [-0.3, -eye / 2 - brow],
    [F_RBROW]: [0.3, -eye / 2 - brow],
    13: [0, 0.9 - mo / 2],
    14: [0, 0.9 + mo / 2],
    61: [-0.35 * mw, 0.9],
    291: [0.35 * mw, 0.9],
  };
  const c = Math.cos(roll);
  const s = Math.sin(roll);
  for (const [kStr, [x, y]] of Object.entries(pts)) {
    const k = Number(kStr);
    f[k] = [
      center[0] + size * (c * x - s * y) + rng.normal(0, 0.002),
      center[1] + size * (s * x + c * y) + rng.normal(0, 0.002),
      rng.normal(0, 0.002),
    ];
  }
  return f;
}

export function renderPose(wristXy: [number, number], rng: SeededRng, side: "left" | "right" = "right"): Point3[] {
  const p: Point3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
  const shW = 0.3 * rng.uniform(0.9, 1.1);
  const cx = 0.5 + rng.normal(0, 0.02);
  p[P_NOSE] = [cx, 0.3, 0];
  p[P_LSH] = [cx - shW / 2, 0.5, 0];
  p[P_RSH] = [cx + shW / 2, 0.5, 0];
  p[P_LEL] = [cx - shW / 2, 0.68, 0];
  p[P_REL] = [cx + shW / 2, 0.68, 0];
  p[P_LWR] = [cx - shW / 2, 0.84, 0];
  p[P_RWR] = [cx + shW / 2, 0.84, 0];
  const [wi, ei, si] = side === "right" ? [P_RWR, P_REL, P_RSH] : [P_LWR, P_LEL, P_LSH];
  p[wi] = [wristXy[0], wristXy[1], 0];
  p[ei] = [(p[si][0] + p[wi][0]) / 2 + 0.03, (p[si][1] + p[wi][1]) / 2 + 0.05, 0];
  return p.map(([x, y, z]) =>
    x === 0 && y === 0 && z === 0 ? [0, 0, 0] : [x + rng.normal(0, 0.003), y + rng.normal(0, 0.003), z + rng.normal(0, 0.003)],
  );
}
