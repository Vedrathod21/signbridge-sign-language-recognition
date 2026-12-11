/** Input validation, payload confinement, and sliding-window rate limiting safeguards. */
import type { NextFunction, Request, Response } from "express";
import { validateLandmarks, type HandLandmarks } from "./landmarks.ts";

export class SlidingWindowRateLimiter {
  private hits = new Map<string, number[]>();
  private windowMs: number;
  private maxRequests: number;

  constructor(maxRequests = 40, windowMs = 60_000) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
  }

  middleware = (req: Request, res: Response, next: NextFunction): void => {
    const key = req.ip || "local";
    const now = Date.now();
    const cutoff = now - this.windowMs;
    const recent = (this.hits.get(key) ?? []).filter((ts) => ts > cutoff);
    if (recent.length >= this.maxRequests) {
      res.status(429).json({
        error: "Rate limit exceeded for compute endpoint. Please wait briefly before retrying.",
      });
      return;
    }
    recent.push(now);
    this.hits.set(key, recent);
    next();
  };
}

export function sanitizePlainObject(input: unknown): Record<string, unknown> {
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    return {};
  }
  const clean: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(input)) {
    if (k === "__proto__" || k === "constructor" || k === "prototype") continue;
    clean[k] = v;
  }
  return clean;
}

export function parseLandmarksStrict(raw: unknown): HandLandmarks {
  return validateLandmarks(raw);
}

export function sanitizeString(raw: unknown, maxLen = 120): string {
  if (typeof raw !== "string") return "";
  return raw.replace(/[\x00-\x1F\x7F]/g, "").trim().slice(0, maxLen);
}
