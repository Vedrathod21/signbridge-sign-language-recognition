export type Point3 = [number, number, number];
export type HandLandmarks = Point3[];

export type NavSection =
  | "dashboard"
  | "studio"
  | "explorer"
  | "playground"
  | "datasets"
  | "training"
  | "evaluation"
  | "history"
  | "registry"
  | "settings"
  | "docs";

export type ModelArchitecture = "logistic" | "mlp" | "knn" | "centroid" | "robust";

export interface RegisteredModel {
  id: string;
  name: string;
  architecture: ModelArchitecture;
  version: string;
  languageCode: string;
  isSynthetic: boolean;
  datasetProvenance: string;
  accuracy: number;
  macroF1: number;
  meanLatencyMs: number;
  trainSamples: number;
  testSamples: number;
  createdAt: string;
  classes: string[];
  active: boolean;
}

export interface ClassMetric {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface EvaluationReport {
  architecture: string;
  provenance: {
    source: "synthetic" | "user_dataset";
    seed: number;
    jitterScale: number;
    nTrain: number;
    nTest: number;
    trainSigners: number;
    testSigners: number;
    timestamp: string;
  };
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  unknownRejectionRate: number;
  accuracyOnAccepted: number;
  falseRejectionRate: number;
  meanLatencyMs: number;
  p95LatencyMs: number;
  throughputFps: number;
  labels: string[];
  confusion: number[][];
  perClass: ClassMetric[];
}

export interface GovernedSample {
  sample_id: string;
  signer_id: string;
  label: string;
  consent_id: string | null;
  consent_given: boolean;
  license: string;
  validation_status: string;
  validated_by: string | null;
  region: string | null;
  language_code: string;
  source_type: string;
  review_notes?: string;
  created_at: string;
}

export interface LexiconEntry {
  gloss: string;
  text: string;
  validated: boolean;
  validator: string | null;
  region: string | null;
}

export interface HistoryItem {
  id: string;
  timestamp: string;
  source: "camera" | "synthetic_stream" | "playground";
  rawLabel: string;
  emittedGloss: string | null;
  confidence: number;
  accepted: boolean;
  displayText: string;
  modelName: string;
}

export interface AppSettings {
  strictLexicon: boolean;
  confidenceThreshold: number;
  smootherWindow: number;
  smootherMinVotes: number;
  speechRate: number;
  speechVoice: string;
  autoSpeak: boolean;
}
