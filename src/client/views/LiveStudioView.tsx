import React, { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Play, Square, Volume2, VolumeX } from "lucide-react";
import { HandLandmarkSvg } from "../components/HandLandmarkSvg.tsx";
import type { AppSettings, HandLandmarks, HistoryItem, RegisteredModel } from "../types.ts";

interface Props {
  activeModel: RegisteredModel | undefined;
  settings: AppSettings;
  onCameraStatusChange: (status: string) => void;
  onRecordHistory: (item: HistoryItem) => void;
}

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
];

export const LiveStudioView: React.FC<Props> = ({
  activeModel,
  settings,
  onCameraStatusChange,
  onRecordHistory,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const landmarkerRef = useRef<{ detectForVideo: (v: HTMLVideoElement, ts: number) => { landmarks?: Array<Array<{ x: number; y: number; z: number }>> } } | null>(null);
  const lastApiCallRef = useRef<number>(0);

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [mediapipeStatus, setMediapipeStatus] = useState<string>("Idle (loads only when camera starts)");
  const [liveLandmarks, setLiveLandmarks] = useState<HandLandmarks | null>(null);

  const [predLabel, setPredLabel] = useState<string>("—");
  const [predConf, setPredConf] = useState<number | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const [recognizedText, setRecognizedText] = useState<string>("");
  const [streamLog, setStreamLog] = useState<string[]>([]);
  const [strictGate, setStrictGate] = useState<boolean>(settings.strictLexicon);
  const [simRunning, setSimRunning] = useState(false);

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [speechRate, setSpeechRate] = useState<number>(settings.speechRate);
  const [selectedVoice, setSelectedVoice] = useState<string>(settings.speechVoice);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    setStrictGate(settings.strictLexicon);
  }, [settings.strictLexicon]);

  useEffect(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      const loadVoices = () => {
        const list = window.speechSynthesis.getVoices();
        const seen = new Set<string>();
        const unique = list.filter((v) => {
          const sig = `${v.name}::${v.lang}::${v.voiceURI}`;
          if (seen.has(sig)) return false;
          seen.add(sig);
          return true;
        });
        setVoices(unique);
      };
      loadVoices();
      window.speechSynthesis.onvoiceschanged = loadVoices;
    }
    return () => {
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.onvoiceschanged = null;
      }
      stopCamera();
    };
  }, []);

  const speakText = (text: string) => {
    if (!text.trim() || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const clean = text.replace(/\*/g, "");
    const utter = new SpeechSynthesisUtterance(clean);
    utter.rate = speechRate;
    const match = voices.find((v) => (v.voiceURI || v.name) === selectedVoice || v.name === selectedVoice);
    if (match) utter.voice = match;
    utter.onstart = () => setSpeaking(true);
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(utter);
  };

  const stopSpeech = () => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      setSpeaking(false);
    }
  };

  const stopCamera = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setFps(null);
    onCameraStatusChange("Inactive");
  };

  const startCamera = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError("Browser mediaDevices API unavailable in this context.");
      onCameraStatusChange("Unavailable");
      return;
    }
    try {
      const constraints: MediaStreamConstraints = {
        video: selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : { width: 640, height: 480 },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      const list = await navigator.mediaDevices.enumerateDevices();
      setDevices(list.filter((d) => d.kind === "videoinput"));
      setCameraActive(true);
      onCameraStatusChange("Active (Local Only)");

      // Lazily load MediaPipe HandLandmarker client-side
      setMediapipeStatus("Initializing MediaPipe HandLandmarker...");
      try {
        const vision = await import("@mediapipe/tasks-vision");
        const resolver = await vision.FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
        );
        const handLandmarker = await vision.HandLandmarker.createFromOptions(resolver, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          },
          runningMode: "VIDEO",
          numHands: 1,
        });
        landmarkerRef.current = handLandmarker;
        setMediapipeStatus("MediaPipe HandLandmarker active (client-side)");
      } catch {
        landmarkerRef.current = null;
        setMediapipeStatus(
          "Camera preview active, but MediaPipe WASM/model download failed offline. Use the Synthetic Stream Simulator below to test inference.",
        );
      }

      let frameCounter = 0;
      let fpsWindowStart = performance.now();

      const loop = async () => {
        if (!streamRef.current || !videoRef.current) return;
        const now = performance.now();
        frameCounter++;
        if (now - fpsWindowStart >= 1000) {
          setFps(Math.round((frameCounter * 1000) / (now - fpsWindowStart)));
          frameCounter = 0;
          fpsWindowStart = now;
        }

        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (canvas && video.videoWidth > 0) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (landmarkerRef.current && video.readyState >= 2) {
              try {
                const res = landmarkerRef.current.detectForVideo(video, now);
                const hand = res.landmarks?.[0];
                if (hand && hand.length === 21) {
                  const pts: HandLandmarks = hand.map((p) => [p.x, p.y, p.z]);
                  setLiveLandmarks(pts);
                  ctx.strokeStyle = "#C8A96B";
                  ctx.lineWidth = 2;
                  for (const [a, b] of HAND_CONNECTIONS) {
                    ctx.beginPath();
                    ctx.moveTo(hand[a].x * canvas.width, hand[a].y * canvas.height);
                    ctx.lineTo(hand[b].x * canvas.width, hand[b].y * canvas.height);
                    ctx.stroke();
                  }
                  for (const p of hand) {
                    ctx.fillStyle = "#4E7FB8";
                    ctx.beginPath();
                    ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, Math.PI * 2);
                    ctx.fill();
                  }
                  if (now - lastApiCallRef.current > 180) {
                    lastApiCallRef.current = now;
                    const tReq = performance.now();
                    fetch("/api/predict", {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({
                        landmarks: pts,
                        modelId: activeModel?.id,
                        threshold: settings.confidenceThreshold,
                      }),
                    })
                      .then((r) => r.json())
                      .then((data) => {
                        setLatencyMs(Number((performance.now() - tReq).toFixed(2)));
                        setPredLabel(data.label ?? "UNKNOWN");
                        setPredConf(typeof data.confidence === "number" ? data.confidence : 0);
                      })
                      .catch(() => {});
                  }
                }
              } catch {
                // Keep camera frame loop resilient
              }
            }
          }
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Camera permission denied or unavailable");
      onCameraStatusChange("Permission Denied / Unavailable");
    }
  };

  const runSyntheticStream = async () => {
    setSimRunning(true);
    try {
      const res = await fetch("/api/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          strict: strictGate,
          modelId: activeModel?.id,
          threshold: settings.confidenceThreshold,
          window: settings.smootherWindow,
          minVotes: settings.smootherMinVotes,
        }),
      });
      const data = await res.json();
      setStreamLog(data.log ?? []);
      setRecognizedText(data.text || "(no validated glosses accepted under strict gate)");
      setLatencyMs(data.pipeline_ms_mean ?? null);
      const lastEmitted = [...(data.timeline ?? [])].reverse().find((x: { emitted: string | null }) => x.emitted);
      if (lastEmitted) {
        setPredLabel(lastEmitted.emitted);
        setPredConf(lastEmitted.confidence);
      }
      onRecordHistory({
        id: `hist-${Date.now()}`,
        timestamp: new Date().toISOString(),
        source: "synthetic_stream",
        rawLabel: lastEmitted?.raw ?? "HS_OPEN",
        emittedGloss: lastEmitted?.emitted ?? null,
        confidence: lastEmitted?.confidence ?? 0,
        accepted: Boolean(data.text),
        displayText: data.text || "(strict gate blocked unvalidated glosses)",
        modelName: activeModel?.name ?? "Active Model",
      });
      if (settings.autoSpeak && data.text) {
        speakText(data.text);
      }
    } finally {
      setSimRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-[var(--cd-border)] pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-[var(--cd-ink)]">Live Recognition Studio</h1>
          <p className="text-sm text-[var(--cd-ink-muted)]">
            Local-only browser camera processing with optional MediaPipe landmarks and synthetic stream playback.
          </p>
        </div>
        <div className="flex items-center gap-3">
          {devices.length > 0 ? (
            <select
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              aria-label="Select camera device"
              className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface)] px-3 py-2 text-xs text-[var(--cd-ink)]"
            >
              <option value="">Default camera</option>
              {devices.map((d, idx) => (
                <option key={`${d.deviceId}-${idx}`} value={d.deviceId}>
                  {d.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          ) : null}
          {!cameraActive ? (
            <button
              type="button"
              onClick={startCamera}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--cd-accent)] px-4 py-2 text-xs font-semibold text-[#030509] whitespace-nowrap cursor-pointer"
            >
              <Camera className="w-4 h-4" />
              Start Camera
            </button>
          ) : (
            <button
              type="button"
              onClick={stopCamera}
              className="inline-flex items-center gap-2 rounded-lg border border-[var(--cd-danger)] px-4 py-2 text-xs font-semibold text-[var(--cd-danger)] whitespace-nowrap cursor-pointer"
            >
              <CameraOff className="w-4 h-4" />
              Stop Camera
            </button>
          )}
        </div>
      </div>

      {cameraError ? (
        <div className="rounded-xl border border-[var(--cd-warn)] bg-[var(--cd-surface)] p-4 text-sm text-[var(--cd-ink)]">
          <strong>Camera Notice:</strong> {cameraError}
        </div>
      ) : null}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Video / Landmark Stage */}
        <div className="lg:col-span-7 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-[var(--cd-ink-muted)]">
              {mediapipeStatus}
            </span>
            <span className="font-mono-tabular text-xs text-[var(--cd-ink-muted)]">
              FPS: {fps !== null ? fps : "Not measured"} · Latency:{" "}
              {latencyMs !== null ? `${latencyMs} ms` : "Not measured"}
            </span>
          </div>

          <div className="relative aspect-video w-full overflow-hidden rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] flex items-center justify-center">
            <video
              ref={videoRef}
              muted
              playsInline
              className={`w-full h-full object-cover ${cameraActive ? "block" : "hidden"}`}
            />
            <canvas
              ref={canvasRef}
              className={`absolute inset-0 w-full h-full pointer-events-none ${cameraActive ? "block" : "hidden"}`}
            />
            {!cameraActive ? (
              <div className="text-center p-6 max-w-md">
                <p className="text-sm font-medium text-[var(--cd-ink)]">Camera Preview Inactive</p>
                <p className="mt-1 text-xs text-[var(--cd-ink-muted)]">
                  Video frames remain inside your browser and are never uploaded. Start the camera
                  to run live detection, or execute the 58-frame synthetic stream pipeline below.
                </p>
              </div>
            ) : null}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[var(--cd-border)]">
            <label className="inline-flex items-center gap-2 text-xs text-[var(--cd-ink)] cursor-pointer">
              <input
                type="checkbox"
                checked={strictGate}
                onChange={(e) => setStrictGate(e.target.checked)}
              />
              <span>Strict lexicon gate (block unvalidated glosses)</span>
            </label>
            <button
              type="button"
              onClick={runSyntheticStream}
              disabled={simRunning}
              className="inline-flex items-center gap-2 rounded-lg border border-[var(--cd-accent)] px-4 py-2 text-xs font-medium text-[var(--cd-accent)] hover:bg-[var(--cd-surface-alt)] whitespace-nowrap cursor-pointer disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {simRunning ? "Running Stream..." : "Run 58-Frame Synthetic Stream"}
            </button>
          </div>
        </div>

        {/* Prediction & Speech Panel */}
        <div className="lg:col-span-5 rounded-xl border border-[var(--cd-border)] bg-[var(--cd-surface)] p-5 flex flex-col justify-between space-y-5">
          <div>
            <div className="text-xs text-[var(--cd-ink-muted)]">Predicted Gloss</div>
            <div className="mt-1 flex items-baseline justify-between">
              <span className="font-mono-tabular text-2xl font-semibold text-[var(--cd-accent)]">
                {predLabel}
              </span>
              <span className="font-mono-tabular text-sm text-[var(--cd-ink-muted)]">
                {predConf !== null ? `${(predConf * 100).toFixed(1)}% conf` : "No frame yet"}
              </span>
            </div>
            <div className="mt-3 flex justify-center">
              <HandLandmarkSvg landmarks={liveLandmarks} title="Latest Observed Landmarks" size={180} />
            </div>
          </div>

          <div className="border-t border-[var(--cd-border)] pt-4 space-y-3">
            <label className="block text-xs text-[var(--cd-ink-muted)]" htmlFor="recognized-text-box">
              Editable Recognized Gloss Output
            </label>
            <textarea
              id="recognized-text-box"
              rows={2}
              value={recognizedText}
              onChange={(e) => setRecognizedText(e.target.value)}
              placeholder="Recognized gloss sequence will appear here..."
              className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] p-3 font-mono-tabular text-xs text-[var(--cd-ink)]"
            />
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => speakText(recognizedText)}
                disabled={!recognizedText.trim()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--cd-blue)] px-3 py-1.5 text-xs font-medium text-white cursor-pointer disabled:opacity-50"
              >
                <Volume2 className="w-3.5 h-3.5" />
                {speaking ? "Speaking" : "Speak"}
              </button>
              <button
                type="button"
                onClick={stopSpeech}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--cd-border)] px-3 py-1.5 text-xs text-[var(--cd-ink)] cursor-pointer"
              >
                {speaking ? <Square className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
                Stop
              </button>
              <label className="inline-flex items-center gap-1.5 text-xs text-[var(--cd-ink-muted)] ml-auto">
                <span>Rate</span>
                <input
                  type="range"
                  min={0.6}
                  max={1.6}
                  step={0.1}
                  value={speechRate}
                  onChange={(e) => setSpeechRate(Number(e.target.value))}
                />
                <span className="font-mono-tabular">{speechRate.toFixed(1)}x</span>
              </label>
            </div>
            {voices.length > 0 ? (
              <select
                value={selectedVoice}
                onChange={(e) => setSelectedVoice(e.target.value)}
                aria-label="Speech voice"
                className="w-full rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] px-3 py-1.5 text-xs text-[var(--cd-ink)]"
              >
                <option value="">System default voice</option>
                {voices.slice(0, 12).map((v, idx) => (
                  <option
                    key={`${v.voiceURI || v.name}-${v.lang}-${idx}`}
                    value={v.voiceURI || v.name}
                  >
                    {v.name} ({v.lang})
                  </option>
                ))}
              </select>
            ) : null}
          </div>

          {streamLog.length > 0 ? (
            <pre className="rounded-lg border border-[var(--cd-border)] bg-[var(--cd-surface-alt)] p-3 font-mono-tabular text-xs text-[var(--cd-ink-muted)] overflow-auto max-h-28">
              {streamLog.join("\n")}
            </pre>
          ) : null}
        </div>
      </div>
    </div>
  );
};
