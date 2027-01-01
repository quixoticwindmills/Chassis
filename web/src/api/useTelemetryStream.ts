import { useEffect, useSyncExternalStore } from "react";
import type {
  DownloadJob,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  RouterStatus,
  VramDriftAlert,
} from "../types/chassis";
import { notifyAuthRequired } from "./client";

export interface TelemetrySnapshot {
  ts: number;
  host: LiveHostTelemetry | null;
  gpus: Record<string, LiveGpuTelemetry>;
}

export interface TelemetryMetrics {
  host: LiveHostTelemetry | null;
  gpus: Record<string, LiveGpuTelemetry>;
  history: TelemetrySnapshot[];
  vramDriftAlerts: VramDriftAlert[];
}

export interface RouterStreamState {
  connected: boolean;
  authBlocked: boolean;
  routerLive: RouterStatus["live"] | null;
  pendingStaged: boolean | null;
}

export interface DownloadStreamState {
  downloads: Record<string, DownloadJob>;
  dismissDownload: (jobId: string) => void;
}

export interface TelemetryStreamState extends TelemetryMetrics, RouterStreamState {
  downloads: Record<string, DownloadJob>;
}

const MAX_HISTORY_SAMPLES = 120;

let metrics: TelemetryMetrics = { host: null, gpus: {}, history: [], vramDriftAlerts: [] };
let router: RouterStreamState = { connected: false, authBlocked: false, routerLive: null, pendingStaged: null };
let downloads: Record<string, DownloadJob> = {};

const metricsListeners = new Set<() => void>();
const routerListeners = new Set<() => void>();
const downloadListeners = new Set<() => void>();
const emit = (s: Set<() => void>) => s.forEach((fn) => fn());
const subscribe = (s: Set<() => void>) => (fn: () => void) => {
  s.add(fn);
  return () => { s.delete(fn); };
};

function setMetrics(next: TelemetryMetrics) {
  if (next === metrics) return;
  metrics = next;
  emit(metricsListeners);
}
function setRouter(next: RouterStreamState) {
  if (
    next.connected === router.connected && next.authBlocked === router.authBlocked &&
    next.routerLive === router.routerLive && next.pendingStaged === router.pendingStaged
  ) return;
  router = next;
  emit(routerListeners);
}
function setDownloads(next: Record<string, DownloadJob>) {
  if (next === downloads) return;
  downloads = next;
  emit(downloadListeners);
}

export function dismissDownload(jobId: string): void {
  if (!(jobId in downloads)) return;
  const next = { ...downloads };
  delete next[jobId];
  setDownloads(next);
}

export function useTelemetryConnection(authRevision = 0): void {
  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;
    let backoff = 1500;
    // Clear stale state on auth change / (re)connect.
    setRouter({ ...router, connected: false, authBlocked: false });
    setMetrics({ host: null, gpus: {}, history: [], vramDriftAlerts: [] });
    setDownloads({});

    const schedule = () => {
      if (closed) return;
      const jitter = Math.random() * 250;
      retryTimer = window.setTimeout(connect, backoff + jitter);
      backoff = Math.min(20000, backoff * 2);
    };
    const fastReconnect = () => {
      if (closed) return;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
      if (retryTimer !== null) { window.clearTimeout(retryTimer); retryTimer = null; }
      backoff = 1500;
      connect();
    };

    function connect() {
      if (closed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      try {
        ws = new WebSocket(`${proto}//${window.location.host}/api/v1/stream`);
      } catch {
        schedule();
        return;
      }
      ws.onopen = () => {
        backoff = 1500;
        setRouter({ ...router, connected: true, authBlocked: false });
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data as string) as Record<string, unknown>;
          if (msg.type === "hello") {
            setRouter({
              ...router,
              routerLive: (msg.router as RouterStatus["live"]) ?? router.routerLive,
              pendingStaged: typeof msg.pending_staged === "boolean" ? msg.pending_staged : router.pendingStaged,
            });
          } else if (msg.type === "telemetry") {
            const payload = (msg.data ?? msg) as {
              host?: LiveHostTelemetry;
              gpus?: LiveGpuTelemetry[];
              vram_drift_alerts?: VramDriftAlert[];
            };
            const rawDrift = payload.vram_drift_alerts ?? msg.vram_drift_alerts;
            const hasDrift = Array.isArray(rawDrift);
            const gpuMap = { ...metrics.gpus };
            for (const g of payload.gpus ?? []) gpuMap[g.gpu_uuid] = g;
            const nextHost = payload.host ?? metrics.host;
            setMetrics({
              host: nextHost,
              gpus: gpuMap,
              history: [
                ...metrics.history.slice(-(MAX_HISTORY_SAMPLES - 1)),
                { ts: Date.now(), host: nextHost, gpus: gpuMap },
              ],
              vramDriftAlerts: hasDrift ? (rawDrift as VramDriftAlert[]) : metrics.vramDriftAlerts,
            });
          } else if (msg.type === "router_event") {
            const liveState = (msg.live ?? msg.state) as RouterStatus["live"] | undefined;
            if (liveState) setRouter({ ...router, routerLive: liveState });
          } else if (msg.type === "router_promoted") {
            const liveState = (msg.live ?? msg.state) as RouterStatus["live"] | undefined;
            setRouter({ ...router, pendingStaged: false, routerLive: liveState ?? router.routerLive });
          } else if (msg.type === "vram_drift_alerts") {
            const rawAlerts = msg.alerts ?? msg.data;
            setMetrics({ ...metrics, vramDriftAlerts: Array.isArray(rawAlerts) ? (rawAlerts as VramDriftAlert[]) : [] });
          } else if (msg.type === "download_progress" && typeof msg.job_id === "string") {
            const jobId = msg.job_id;
            const existing = downloads[jobId];
            setDownloads({
              ...downloads,
              [jobId]: {
                job_id: jobId,
                repo_id: (typeof msg.repo_id === "string" ? msg.repo_id : existing?.repo_id) ?? "",
                status: (typeof msg.status === "string" ? msg.status : existing?.status) ?? "downloading",
                bytes_downloaded: typeof msg.bytes_downloaded === "number" ? msg.bytes_downloaded : (existing?.bytes_downloaded ?? 0),
                total_bytes: typeof msg.total_bytes === "number" ? msg.total_bytes : (existing?.total_bytes ?? 0),
                dest_dir: typeof msg.dest_dir === "string" ? msg.dest_dir : (existing?.dest_dir ?? null),
                error: typeof msg.error === "string" ? msg.error : null,
              },
            });
          }
        } catch {
          // ignore malformed frames
        }
      };
      ws.onclose = (ev) => {
        if (closed) return;
        setRouter({ ...router, connected: false });
        if (ev.code === 4403) {
          const isAuth = !ev.reason || /auth|token|login|session/i.test(ev.reason);
          if (isAuth) {
            closed = true;
            setRouter({ ...router, connected: false, authBlocked: true });
            notifyAuthRequired();
          } else {
            schedule();
          }
          return;
        }
        schedule();
      };
    }

    connect();
    window.addEventListener("online", fastReconnect);
    const onVisibility = () => { if (!document.hidden) fastReconnect(); };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      closed = true;
      window.removeEventListener("online", fastReconnect);
      document.removeEventListener("visibilitychange", onVisibility);
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
      setRouter({ ...router, connected: false });
    };
  }, [authRevision]);
}

const subscribeMetrics = subscribe(metricsListeners);
const subscribeRouter = subscribe(routerListeners);
const subscribeDownloads = subscribe(downloadListeners);
const getMetricsSnapshot = () => metrics;
const getRouterSnapshot = () => router;
const getDownloadsSnapshot = () => downloads;

export function useTelemetryMetrics(): TelemetryMetrics {
  return useSyncExternalStore(subscribeMetrics, getMetricsSnapshot, getMetricsSnapshot);
}

export function useRouterStreamState(): RouterStreamState {
  return useSyncExternalStore(subscribeRouter, getRouterSnapshot, getRouterSnapshot);
}

export function useDownloadStream(): DownloadStreamState {
  const current = useSyncExternalStore(subscribeDownloads, getDownloadsSnapshot, getDownloadsSnapshot);
  return { downloads: current, dismissDownload };
}

/** Compatibility hook: manages the connection and returns the merged snapshot. */
export function useTelemetryStream(authRevision = 0): TelemetryStreamState {
  useTelemetryConnection(authRevision);
  const m = useTelemetryMetrics();
  const r = useRouterStreamState();
  const d = useDownloadStream();
  return { ...m, ...r, downloads: d.downloads };
}
