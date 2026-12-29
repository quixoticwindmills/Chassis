import { useEffect, useRef, useState } from "react";
import type {
  DownloadJob,
  LiveGpuTelemetry,
  LiveHostTelemetry,
  RouterStatus,
  VramDriftAlert,
} from "../types/chassis";
import { getAdminToken, notifyAuthRequired } from "./client";

export interface TelemetrySnapshot {
  ts: number;
  host: LiveHostTelemetry | null;
  gpus: Record<string, LiveGpuTelemetry>;
}

export interface TelemetryStreamState {
  connected: boolean;
  host: LiveHostTelemetry | null;
  gpus: Record<string, LiveGpuTelemetry>;
  history: TelemetrySnapshot[];
  routerLive: RouterStatus["live"] | null;
  pendingStaged: boolean | null;
  vramDriftAlerts: VramDriftAlert[];
  downloads: Record<string, DownloadJob>;
  authBlocked: boolean;
}

const MAX_HISTORY_SAMPLES = 120;

export function useTelemetryStream(authRevision = 0): TelemetryStreamState {
  const unmountedRef = useRef(false);
  const [state, setState] = useState<TelemetryStreamState>({
    connected: false,
    host: null,
    gpus: {},
    history: [],
    routerLive: null,
    pendingStaged: null,
    vramDriftAlerts: [],
    downloads: {},
    authBlocked: false,
  });

  useEffect(() => {
    unmountedRef.current = false;
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    setState((prev) => ({ ...prev, authBlocked: false }));

    const connect = () => {
      if (closed || unmountedRef.current) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/api/v1/stream`;
      const token = getAdminToken();
      try {
        ws = token ? new WebSocket(url, [`chassis-auth.${token}`]) : new WebSocket(url);
      } catch {
        if (!closed && !unmountedRef.current) {
          retryTimer = window.setTimeout(connect, 2500);
        }
        return;
      }

      ws.onopen = () => {
        if (unmountedRef.current) return;
        setState((prev) => ({ ...prev, connected: true, authBlocked: false }));
      };

      ws.onmessage = (ev) => {
        if (unmountedRef.current) return;
        try {
          const msg = JSON.parse(ev.data as string) as Record<string, unknown>;
          if (msg.type === "hello") {
            setState((prev) => ({
              ...prev,
              routerLive: (msg.router as RouterStatus["live"]) ?? prev.routerLive,
              pendingStaged:
                typeof msg.pending_staged === "boolean" ? msg.pending_staged : prev.pendingStaged,
            }));
          } else if (msg.type === "telemetry") {
            const payload = (msg.data ?? msg) as {
              host?: LiveHostTelemetry;
              gpus?: LiveGpuTelemetry[];
              vram_drift_alerts?: VramDriftAlert[];
            };
            const rawDrift = payload.vram_drift_alerts ?? msg.vram_drift_alerts;
            const hasDrift = Array.isArray(rawDrift);
            setState((prev) => {
              const gpuMap = { ...prev.gpus };
              for (const g of payload.gpus ?? []) {
                gpuMap[g.gpu_uuid] = g;
              }
              const nextHost = payload.host ?? prev.host;
              const nextHistory = [
                ...prev.history.slice(-(MAX_HISTORY_SAMPLES - 1)),
                { ts: Date.now(), host: nextHost, gpus: gpuMap },
              ];
              return {
                ...prev,
                host: nextHost,
                gpus: gpuMap,
                history: nextHistory,
                vramDriftAlerts: hasDrift ? (rawDrift as VramDriftAlert[]) : prev.vramDriftAlerts,
              };
            });
          } else if (msg.type === "router_event") {
            const liveState = (msg.live ?? msg.state) as RouterStatus["live"] | undefined;
            if (liveState) {
              setState((prev) => ({
                ...prev,
                routerLive: liveState,
              }));
            }
          } else if (msg.type === "router_promoted") {
            const liveState = (msg.live ?? msg.state) as RouterStatus["live"] | undefined;
            setState((prev) => ({
              ...prev,
              pendingStaged: false,
              routerLive: liveState ?? prev.routerLive,
            }));
          } else if (msg.type === "vram_drift_alerts") {
            const rawAlerts = msg.alerts ?? msg.data;
            const alerts = Array.isArray(rawAlerts) ? (rawAlerts as VramDriftAlert[]) : [];
            setState((prev) => ({
              ...prev,
              vramDriftAlerts: alerts,
            }));
          } else if (msg.type === "download_progress" && typeof msg.job_id === "string") {
            const jobId = msg.job_id;
            setState((prev) => {
              const existing = prev.downloads[jobId];
              const nextJob: DownloadJob = {
                job_id: jobId,
                repo_id: (typeof msg.repo_id === "string" ? msg.repo_id : existing?.repo_id) ?? "",
                status: (typeof msg.status === "string" ? msg.status : existing?.status) ?? "downloading",
                bytes_downloaded:
                  typeof msg.bytes_downloaded === "number"
                    ? msg.bytes_downloaded
                    : (existing?.bytes_downloaded ?? 0),
                total_bytes:
                  typeof msg.total_bytes === "number"
                    ? msg.total_bytes
                    : (existing?.total_bytes ?? 0),
                dest_dir:
                  typeof msg.dest_dir === "string" ? msg.dest_dir : (existing?.dest_dir ?? null),
                error: typeof msg.error === "string" ? msg.error : null,
              };
              return {
                ...prev,
                downloads: { ...prev.downloads, [jobId]: nextJob },
              };
            });
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = (ev) => {
        if (unmountedRef.current || closed) return;
        setState((prev) => ({ ...prev, connected: false }));
        if (ev.code === 4403) {
          closed = true;
          setState((prev) => ({ ...prev, authBlocked: true }));
          notifyAuthRequired();
          return;
        }
        retryTimer = window.setTimeout(connect, 2500);
      };
    };

    connect();
    return () => {
      closed = true;
      unmountedRef.current = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, [authRevision]);

  return state;
}
