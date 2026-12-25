import { useEffect, useState } from "react";
import type { LiveGpuTelemetry, LiveHostTelemetry, RouterStatus } from "../types/chassis";
import { getAdminToken } from "./client";

export interface TelemetryStreamState {
  connected: boolean;
  host: LiveHostTelemetry | null;
  gpus: Record<string, LiveGpuTelemetry>;
  routerLive: RouterStatus["live"] | null;
  pendingStaged: boolean | null;
}

export function useTelemetryStream(authRevision = 0): TelemetryStreamState {
  const [state, setState] = useState<TelemetryStreamState>({
    connected: false,
    host: null,
    gpus: {},
    routerLive: null,
    pendingStaged: null,
  });

  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/api/v1/stream`;
      const token = getAdminToken();
      try {
        ws = token ? new WebSocket(url, [`chassis-auth.${token}`]) : new WebSocket(url);
      } catch {
        retryTimer = window.setTimeout(connect, 2500);
        return;
      }

      ws.onopen = () => {
        setState((prev) => ({ ...prev, connected: true }));
      };

      ws.onmessage = (ev) => {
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
            };
            setState((prev) => {
              const gpuMap = { ...prev.gpus };
              for (const g of payload.gpus ?? []) {
                gpuMap[g.gpu_uuid] = g;
              }
              return {
                ...prev,
                host: payload.host ?? prev.host,
                gpus: gpuMap,
              };
            });
          } else if (msg.type === "router_event" && msg.state) {
            setState((prev) => ({
              ...prev,
              routerLive: msg.state as RouterStatus["live"],
            }));
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        setState((prev) => ({ ...prev, connected: false }));
        if (!closed) {
          retryTimer = window.setTimeout(connect, 2500);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, [authRevision]);

  return state;
}
