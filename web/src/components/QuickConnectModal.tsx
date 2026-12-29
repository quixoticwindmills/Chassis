import { useState } from "react";
import { Check, Copy, Terminal, X } from "lucide-react";
import type { RolesConfig, SettingsConfig, RunConfig } from "../types/chassis";

interface QuickConnectModalProps {
  open: boolean;
  configs: RunConfig[];
  roles: RolesConfig | null;
  settings: SettingsConfig;
  onClose: () => void;
}

type ClientTab = "curl" | "openai" | "cline" | "claude";

export function QuickConnectModal({
  open,
  configs,
  roles,
  settings,
  onClose,
}: QuickConnectModalProps) {
  const [clientTab, setClientTab] = useState<ClientTab>("curl");
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const pinned = (roles?.roles ?? []).filter((r) => r.config_id);
  const byId = new Map(configs.map((s) => [s.config_id, s]));
  const options: { value: string; label: string }[] = [
    ...pinned.map((r) => ({ value: r.id, label: `${r.id} → ${byId.get(r.config_id!)?.display_name || r.config_id} (API Role)` })),
    ...configs.filter((s) => s.enabled && s.expose_in_api).map((s) => ({ value: s.config_id, label: `${s.display_name || s.config_id} (exposed Config)` })),
    ...configs.filter((s) => s.enabled && !s.expose_in_api && !pinned.some((r) => r.config_id === s.config_id)).map((s) => ({ value: s.config_id, label: `${s.display_name || s.config_id} (direct / unlisted)` })),
  ];

  const [selectedModel, setSelectedModel] = useState<string>("");
  const modelId = selectedModel || options[0]?.value || "chatting";

  if (!open) return null;

  const rawHost = settings.lan_enabled ? window.location.hostname : settings.router_host || "127.0.0.1";
  const host = rawHost === "0.0.0.0" || rawHost === "::" || rawHost === "[::]" ? "127.0.0.1" : rawHost;
  const port = settings.router_port || 8080;
  const baseUrl = `http://${host}:${port}/v1`;
  const routerAuthDisabled = settings.router_auth_enabled === false;

  const snippets: Record<ClientTab, string> = {
    curl: routerAuthDisabled
      ? `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelId}",
    "messages": [{"role": "user", "content": "Reply with: chassis ready"}],
    "max_tokens": 400
  }'`
      : `curl ${baseUrl}/chat/completions \\
  -H "Authorization: Bearer <ROUTER_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelId}",
    "messages": [{"role": "user", "content": "Reply with: chassis ready"}],
    "max_tokens": 400
  }'`,
    openai: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${routerAuthDisabled ? "not-required" : "<ROUTER_API_KEY>"}",${routerAuthDisabled ? "  # router auth is disabled" : "  # manage keys in Network tab or config/auth.yaml"}
)

resp = client.chat.completions.create(
    model="${modelId}",
    messages=[{"role": "user", "content": "Hello from Chassis"}],
    max_tokens=400,
)
print(resp.choices[0].message.content)`,
    cline: `{
  "provider": "openai-compatible",
  "baseUrl": "${baseUrl}",
  "apiKey": "${routerAuthDisabled ? "not-required" : "<ROUTER_API_KEY>"}",
  "model": "${modelId}"
}`,
    claude: `export ANTHROPIC_BASE_URL="http://${host}:${port}"
export ANTHROPIC_API_KEY="${routerAuthDisabled ? "not-required" : "<ROUTER_API_KEY>"}"
claude --model "${modelId}"`,
  };

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(null), 1600);
    } catch {
      /* ignore */
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Quick Connect Client Snippets"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-xl rounded-xl border ch-divider shadow-2xl overflow-hidden text-xs"
        style={{ backgroundColor: "var(--ch-card)", color: "var(--ch-fg)" }}
      >
        <div className="px-5 py-4 border-b ch-divider flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4" style={{ color: "var(--ch-accent)" }} />
            <div>
              <h2 className="text-sm font-semibold">Client Connect Snippets</h2>
              <div className="text-[11px] text-[var(--ch-muted)]">
                Zero-hop OpenAI-compatible router via <code>llama-swap</code>
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Quick Connect modal"
            className="p-1.5 rounded-lg ch-btn"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          {/* Base URL + Target selector */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="space-y-1">
              <div className="text-[11px] text-[var(--ch-muted)]">Endpoint Base URL</div>
              <div className="flex items-center justify-between gap-2 rounded-lg border ch-divider px-2.5 py-1.5 font-mono ch-surface">
                <span className="truncate">{baseUrl}</span>
                <button
                  type="button"
                  onClick={() => copyText("url", baseUrl)}
                  className="shrink-0 text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"
                  title="Copy Base URL"
                >
                  {copiedId === "url" ? (
                    <Check className="w-3.5 h-3.5" style={{ color: "var(--ch-success)" }} />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
            </div>

            <label className="space-y-1">
              <span className="text-[11px] text-[var(--ch-muted)]">Target Model / Role</span>
              <select
                value={modelId}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              >
                {options.length === 0 ? (
                  <option value="chatting">chatting</option>
                ) : (
                  options.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))
                )}
              </select>
            </label>
          </div>

          {/* Client tabs */}
          <div className="flex items-center justify-between gap-2 border-b ch-divider">
            <div className="flex items-center gap-1">
              {(
                [
                  ["curl", "cURL"],
                  ["openai", "Python / OpenAI"],
                  ["cline", "Continue / Cline"],
                  ["claude", "Claude Code"],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setClientTab(id)}
                  className={`px-3 py-2 border-b-2 text-xs transition ${
                    clientTab === id ? "font-semibold" : "text-[var(--ch-muted)]"
                  }`}
                  style={{
                    borderColor: clientTab === id ? "var(--ch-accent)" : "transparent",
                    color: clientTab === id ? "var(--ch-fg)" : "var(--ch-muted)",
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => copyText("snippet", snippets[clientTab])}
              className="inline-flex items-center gap-1 px-2.5 py-1 mb-1 rounded-lg ch-btn text-[11px]"
            >
              {copiedId === "snippet" ? (
                <>
                  <Check className="w-3 h-3" style={{ color: "var(--ch-success)" }} /> Copied
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" /> Copy
                </>
              )}
            </button>
          </div>

          <pre className="p-3.5 rounded-lg ch-surface font-mono text-[11px] overflow-x-auto leading-relaxed">
            {snippets[clientTab]}
          </pre>

          <div className="text-[11px] text-[var(--ch-muted)]">
            {routerAuthDisabled ? (
              <>
                Router auth is currently disabled (open access). Enable Bearer API keys anytime in
                the <strong>Network</strong> tab.
              </>
            ) : (
              <>
                Router requests require a Bearer key from <code>config/auth.yaml</code>. Manage or
                disable API keys in the <strong>Network</strong> tab or via{" "}
                <code>./chassis secrets mint-router-key --json</code>.
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
