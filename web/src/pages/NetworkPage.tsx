import {
  AlertTriangle,
  Check,
  Copy,
  Eye,
  EyeOff,
  Globe,
  KeyRound,
  LogOut,
  Plus,
  RefreshCw,
  Save,
  Shield,
  Trash2,
  Wifi,
} from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { NetworkAuthStatus, SettingsConfig } from "../types/chassis";

interface NetworkPageProps {
  settings: SettingsConfig;
  onSaveSettings: (next: SettingsConfig) => Promise<void>;
  onSignedOut?: () => void;
  onToast: (msg: string) => void;
}

function parseLines(raw: string): string[] {
  return raw
    .split(/\r?\n|,/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function NetworkPage({ settings, onSaveSettings, onSignedOut, onToast }: NetworkPageProps) {
  const [draft, setDraft] = useState<SettingsConfig>(settings);
  const [allowedHostsText, setAllowedHostsText] = useState(
    (settings.allowed_lan_hosts ?? []).join("\n"),
  );
  const [saving, setSaving] = useState(false);

  const [authStatus, setAuthStatus] = useState<NetworkAuthStatus | null>(null);
  const [customAdminToken, setCustomAdminToken] = useState("");
  const [revealedAdminToken, setRevealedAdminToken] = useState<string | null>(null);
  const [loadingAdminToken, setLoadingAdminToken] = useState(false);

  const [customRouterKey, setCustomRouterKey] = useState("");
  const [revealedRouterKey, setRevealedRouterKey] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const loadAuth = async () => {
    try {
      const res = await api.getNetworkAuth();
      setAuthStatus(res);
    } catch {
      // keep existing state
    }
  };

  useEffect(() => {
    setDraft(settings);
    setAllowedHostsText((settings.allowed_lan_hosts ?? []).join("\n"));
  }, [settings]);

  useEffect(() => {
    void loadAuth();
  }, []);

  const copyText = async (id: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(id);
      window.setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      onToast("Could not copy to clipboard");
    }
  };

  const handleToggleLan = (enabled: boolean) => {
    setDraft((prev) => ({
      ...prev,
      lan_enabled: enabled,
      daemon_host: enabled
        ? prev.daemon_host === "127.0.0.1" || prev.daemon_host === "localhost"
          ? "0.0.0.0"
          : prev.daemon_host
        : "127.0.0.1",
      router_host: enabled
        ? prev.router_host === "127.0.0.1" || prev.router_host === "localhost"
          ? "0.0.0.0"
          : prev.router_host
        : "127.0.0.1",
    }));
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const next: SettingsConfig = {
        ...draft,
        allowed_lan_hosts: parseLines(allowedHostsText),
      };
      setDraft(next);
      await onSaveSettings(next);
      await loadAuth();
      onToast("Network settings saved");
    } catch (err) {
      onToast(`Save failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const handleSaveAdminToken = async (opts: { token?: string; generate?: boolean }) => {
    try {
      const res = await api.updateAdminToken(opts);
      const nextCustom = opts.token?.trim() || null;
      setCustomAdminToken("");
      if (opts.generate && res.token) {
        setRevealedAdminToken(res.token);
      } else if (nextCustom && revealedAdminToken !== null) {
        setRevealedAdminToken(nextCustom);
      } else {
        setRevealedAdminToken(null);
      }
      await loadAuth();
      if (opts.generate) onToast("Rotated CHASSIS_ADMIN_TOKEN (other sessions invalidated)");
      else onToast("Updated CHASSIS_ADMIN_TOKEN");
    } catch (err) {
      onToast(`Admin token update failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleToggleRevealAdminToken = async () => {
    if (revealedAdminToken !== null) {
      setRevealedAdminToken(null);
      return;
    }
    setLoadingAdminToken(true);
    try {
      const res = await api.getAdminTokenValue();
      setRevealedAdminToken(res.token);
    } catch (err) {
      onToast(`Could not load admin token: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoadingAdminToken(false);
    }
  };

  const handleCopyAdminToken = async () => {
    try {
      const token = revealedAdminToken ?? (await api.getAdminTokenValue()).token;
      await copyText("admin-tok", token);
      onToast("Copied CHASSIS_ADMIN_TOKEN");
    } catch (err) {
      onToast(`Could not copy admin token: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleSignOut = async () => {
    try {
      await api.logoutAuthSession();
      setAuthStatus((prev) => (prev ? { ...prev, authenticated_via: undefined } : prev));
      onToast("Signed out of browser session");
      onSignedOut?.();
    } catch (err) {
      onToast(`Sign out failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleAddRouterKey = async (custom?: string) => {
    try {
      const res = await api.createRouterApiKey(custom?.trim() || null);
      setCustomRouterKey("");
      setRevealedRouterKey(res.key);
      const next = { ...draft, router_auth_enabled: true };
      setDraft(next);
      await loadAuth();
      await onSaveSettings(next).catch(() => {});
      onToast("Added router API key to config/auth.yaml");
    } catch (err) {
      onToast(`Failed to add router key: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDeleteRouterKey = async (hashPrefix: string) => {
    try {
      await api.deleteRouterApiKey(hashPrefix);
      await loadAuth();
      onToast("Revoked router API key");
    } catch (err) {
      onToast(`Failed to revoke key: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const primaryLanIp = authStatus?.local_ips?.[0] ?? null;
  const effectiveRouterAuth =
    draft.router_auth_enabled !== undefined && draft.router_auth_enabled !== null
      ? draft.router_auth_enabled
      : (authStatus?.router_auth_enabled ?? false);
  const requireRemoteAuth = draft.require_remote_auth ?? false;
  const requireLocalAuth = draft.require_local_auth ?? false;
  const clientRouterKeys = (authStatus?.router_keys ?? []).filter((k) => !k.is_internal_admin);

  return (
    <div className="space-y-6 pb-10">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <Globe className="w-5 h-5" style={{ color: "var(--ch-accent)" }} />
            Network &amp; Access
          </h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            Configure localhost, LAN, Tailscale Serve, and optional API / admin authentication keys.
          </p>
        </div>
        <button
          type="button"
          disabled={saving}
          onClick={handleSave}
          className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-xs font-semibold ch-btn-primary"
        >
          <Save className="w-3.5 h-3.5" />
          {saving ? "Saving..." : "Save Network Settings"}
        </button>
      </div>

      {/* 1. LAN & Bind Configuration */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-sm flex items-center gap-1.5">
              <Wifi className="w-4 h-4" style={{ color: "var(--ch-accent)" }} />
              Bind Address &amp; LAN Serving
            </h2>
            <p className="text-[var(--ch-muted)] mt-0.5">
              Toggle LAN serving to bind Chassis and the OpenAI-compatible router on your local network.
            </p>
          </div>
          <span className={`px-2.5 py-0.5 rounded-full font-mono ${draft.lan_enabled ? "ch-pill-ok" : "ch-surface"}`}>
            {draft.lan_enabled ? "LAN Enabled" : "Localhost Only"}
          </span>
        </div>

        <label className="flex items-start gap-2.5 p-3.5 rounded-lg ch-surface cursor-pointer">
          <input
            type="checkbox"
            checked={draft.lan_enabled}
            onChange={(e) => handleToggleLan(e.target.checked)}
            style={{ accentColor: "var(--ch-accent)" }}
            className="mt-0.5"
          />
          <div>
            <div className="font-semibold">Serve on Local LAN Network</div>
            <div className="text-[var(--ch-muted)]">
              Automatically sets daemon &amp; router bind hosts to <code>0.0.0.0</code> when enabled
              (or <code>127.0.0.1</code> when disabled).
            </div>
          </div>
        </label>

        {primaryLanIp && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[
              { id: "ui", label: "LAN Web UI URL", url: `http://${primaryLanIp}:${draft.daemon_port}` },
              { id: "api", label: "LAN OpenAI API Base URL", url: `http://${primaryLanIp}:${draft.router_port}/v1` },
            ].map((item) => (
              <div key={item.id} className="p-3 rounded-lg ch-surface flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[11px] text-[var(--ch-muted)]">{item.label}</div>
                  <div className="font-mono truncate">{item.url}</div>
                </div>
                <button
                  type="button"
                  onClick={() => copyText(item.id, item.url)}
                  className="p-1.5 rounded-lg ch-btn shrink-0"
                  title="Copy URL"
                >
                  {copiedKey === item.id ? (
                    <Check className="w-3.5 h-3.5" style={{ color: "var(--ch-success)" }} />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="p-3.5 rounded-lg ch-surface space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Daemon Bind Host</span>
              <input
                type="text"
                value={draft.daemon_host}
                onChange={(e) => setDraft((prev) => ({ ...prev, daemon_host: e.target.value.trim() }))}
                placeholder="127.0.0.1"
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Daemon Port</span>
              <input
                type="number"
                min={1}
                max={65535}
                value={draft.daemon_port}
                onChange={(e) =>
                  setDraft((prev) => ({
                    ...prev,
                    daemon_port: Math.max(1, Math.min(65535, Number(e.target.value) || 8420)),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Router Bind Host</span>
              <input
                type="text"
                value={draft.router_host}
                onChange={(e) => setDraft((prev) => ({ ...prev, router_host: e.target.value.trim() }))}
                placeholder="127.0.0.1"
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[var(--ch-muted)]">Router Port</span>
              <input
                type="number"
                min={1}
                max={65535}
                value={draft.router_port}
                onChange={(e) =>
                  setDraft((prev) => ({
                    ...prev,
                    router_port: Math.max(1, Math.min(65535, Number(e.target.value) || 8080)),
                  }))
                }
                className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-[var(--ch-muted)]">
              Allowed LAN Hostnames / IPs (optional — leave blank to allow any LAN IP/hostname)
            </span>
            <textarea
              rows={2}
              value={allowedHostsText}
              onChange={(e) => setAllowedHostsText(e.target.value)}
              placeholder={"192.168.1.50\nmy-rig.local"}
              className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </label>

          <div className="flex items-center gap-2 text-[11px] text-[var(--ch-warn)]">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>Restart daemon/router after changing bind addresses or ports.</span>
          </div>
        </div>
      </section>

      {/* 2. Tailscale */}
      <section className="ch-card rounded-xl p-5 space-y-3 text-xs">
        <div>
          <h2 className="font-semibold text-sm">Tailscale Serve</h2>
          <p className="text-[var(--ch-muted)] mt-0.5">
            Trust Tailscale Serve HTTPS identity headers from your local Tailscale proxy.
          </p>
        </div>

        <label className="flex items-start gap-2.5 p-3.5 rounded-lg ch-surface cursor-pointer">
          <input
            type="checkbox"
            checked={draft.tailscale_enabled}
            onChange={(e) => setDraft((prev) => ({ ...prev, tailscale_enabled: e.target.checked }))}
            style={{ accentColor: "var(--ch-accent)" }}
            className="mt-0.5"
          />
          <div className="flex-1 space-y-2">
            <div className="font-semibold">Enable Tailscale Serve HTTPS Identity</div>
            <input
              type="text"
              value={draft.tailscale_hostname ?? ""}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  tailscale_hostname: e.target.value.trim() || null,
                }))
              }
              placeholder="myrig.tail1234.ts.net"
              className="w-full max-w-md px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
          </div>
        </label>
      </section>

      {/* 3. Authentication & API Keys */}
      <section className="ch-card rounded-xl p-5 space-y-4 text-xs">
        <div>
          <h2 className="font-semibold text-sm flex items-center gap-1.5">
            <KeyRound className="w-4 h-4" style={{ color: "var(--ch-accent)" }} />
            Authentication &amp; API Keys
          </h2>
          <p className="text-[var(--ch-muted)] mt-0.5">
            Control-plane auth uses <code>CHASSIS_ADMIN_TOKEN</code> (always active; toggle
            enforcement below). Inference router keys are stored as SHA-256 hashes in{" "}
            <code>config/auth.yaml</code>.
          </p>
        </div>

        {/* Control-Plane Auth */}
        <div className="p-4 rounded-lg ch-surface space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="font-semibold flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5" style={{ color: "var(--ch-accent)" }} />
              Control-Plane / Web UI Auth (: {draft.daemon_port})
            </div>
            <span className="flex items-center gap-2">
              <span
                className={`px-2 py-0.5 rounded-full ${
                  authStatus?.admin_token_configured ? "ch-pill-ok" : "ch-surface"
                }`}
              >
                {authStatus?.admin_token_configured ? "Admin Token Active" : "Initializing"}
              </span>
              {authStatus?.authenticated_via === "session_cookie" && (
                <button
                  type="button"
                  onClick={() => void handleSignOut()}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md ch-btn text-[11px]"
                >
                  <LogOut className="w-3 h-3" />
                  Sign Out
                </button>
              )}
            </span>
          </div>

          {draft.lan_enabled && !requireRemoteAuth && (
            <div className="flex items-center gap-2 p-2.5 rounded-lg border ch-divider ch-pill-warn text-[11px]">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>
                Open LAN mode — anyone on your local network can control Chassis. Enable{" "}
                <strong>Require Auth for Remote / LAN</strong> below to require{" "}
                <code>CHASSIS_ADMIN_TOKEN</code>.
              </span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            <label className="flex items-start gap-2.5 p-2.5 rounded-lg border ch-divider cursor-pointer">
              <input
                type="checkbox"
                checked={requireRemoteAuth}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, require_remote_auth: e.target.checked }))
                }
                style={{ accentColor: "var(--ch-accent)" }}
                className="mt-0.5"
              />
              <div>
                <div className="font-medium">Require Auth for Remote / LAN</div>
                <div className="text-[11px] text-[var(--ch-muted)]">
                  Off by default. Enable to require <code>CHASSIS_ADMIN_TOKEN</code> (or browser session) for remote LAN access.
                </div>
              </div>
            </label>

            <label className="flex items-start gap-2.5 p-2.5 rounded-lg border ch-divider cursor-pointer">
              <input
                type="checkbox"
                checked={requireLocalAuth}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, require_local_auth: e.target.checked }))
                }
                style={{ accentColor: "var(--ch-accent)" }}
                className="mt-0.5"
              />
              <div>
                <div className="font-medium">Require Auth on Localhost</div>
                <div className="text-[11px] text-[var(--ch-muted)]">
                  Off by default. Enable to require <code>CHASSIS_ADMIN_TOKEN</code> (or browser session) even for <code>127.0.0.1</code> requests.
                </div>
              </div>
            </label>
          </div>

          <div className="p-2.5 rounded-lg border ch-divider space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0 flex-1">
                <div className="text-[11px] text-[var(--ch-muted)]">
                  Current <code>CHASSIS_ADMIN_TOKEN</code>
                </div>
                <code className="font-mono break-all text-xs">
                  {revealedAdminToken ?? "••••••••••••••••••••••••••••••••"}
                </code>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={loadingAdminToken || authStatus?.authenticated_via === "lan_open"}
                  onClick={() => void handleToggleRevealAdminToken()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ch-btn text-[11px] disabled:opacity-50"
                  title={
                    authStatus?.authenticated_via === "lan_open"
                      ? "Disabled over unauthenticated open LAN — view from localhost or enable remote auth and sign in"
                      : revealedAdminToken !== null
                        ? "Hide admin token"
                        : "Reveal admin token"
                  }
                >
                  {revealedAdminToken !== null ? (
                    <>
                      <EyeOff className="w-3 h-3" />
                      Hide
                    </>
                  ) : (
                    <>
                      <Eye className="w-3 h-3" />
                      Reveal
                    </>
                  )}
                </button>
                <button
                  type="button"
                  disabled={authStatus?.authenticated_via === "lan_open"}
                  onClick={() => void handleCopyAdminToken()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ch-btn text-[11px] disabled:opacity-50"
                  title={
                    authStatus?.authenticated_via === "lan_open"
                      ? "Disabled over unauthenticated open LAN — view from localhost or enable remote auth and sign in"
                      : "Copy CHASSIS_ADMIN_TOKEN to clipboard"
                  }
                >
                  {copiedKey === "admin-tok" ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                  Copy
                </button>
                <button
                  type="button"
                  disabled={authStatus?.authenticated_via === "lan_open"}
                  onClick={() => void handleSaveAdminToken({ generate: true })}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg ch-btn text-[11px] disabled:opacity-50"
                  title={
                    authStatus?.authenticated_via === "lan_open"
                      ? "Disabled over unauthenticated open LAN — rotate from localhost or enable remote auth and sign in"
                      : "Generate a new CHASSIS_ADMIN_TOKEN and invalidate other sessions"
                  }
                >
                  <RefreshCw className="w-3 h-3" />
                  Rotate
                </button>
              </div>
            </div>
            {authStatus?.authenticated_via === "lan_open" && (
              <p className="text-[11px] text-[var(--ch-muted)]">
                Reveal/Copy is disabled over unauthenticated open LAN. View the token from localhost or enable{" "}
                <strong>Require Auth for Remote / LAN</strong> and sign in.
              </p>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            <input
              type="password"
              disabled={authStatus?.authenticated_via === "lan_open"}
              value={customAdminToken}
              onChange={(e) => setCustomAdminToken(e.target.value)}
              placeholder="Set a specific CHASSIS_ADMIN_TOKEN..."
              className="flex-1 min-w-[200px] px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
            <button
              type="button"
              disabled={!customAdminToken.trim() || authStatus?.authenticated_via === "lan_open"}
              onClick={() => void handleSaveAdminToken({ token: customAdminToken.trim() })}
              className="px-3 py-1.5 rounded-lg ch-btn font-medium"
            >
              Set Custom
            </button>
          </div>
        </div>

        {/* Router Inference API Keys */}
        <div className="p-4 rounded-lg ch-surface space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="font-semibold">Inference Router API Keys (: {draft.router_port})</div>
            <span className={`px-2 py-0.5 rounded-full ${effectiveRouterAuth ? "ch-pill-ok" : "ch-surface"}`}>
              {effectiveRouterAuth ? "Bearer Key Required" : "Open (No API Key Required)"}
            </span>
          </div>

          <label className="flex items-start gap-2.5 p-2.5 rounded-lg border ch-divider cursor-pointer">
            <input
              type="checkbox"
              checked={effectiveRouterAuth}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, router_auth_enabled: e.target.checked }))
              }
              style={{ accentColor: "var(--ch-accent)" }}
              className="mt-0.5"
            />
            <div>
              <div className="font-medium">Require Bearer API Key on Inference Router</div>
              <div className="text-[11px] text-[var(--ch-muted)]">
                Uncheck to allow OpenAI / Anthropic clients on your LAN to connect without an API key.
                Click <strong>Save Network Settings</strong> to apply to <code>llama-swap.yaml</code>.
              </div>
            </div>
          </label>

          <div className="flex flex-wrap gap-2">
            <input
              type="password"
              value={customRouterKey}
              onChange={(e) => setCustomRouterKey(e.target.value)}
              placeholder="Optional custom API key (leave blank to auto-generate)..."
              className="flex-1 min-w-[200px] px-2.5 py-1.5 rounded-lg ch-btn font-mono"
            />
            <button
              type="button"
              onClick={() => handleAddRouterKey(customRouterKey)}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg ch-btn-primary font-medium"
            >
              <Plus className="w-3.5 h-3.5" />
              {customRouterKey.trim() ? "Add Key" : "Generate Key"}
            </button>
          </div>

          {revealedRouterKey && (
            <div className="p-2.5 rounded-lg border ch-divider flex items-center justify-between gap-2 ch-pill-ok">
              <div className="min-w-0">
                <div className="text-[11px] font-semibold">New Router API Key (copy now — stored hashed):</div>
                <code className="font-mono break-all">{revealedRouterKey}</code>
              </div>
              <button
                type="button"
                onClick={() => copyText("router-key", revealedRouterKey)}
                className="p-1.5 rounded-lg ch-btn shrink-0"
              >
                {copiedKey === "router-key" ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </div>
          )}

          {clientRouterKeys.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-[11px] text-[var(--ch-muted)]">
                Active Client Keys in <code>config/auth.yaml</code> ({clientRouterKeys.length}):
              </div>
              {clientRouterKeys.map((k) => (
                <div
                  key={k.hash_prefix}
                  className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg border ch-divider"
                >
                  <code className="font-mono text-[11px]">{k.hash_prefix}...</code>
                  <button
                    type="button"
                    onClick={() => handleDeleteRouterKey(k.hash_prefix)}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded ch-btn text-[11px] text-[var(--ch-err)]"
                  >
                    <Trash2 className="w-3 h-3" />
                    Revoke
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
