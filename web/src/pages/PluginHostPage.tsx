import type { PluginDescriptor } from "../types/chassis";

interface PluginHostPageProps {
  plugin: PluginDescriptor;
}

export function PluginHostPage({ plugin }: PluginHostPageProps) {
  const isFirstParty = plugin.mount_mode === "proxy_first_party";
  // For first-party proxied plugins, Chassis strips Authorization/Cookie headers server-side.
  // For third-party sandboxed_iframe plugins, never grant allow-same-origin so parent tokens stay isolated.
  const iframeSrc = isFirstParty
    ? `/plugins/${encodeURIComponent(plugin.id)}/`
    : (plugin.iframe_src || plugin.route);
  const sandboxAttr = isFirstParty
    ? "allow-scripts allow-same-origin allow-forms allow-downloads"
    : "allow-scripts allow-forms allow-downloads";

  return (
    <div className="space-y-4 h-full flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">{plugin.name}</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5">
            v{plugin.version} · Permissions:{" "}
            {plugin.permissions.length ? plugin.permissions.join(", ") : "none"}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span
            className={`px-2.5 py-1 rounded-full font-medium ${
              isFirstParty ? "ch-pill-ok" : "ch-pill-warn"
            }`}
          >
            {isFirstParty ? "First-party proxy (auth stripped)" : "Sandboxed iframe (isolated)"}
          </span>
          <span className="px-2.5 py-1 rounded-full font-mono ch-surface text-[var(--ch-muted)]">
            {iframeSrc}
          </span>
        </div>
      </div>

      <div className="ch-card rounded-xl overflow-hidden flex-1 min-h-[540px]">
        <iframe
          title={plugin.name}
          src={iframeSrc}
          referrerPolicy="no-referrer"
          className="w-full h-full min-h-[540px] border-0"
          sandbox={sandboxAttr}
        />
      </div>
    </div>
  );
}
