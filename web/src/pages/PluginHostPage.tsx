import type { PluginDescriptor } from "../types/chassis";

interface PluginHostPageProps {
  plugin: PluginDescriptor;
}

export function PluginHostPage({ plugin }: PluginHostPageProps) {
  const isFirstParty = plugin.mount_mode === "proxy_first_party";
  const iframeSrc = isFirstParty ? `/plugins/${plugin.id}/` : plugin.route;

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
        <span className="px-2.5 py-1 rounded-full text-xs font-mono ch-surface text-[var(--ch-muted)]">
          {plugin.mount_mode} · {iframeSrc}
        </span>
      </div>

      <div className="ch-card rounded-xl overflow-hidden flex-1 min-h-[540px]">
        <iframe
          title={plugin.name}
          src={iframeSrc}
          className="w-full h-full min-h-[540px] border-0"
          sandbox={
            isFirstParty
              ? "allow-scripts allow-same-origin allow-forms allow-downloads"
              : "allow-scripts allow-forms"
          }
        />
      </div>
    </div>
  );
}
