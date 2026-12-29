import { useMemo, useState } from "react";
import { Check, Loader2, Pencil, Play, Plus, Search, Square, Star, Trash2, Unlink } from "lucide-react";
import type { ApiRole, EngineSummary, HardwareProfile, MatrixRow, ModelArtifact, RolesConfig, RouterStatus, RunConfig, SettingsConfig } from "../types/chassis";
import { estimateClientMemory, findRoleByTag, fmtCtx, ROLE_PALETTE } from "../utils/format";
import { ConfigCard } from "../components/ConfigCard";
import { MemoryBar } from "../components/MemoryBar";

interface LaunchpadPageProps {
  configs: RunConfig[];
  artifacts: ModelArtifact[];
  engines: EngineSummary[];
  hardware: HardwareProfile | null;
  settings: SettingsConfig;
  roles: RolesConfig | null;
  routerStatus: RouterStatus | null;
  matrixRows: MatrixRow[];
  onInspectConfig: (configId: string, tab: "overview" | "modify" | "test" | "connect") => void;
  onToggleStar: (config: RunConfig) => void;
  onDuplicateConfig: (config: RunConfig) => void;
  onToggleLaunch: (config: RunConfig, currentlyLoaded: boolean) => void;
  onToggleLaunchRole?: (role: ApiRole, bound: RunConfig, currentlyLoaded: boolean) => void;
  onGoToModels: () => void;
  onPinToRole?: (roleId: string, configId: string) => Promise<void>;
  onUnpinRole?: (roleId: string) => Promise<void>;
  onCreateRole?: (role: ApiRole) => Promise<void>;
  onUpdateRole?: (role: ApiRole) => Promise<void>;
  onDeleteRole?: (roleId: string) => Promise<void>;
  onToast?: (msg: string) => void;
}

export function LaunchpadPage(props: LaunchpadPageProps) {
  const { configs, artifacts, engines, hardware, roles, routerStatus, matrixRows } = props;
  const [tagFilter, setTagFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [swapTag, setSwapTag] = useState<Record<string, string>>({});
  const [swapSearch, setSwapSearch] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [roleForm, setRoleForm] = useState<{ isNew: boolean; role: ApiRole } | null>(null);
  const [roleFormError, setRoleFormError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);

  const apiRoles = roles?.roles ?? [];
  const modelStates = routerStatus?.live.model_states ?? {};
  const gpus = hardware?.gpus ?? [];
  const targetRam = hardware?.host_memory.ram_usable_mib ?? 65536;
  const { roleTags, customTags, allTags } = useMemo(() => {
    const rTags = apiRoles.map((r) => r.id);
    const rTagSet = new Set(rTags.map((t) => t.toLowerCase()));
    const cTags = [...new Set(configs.flatMap((c) => c.tags ?? []))]
      .filter((t) => !rTagSet.has(t.toLowerCase()))
      .sort();
    return { roleTags: rTags, customTags: cTags, allTags: [...rTags, ...cTags] };
  }, [apiRoles, configs]);
  const rolesFor = (cid: string) => apiRoles.filter((r) => r.config_id === cid);

  const helpers = (config: RunConfig) => {
    const artifact = artifacts.find((a) => a.artifact_id === config.artifact_id);
    const poolVram = config.placement.gpus.reduce((acc, b) => acc + (gpus.find((x) => x.pool === b.pool || x.gpu_uuid === b.gpu_uuid)?.vram_usable_mib ?? 24576), 0) || gpus[0]?.vram_usable_mib || 24576;
    const eng = engines.find((e) => e.id === config.engine_component);
    const memorySim = estimateClientMemory(artifact, config, poolVram, targetRam, eng);
    const st = modelStates[config.config_id];
    const isLoaded = st === "ready" || st === "running";
    const isLoading = st === "starting" || st === "loading";
    const rows = matrixRows.filter((r) => r.source !== "community" && r.engine === config.engine_component && (artifact?.sha256 ? r.artifact_sha256 === artifact.sha256 : true));
    return { artifact, memorySim, isLoaded, isLoading, measuredDecodeTps: rows.length ? Math.max(...rows.map((r) => Number(r.decode_tps ?? 0))) : null };
  };

  const renderCard = (config: RunConfig) => {
    const h = helpers(config);
    return <ConfigCard key={config.config_id} config={config} pinnedRoles={rolesFor(config.config_id)} allRoles={apiRoles} artifact={h.artifact} memorySim={h.memorySim} isLoaded={h.isLoaded} isLoading={h.isLoading} measuredDecodeTps={h.measuredDecodeTps} onInspect={props.onInspectConfig} onToggleStar={props.onToggleStar} onDuplicate={props.onDuplicateConfig} onToggleLaunch={props.onToggleLaunch} />;
  };

  const doPin = async (roleId: string, configId: string) => {
    if (!props.onPinToRole) return;
    setBusy(`${roleId}:${configId}`);
    try { await props.onPinToRole(roleId, configId); } catch (e) { props.onToast?.(`Pin failed: ${e instanceof Error ? e.message : String(e)}`); } finally { setBusy(null); }
  };
  const doUnpin = async (roleId: string) => {
    if (!props.onUnpinRole) return;
    setBusy(`unpin:${roleId}`);
    try { await props.onUnpinRole(roleId); } catch (e) { props.onToast?.(`Unpin failed: ${e instanceof Error ? e.message : String(e)}`); } finally { setBusy(null); }
  };
  const copy = async (v: string) => { try { await navigator.clipboard.writeText(v); props.onToast?.(`Copied ${v}`); } catch { props.onToast?.("Could not copy"); } };
  const updateRoleForm = (patch: Partial<ApiRole>) => setRoleForm((prev) => prev ? { ...prev, role: { ...prev.role, ...patch } } : prev);
  const openNewRole = () => { setRoleFormError(null); setRoleForm({ isNew: true, role: { id: "", label: "", color: ROLE_PALETTE[apiRoles.length % ROLE_PALETTE.length], desc: "", config_id: null } }); };
  const openEditRole = (role: ApiRole) => { setRoleFormError(null); setRoleForm({ isNew: false, role: { ...role } }); };
  const submitRoleForm = async () => {
    if (!roleForm) return;
    try { await (roleForm.isNew ? props.onCreateRole?.(roleForm.role) : props.onUpdateRole?.(roleForm.role)); setRoleForm(null); setRoleFormError(null); }
    catch (err) { const msg = err instanceof Error ? err.message : String(err); setRoleFormError(msg); props.onToast?.(`Save role failed: ${msg}`); }
  };

  const filteredConfigs = configs.filter((c) => {
    if (tagFilter === "starred" && !c.starred) return false;
    if (tagFilter !== "all" && tagFilter !== "starred" && !(c.tags ?? []).some((t) => t.toLowerCase() === tagFilter.toLowerCase())) return false;
    const q = search.trim().toLowerCase();
    if (q && !`${c.display_name ?? ""} ${c.config_id} ${c.engine_component} ${(c.tags ?? []).join(" ")}`.toLowerCase().includes(q)) return false;
    return true;
  });

  const roleFormEnabled = configs.filter((c) => c.enabled);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Launchpad</h1>
          <p className="text-xs text-[var(--ch-muted)] mt-0.5 max-w-2xl">API Roles are launchable client endpoints (<code>model: &lt;role.id&gt;</code>); Configs are the concrete runnable setups behind them. Pin a Config to a Role to serve it, or launch any Config directly.</p>
        </div>
        <div className="flex gap-2">
          <button type="button" onClick={openNewRole} className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn-primary"><Plus className="w-3.5 h-3.5" /> New API Role</button>
          <button type="button" onClick={props.onGoToModels} className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ch-btn"><Plus className="w-3.5 h-3.5" /> New Config</button>
        </div>
      </div>

      {/* API Roles */}
      <section className="space-y-3">
        <h2 className="text-sm font-semibold tracking-tight">API Roles <span className="text-xs text-[var(--ch-muted)]">{apiRoles.length}</span></h2>
        {apiRoles.length === 0 ? (
          <div className="ch-card rounded-xl p-8 text-center text-xs text-[var(--ch-muted)]">No API Roles yet. Create one to get a launchable client endpoint.</div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(360px,1fr))] gap-3.5">
            {apiRoles.map((role) => {
              const bound = role.config_id ? configs.find((c) => c.config_id === role.config_id) : undefined;
              const h = bound ? helpers(bound) : null;
              const tag = swapTag[role.id] ?? "all";
              const q = (swapSearch[role.id] ?? "").trim().toLowerCase();
              const roleIdLower = role.id.toLowerCase();
              const swapCandidates = configs
                .filter(
                  (c) =>
                    c.enabled &&
                    c.config_id !== role.config_id &&
                    (tag === "all" || (c.tags ?? []).some((t) => t.toLowerCase() === tag.toLowerCase())) &&
                    (!q || `${c.display_name ?? ""} ${c.config_id} ${c.engine_component} ${(c.tags ?? []).join(" ")}`.toLowerCase().includes(q)),
                )
                .sort((a, b) => {
                  const aMatches = (a.tags ?? []).some((t) => t.toLowerCase() === roleIdLower) ? 1 : 0;
                  const bMatches = (b.tags ?? []).some((t) => t.toLowerCase() === roleIdLower) ? 1 : 0;
                  if (aMatches !== bMatches) return bMatches - aMatches;
                  if (a.starred !== b.starred) return a.starred ? -1 : 1;
                  return (a.display_name || a.config_id).localeCompare(b.display_name || b.config_id);
                });
              return (
                <article key={role.id} className="ch-card rounded-xl overflow-hidden flex flex-col" style={{ borderTop: `3px solid ${role.color}` }}>
                  <div
                    className="px-4 py-3 border-b ch-divider space-y-1"
                    style={{ backgroundColor: `color-mix(in srgb, ${role.color} 6%, transparent)` }}
                  >
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: role.color }} />
                      <h3 className="text-sm font-semibold">{role.label}</h3>
                      <button
                        type="button"
                        onClick={() => void copy(role.id)}
                        className="px-2 py-0.5 rounded-md font-mono text-xs transition"
                        style={{
                          backgroundColor: `color-mix(in srgb, ${role.color} 14%, transparent)`,
                          border: `1px solid color-mix(in srgb, ${role.color} 32%, transparent)`,
                          color: role.color,
                        }}
                        title="Copy API role id"
                      >
                        API: {role.id}
                      </button>
                      <span className="ml-auto flex gap-1">
                        <button type="button" aria-label={`Edit ${role.label}`} onClick={() => openEditRole(role)} className="p-1.5 rounded-lg ch-btn-ghost"><Pencil className="w-3.5 h-3.5" /></button>
                        <button type="button" aria-label={`Delete ${role.label}`} onClick={() => setConfirmDelete(role.id)} className="p-1.5 rounded-lg ch-btn-ghost text-[var(--ch-err)]"><Trash2 className="w-3.5 h-3.5" /></button>
                      </span>
                    </div>
                    {role.desc && <div className="text-xs text-[var(--ch-muted)]">{role.desc}</div>}
                  </div>
                  <div className="p-4 space-y-3 flex-1 flex flex-col">
                  {confirmDelete === role.id && (
                    <div className="flex items-center gap-2 text-xs"><span>Delete role {role.id}?</span><button type="button" className="ch-btn-primary px-2 py-1 rounded-lg" onClick={() => { void props.onDeleteRole?.(role.id); setConfirmDelete(null); }}>Delete</button><button type="button" className="ch-btn px-2 py-1 rounded-lg" onClick={() => setConfirmDelete(null)}>Cancel</button></div>
                  )}
                  {bound && h ? (
                    <>
                      <div className="text-xs space-y-1">
                        <div className="font-medium">{bound.display_name || bound.config_id} <span className="text-[var(--ch-muted)]">{h.artifact?.quant ?? h.artifact?.format.toUpperCase() ?? ""} · {bound.engine_component} · {fmtCtx(bound.runtime.n_ctx)} · {Math.max(1, bound.placement.gpus.length)} GPU{bound.placement.gpus.length > 1 ? "s" : ""}{h.measuredDecodeTps != null ? ` · ${h.measuredDecodeTps.toFixed(0)} t/s` : ""}</span></div>
                        <MemoryBar sim={h.memorySim} compact />
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button type="button" disabled={h.isLoading} onClick={() => props.onToggleLaunchRole ? props.onToggleLaunchRole(role, bound, h.isLoaded) : props.onToggleLaunch(bound, h.isLoaded)} className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold ${h.isLoading ? "ch-pill-warn" : h.isLoaded ? "ch-btn-running" : "ch-btn-primary"}`}>{h.isLoading ? <Loader2 className="w-3 h-3 animate-spin" /> : h.isLoaded ? <Square className="w-3 h-3 fill-current" /> : <Play className="w-3 h-3 fill-current" />}{h.isLoading ? "Loading…" : h.isLoaded ? "Stop" : "Launch"}</button>
                        <button type="button" onClick={() => props.onInspectConfig(bound.config_id, "modify")} className="px-3 py-1.5 rounded-lg text-xs ch-btn">Inspect / Modify</button>
                        <button type="button" onClick={() => props.onInspectConfig(bound.config_id, "test")} className="px-3 py-1.5 rounded-lg text-xs ch-btn">Quick Test</button>
                        <button type="button" disabled={busy === `unpin:${role.id}`} onClick={() => void doUnpin(role.id)} className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs ch-btn"><Unlink className="w-3 h-3" /> Unpin</button>
                      </div>
                    </>
                  ) : null}
                  <div className="space-y-2 pt-2 border-t ch-divider mt-auto">
                    <div className="text-xs font-medium">{bound ? "Swap Config" : "Pin a Config"}</div>
                    <div className="flex gap-2">
                      <select value={tag} onChange={(e) => setSwapTag((p) => ({ ...p, [role.id]: e.target.value }))} className="rounded-lg border px-2 py-1.5 text-xs ch-btn" aria-label={`Filter swap candidates for ${role.id} by tag`}>
                        <option value="all">All tags</option>
                        {allTags.map((t) => <option key={t} value={t}>#{t}</option>)}
                      </select>
                      <label className="flex items-center gap-1 flex-1 rounded-lg border px-2 ch-btn"><Search className="w-3 h-3 text-[var(--ch-muted)]" /><input value={swapSearch[role.id] ?? ""} onChange={(e) => setSwapSearch((p) => ({ ...p, [role.id]: e.target.value }))} placeholder="Search Configs…" className="bg-transparent outline-none text-xs w-full py-1.5" /></label>
                    </div>
                    <div className="space-y-1.5 max-h-44 overflow-y-auto">
                      {swapCandidates.slice(0, 8).map((c) => (
                        <div key={c.config_id} className="flex items-center gap-2 rounded-lg border ch-divider p-2 text-xs">
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="font-medium truncate">{c.display_name || c.config_id}</div>
                            <div className="flex items-center gap-1 flex-wrap text-[11px] text-[var(--ch-muted)]">
                              <span className="truncate">{c.engine_component} · {fmtCtx(c.runtime.n_ctx)}</span>
                              {(c.tags ?? []).map((t) => {
                                const matched = findRoleByTag(apiRoles, t);
                                return (
                                  <span
                                    key={t}
                                    className="px-1.5 py-0.2 rounded font-mono text-[10px] border"
                                    style={
                                      matched
                                        ? {
                                            borderColor: `color-mix(in srgb, ${matched.color} 45%, transparent)`,
                                            backgroundColor: `color-mix(in srgb, ${matched.color} 7%, transparent)`,
                                            color: matched.color,
                                          }
                                        : {
                                            borderColor: "var(--ch-border)",
                                            color: "var(--ch-muted)",
                                          }
                                    }
                                  >
                                    #{t}
                                  </span>
                                );
                              })}
                            </div>
                          </div>
                          <button type="button" disabled={busy === `${role.id}:${c.config_id}`} onClick={() => void doPin(role.id, c.config_id)} className="px-2 py-1 rounded-lg ch-btn-primary shrink-0 font-medium">{busy === `${role.id}:${c.config_id}` ? "Swapping…" : bound ? "Swap In" : "Pin"}</button>
                        </div>
                      ))}
                      {swapCandidates.length === 0 && <p className="text-xs text-[var(--ch-muted)]">{bound ? "No enabled Configs match." : "No enabled Configs to pin."}</p>}
                    </div>
                  </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Saved Configs */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold tracking-tight">Saved Configs <span className="text-xs text-[var(--ch-muted)]">{filteredConfigs.length}</span></h2>
          <label className="flex items-center gap-1.5 rounded-lg border px-2 ch-btn"><Search className="w-3.5 h-3.5 text-[var(--ch-muted)]" /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search Configs…" className="bg-transparent outline-none text-xs py-1.5 w-48" /></label>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {([["all", "All"], ["starred", "Starred"]] as [string, string][]).map(([id, label]) => {
            const active = tagFilter === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTagFilter(id)}
                className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-full text-xs font-medium border transition ${active ? "ch-card text-[var(--ch-fg)]" : "border-transparent text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"}`}
                style={active ? { borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))" } : undefined}
              >
                {id === "starred" && <Star className="w-3 h-3" style={active ? { color: "var(--ch-accent)" } : undefined} />}
                {label}
              </button>
            );
          })}
          {roleTags.map((id) => {
            const matched = findRoleByTag(apiRoles, id);
            const active = tagFilter.toLowerCase() === id.toLowerCase();
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTagFilter(id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium font-mono border transition"
                style={
                  active && matched
                    ? {
                        borderColor: `color-mix(in srgb, ${matched.color} 60%, transparent)`,
                        backgroundColor: `color-mix(in srgb, ${matched.color} 12%, var(--ch-card))`,
                        color: matched.color,
                      }
                    : matched
                      ? {
                          borderColor: `color-mix(in srgb, ${matched.color} 30%, transparent)`,
                          color: "var(--ch-muted)",
                        }
                      : undefined
                }
                title={matched ? `Filter Configs tagged #${id} (${matched.label} role)` : undefined}
              >
                {matched && <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ backgroundColor: matched.color }} />}
                #{id}
              </button>
            );
          })}
          {customTags.map((id) => {
            const active = tagFilter.toLowerCase() === id.toLowerCase();
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTagFilter(id)}
                className={`inline-flex items-center gap-1 px-3 py-1.5 rounded-full text-xs font-medium font-mono border transition ${active ? "ch-card text-[var(--ch-fg)]" : "border ch-divider text-[var(--ch-muted)] hover:text-[var(--ch-fg)]"}`}
                style={active ? { borderColor: "color-mix(in srgb, var(--ch-accent) 55%, var(--ch-border))" } : undefined}
              >
                #{id}
              </button>
            );
          })}
        </div>
        {filteredConfigs.length === 0 ? (
          <div className="ch-card rounded-xl p-8 text-center text-xs text-[var(--ch-muted)]">No Configs match. Create one from Models.</div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3.5">{filteredConfigs.map(renderCard)}</div>
        )}
      </section>

      {roleForm && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" onClick={(e) => { if (e.target === e.currentTarget) setRoleForm(null); }}>
          <form className="w-full max-w-md ch-card rounded-xl p-5 space-y-3 text-xs" style={{ backgroundColor: "var(--ch-card)" }} onSubmit={(e) => { e.preventDefault(); void submitRoleForm(); }}>
            <h3 className="text-sm font-semibold">{roleForm.isNew ? "New API Role" : "Edit API Role"}</h3>
            {roleFormError && <p role="alert" className="rounded-lg px-2.5 py-2 ch-pill-err">{roleFormError}</p>}
            <label className="block space-y-1"><span className="text-[var(--ch-muted)]">ID</span><input required disabled={!roleForm.isNew} value={roleForm.role.id} onChange={(e) => updateRoleForm({ id: e.target.value.trim().toLowerCase().replace(/\s+/g, "-") })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn font-mono" /></label>
            <label className="block space-y-1"><span className="text-[var(--ch-muted)]">Label</span><input required value={roleForm.role.label} onChange={(e) => updateRoleForm({ label: e.target.value })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn" /></label>
            <div className="space-y-1.5">
              <span className="text-[var(--ch-muted)]">Color</span>
              <div className="flex items-center gap-1.5 flex-wrap">
                {ROLE_PALETTE.map((swatch) => (
                  <button
                    key={swatch}
                    type="button"
                    aria-label={`Select color ${swatch}`}
                    onClick={() => updateRoleForm({ color: swatch })}
                    className="w-6 h-6 rounded-full border-2 transition"
                    style={{
                      backgroundColor: swatch,
                      borderColor: roleForm.role.color.toLowerCase() === swatch ? "var(--ch-fg)" : "transparent",
                    }}
                  />
                ))}
                <input type="color" aria-label="Custom role color" value={roleForm.role.color} onChange={(e) => updateRoleForm({ color: e.target.value })} className="w-8 h-6 rounded cursor-pointer bg-transparent" />
              </div>
            </div>
            <label className="block space-y-1"><span className="text-[var(--ch-muted)]">Description</span><input value={roleForm.role.desc} onChange={(e) => updateRoleForm({ desc: e.target.value })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn" /></label>
            <label className="block space-y-1"><span className="text-[var(--ch-muted)]">Initial Config (optional)</span><select value={roleForm.role.config_id ?? ""} onChange={(e) => updateRoleForm({ config_id: e.target.value || null })} className="w-full px-2.5 py-1.5 rounded-lg ch-btn"><option value="">Unpinned</option>{roleFormEnabled.map((c) => <option key={c.config_id} value={c.config_id}>{c.display_name || c.config_id}</option>)}</select></label>
            <div className="flex justify-end gap-2 pt-1"><button type="button" onClick={() => setRoleForm(null)} className="px-3 py-1.5 rounded-lg ch-btn">Cancel</button><button type="submit" className="px-3 py-1.5 rounded-lg ch-btn-primary font-medium inline-flex items-center gap-1"><Check className="w-3 h-3" /> Save Role</button></div>
          </form>
        </div>
      )}
    </div>
  );
}
