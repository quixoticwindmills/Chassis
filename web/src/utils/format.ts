import type {
  ArtifactFormat,
  EngineSummary,
  MatrixRow,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  ApiRole,
  BenchmarkMatrixRow,
  RunConfig,
} from "../types/chassis";

export function normalizeArtifactHash(value?: string | null): string {
  return String(value ?? "").trim().toLowerCase().replace(/^sha256:/, "");
}

export function artifactMatchesMatrixRow(artifact: ModelArtifact, row: BenchmarkMatrixRow): boolean {
  const rowHash = String(row.artifact_sha256 ?? "").trim();
  if (rowHash) {
    const normRow = normalizeArtifactHash(rowHash);
    if (normalizeArtifactHash(artifact.sha256) && normalizeArtifactHash(artifact.sha256) === normRow) return true;
    if (normalizeArtifactHash(artifact.artifact_id) && normalizeArtifactHash(artifact.artifact_id) === normRow) return true;
    return rowHash === artifact.artifact_id;
  }
  return row.model === artifact.name || String(row.model ?? "").startsWith(`${artifact.name} (`);
}

export function resolveArtifactForMatrixRow(
  row: BenchmarkMatrixRow,
  artifacts: ModelArtifact[],
): ModelArtifact | undefined {
  return artifacts.find((a) => artifactMatchesMatrixRow(a, row));
}

export function fmtGiB(mib: number): string {
  const gib = mib / 1024;
  return gib >= 100 ? gib.toFixed(0) : gib.toFixed(1);
}

export function fmtBytesGiB(bytes: number): string {
  return (bytes / (1024 * 1024 * 1024)).toFixed(1);
}

export function fmtBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

export function isActiveStatus(status: string): boolean {
  return ["queued", "pending", "running", "downloading", "installing", "starting"].includes(
    status.toLowerCase(),
  );
}

export function statusPillClass(status: string): string {
  const s = status.toLowerCase();
  if (s === "completed" || s === "done" || s === "succeeded" || s === "pass") return "ch-pill-ok";
  if (s === "failed" || s === "error" || s === "cancelled" || s === "fail") return "ch-pill-err";
  if (isActiveStatus(s)) return "ch-pill-warn";
  return "ch-surface";
}

export function placementBadge(config: RunConfig): string {
  const gpus = config.placement.gpus;
  if (gpus.length > 1) return `${gpus.length}× GPU`;
  if (gpus.length === 1) return gpus[0].pool.toUpperCase();
  return "Auto";
}

export function shortEngine(comp: string): string {
  if (!comp.includes(":")) return comp;
  const [family, variant] = comp.split(":", 2);
  return variant === "baseline" ? family : variant;
}

export function fmtCtx(nCtx: number): string {
  return nCtx >= 1024 ? `${Math.round(nCtx / 1024)}K` : String(nCtx);
}

export function tempColor(tempC: number | null | undefined, warnC: number, critC: number): string {
  if (tempC == null) return "var(--ch-muted)";
  if (tempC >= critC) return "var(--ch-err)";
  if (tempC >= warnC) return "var(--ch-warn)";
  return "var(--ch-success)";
}

export function tempLabel(tempC: number | null | undefined, warnC: number, critC: number): string {
  if (tempC == null) return "—";
  if (tempC >= critC) return "Hot";
  if (tempC >= warnC) return "Warm";
  return "Cool";
}

export interface RoleColorToken {
  id: string;
  label: string;
  cssVar: string;
  fallbackHex: string;
}

export const ROLE_COLOR_TOKENS: readonly RoleColorToken[] = [
  { id: "steel", label: "Steel Blue", cssVar: "var(--role-steel)", fallbackHex: "#5b9bd5" },
  { id: "copper", label: "Muted Copper", cssVar: "var(--role-copper)", fallbackHex: "#c98a4b" },
  { id: "teal", label: "Petrol Teal", cssVar: "var(--role-teal)", fallbackHex: "#3da5a0" },
  { id: "plum", label: "Reddish Plum", cssVar: "var(--role-plum)", fallbackHex: "#c46885" },
  { id: "sage", label: "Mineral Sage", cssVar: "var(--role-sage)", fallbackHex: "#7ea878" },
  { id: "clay", label: "Terracotta Clay", cssVar: "var(--role-clay)", fallbackHex: "#cc7070" },
  { id: "violet", label: "Muted Violet", cssVar: "var(--role-violet)", fallbackHex: "#9b82d6" },
  { id: "pewter", label: "Cool Pewter", cssVar: "var(--role-pewter)", fallbackHex: "#8b9ab0" },
] as const;

export const ROLE_PALETTE = ROLE_COLOR_TOKENS.map((t) => t.id);

export function resolveRoleColor(color: string | null | undefined): string {
  const raw = (color ?? "").trim();
  if (!raw) return "var(--role-pewter)";
  const lower = raw.toLowerCase();
  if (lower === "mauve") return "var(--role-mauve)";
  const token = ROLE_COLOR_TOKENS.find((t) => t.id === lower);
  return token ? token.cssVar : raw;
}

export function roleColorToHex(color: string | null | undefined): string {
  const raw = (color ?? "").trim();
  const lower = raw.toLowerCase();
  if (lower === "mauve") return "#c9799b";
  const token = ROLE_COLOR_TOKENS.find((t) => t.id === lower);
  if (token) return token.fallbackHex;
  if (/^#[0-9a-fA-F]{6}$/.test(raw)) return raw;
  return "#5b9bd5";
}

export function dedupeTags(rawTags: Iterable<string | null | undefined>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of rawTags) {
    const tag = String(raw ?? "").trim();
    if (!tag) continue;
    const key = tag.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(tag);
    }
  }
  return out;
}

export function findRoleByTag(roles: ApiRole[], tag: string): ApiRole | undefined {
  const norm = tag.trim().toLowerCase();
  if (!norm) return undefined;
  return roles.find((r) => r.id.toLowerCase() === norm);
}

export function findApiRole(roles: ApiRole[], roleId: string | null | undefined): ApiRole {
  const found = roles.find((r) => r.id === roleId);
  return (
    found ?? {
      id: "unassigned",
      label: "Unassigned",
      color: "pewter",
      desc: "Configs not yet pinned to an API Role",
      config_id: null,
    }
  );
}
export const findRole = findApiRole;

export function kvBitsForQuant(quantName: string, engine?: EngineSummary): number {
  const key = quantName.trim().toLowerCase();
  if (engine?.memory) {
    const bitsRaw = engine.memory.kv_bits_per_element ?? {};
    const aliasesRaw = engine.memory.kv_aliases ?? {};
    const bitsLower: Record<string, number> = {};
    for (const [k, v] of Object.entries(bitsRaw)) {
      bitsLower[k.trim().toLowerCase()] = v;
    }
    const aliasesLower: Record<string, string> = {};
    for (const [k, v] of Object.entries(aliasesRaw)) {
      aliasesLower[k.trim().toLowerCase()] = v.trim().toLowerCase();
    }
    if (key in bitsLower) return bitsLower[key];
    const mapped = aliasesLower[key];
    if (mapped && mapped in bitsLower) return bitsLower[mapped];
  }
  if (key.startsWith("f32") || key.startsWith("fp32")) return 32.0;
  if (key === "f16" || key === "fp16" || key === "bf16") return 16.0;
  if (key.includes("fp8") || key.includes("int8") || key.includes("q8")) return 8.5;
  if (key.includes("q4") || key.includes("nvfp4") || key.includes("iq4")) return 4.5;
  return 8.5;
}

export function kvOptionsForEngine(engine?: EngineSummary): string[] {
  const keys = Object.keys(engine?.memory?.kv_bits_per_element ?? {});
  if (keys.length > 0) return keys;
  return ["f16", "bf16", "fp8", "int8", "q8_0", "q4_0"];
}

export function defaultKvQuantForEngine(engine?: EngineSummary): string {
  return engine?.memory?.kv_default || "q8_0";
}

export function hfExtensionsFromEngines(engines: EngineSummary[]): string[] {
  const exts = new Set<string>();
  for (const engine of engines) {
    for (const rule of engine.accepts ?? []) {
      for (const ext of rule.detect?.extensions ?? []) {
        const norm = ext.trim().toLowerCase();
        if (norm) exts.add(norm.startsWith(".") ? norm : `.${norm}`);
      }
    }
  }
  if (exts.size === 0) {
    return [".gguf", ".basalt"];
  }
  return [...exts];
}

export function estimateClientMemory(
  artifact: ModelArtifact | undefined,
  config: RunConfig,
  poolVramMib: number,
  targetRamMib: number,
  engine?: EngineSummary,
): MemorySimulation {
  const weightsMib = artifact ? Math.max(1, Math.round(artifact.size_bytes / (1024 * 1024))) : 8192;
  const rawAttnLayers = artifact?.metadata?.attention_layer_count;
  const nLayer =
    typeof rawAttnLayers === "number" && rawAttnLayers > 0
      ? rawAttnLayers
      : (artifact?.n_layer ?? 32);
  const nHeadKv = artifact?.n_head_kv ?? 8;
  const headDim = artifact?.head_dim ?? 128;

  const kvBytesPerToken =
    nLayer *
    nHeadKv *
    headDim *
    ((kvBitsForQuant(config.runtime.kv_quant.k, engine) + kvBitsForQuant(config.runtime.kv_quant.v, engine)) / 8.0);

  const nCtx = Math.max(1, Math.round(config.runtime.n_ctx));
  let effTokens = nCtx;
  const rawRatio = artifact?.metadata?.effective_kv_ratio;
  const rawSwa = artifact?.metadata?.sliding_window;
  if (typeof rawRatio === "number" && rawRatio > 0 && rawRatio < 1) {
    const window = typeof rawSwa === "number" && rawSwa > 0 ? rawSwa : 2048;
    if (nCtx > window) {
      effTokens = rawRatio * nCtx + (1 - rawRatio) * window;
    }
  }

  const parallel = Math.max(1, Math.round(config.runtime.parallel));
  const kvCacheMib = Math.max(
    1,
    Math.round((kvBytesPerToken * effTokens * parallel) / (1024 * 1024)),
  );
  const computeOverheadMib = Math.max(512, Math.min(2048, Math.round(weightsMib * 0.05) + 384));

  const offload = config.placement.offload_strategy;
  let vramWeights = weightsMib;
  let estimatedVram: number;
  let estimatedRam: number;

  if (offload === "vram_only") {
    estimatedVram = weightsMib + kvCacheMib + computeOverheadMib;
    estimatedRam = 512;
  } else if (offload === "moe_ram_offload") {
    const excess = Math.max(0, weightsMib + kvCacheMib + computeOverheadMib - Math.floor(poolVramMib * 0.92));
    const offloadedRam = Math.min(Math.floor(weightsMib * 0.75), Math.max(excess, Math.floor(weightsMib * 0.25)));
    vramWeights = Math.max(1024, weightsMib - offloadedRam);
    estimatedVram = vramWeights + kvCacheMib + computeOverheadMib;
    estimatedRam = offloadedRam + 1024;
  } else {
    vramWeights = Math.min(weightsMib, Math.max(2048, Math.floor(poolVramMib * 0.55)));
    estimatedVram = vramWeights + kvCacheMib + computeOverheadMib;
    estimatedRam = Math.min(Math.max(2048, weightsMib - vramWeights), Math.floor(targetRamMib * 0.6));
  }

  return {
    weights_mib: vramWeights,
    kv_cache_mib: kvCacheMib,
    compute_overhead_mib: computeOverheadMib,
    estimated_vram_mib: estimatedVram,
    estimated_ram_mib: estimatedRam,
    target_vram_mib: poolVramMib,
    target_ram_mib: targetRamMib,
    fits_vram: estimatedVram <= poolVramMib,
    fits_ram: estimatedRam <= targetRamMib,
  };
}

export function hfRepoUrl(repo: string | null | undefined): string | null {
  if (!repo || !repo.includes("/")) return null;
  return `https://huggingface.co/${repo.replace(/^https?:\/\/huggingface\.co\//, "")}`;
}

export function hfFileUrl(repo: string | null | undefined, filename: string | null | undefined): string | null {
  const base = hfRepoUrl(repo);
  if (!base || !filename) return null;
  return `${base}/blob/main/${encodeURIComponent(filename)}`;
}

export interface EnginePerfSummary {
  badge: string | null;
  headline: string;
  secondary: string;
  peakTps: number | null;
}

export function computeEngineRelativePerf(
  engineComponent: string,
  rows: MatrixRow[],
  families: ModelFamily[],
): EnginePerfSummary {
  const localPassed = rows.filter(
    (r) => r.source !== "community" && r.sanity_pass !== false && r.sanity_pass !== 0 && Number(r.decode_tps ?? 0) > 0,
  );
  const familyByModelName = new Map<string, string>();
  for (const fam of families) {
    familyByModelName.set(fam.name.toLowerCase(), fam.family_id);
    for (const v of fam.variants) {
      familyByModelName.set(v.name.toLowerCase(), fam.family_id);
      const sha = normalizeArtifactHash(v.sha256);
      if (sha) familyByModelName.set(sha, fam.family_id);
      const aid = normalizeArtifactHash(v.artifact_id);
      if (aid) familyByModelName.set(aid, fam.family_id);
    }
  }

  const getFamKey = (r: MatrixRow) => {
    const normHash = normalizeArtifactHash(r.artifact_sha256);
    if (normHash && familyByModelName.has(normHash)) {
      return familyByModelName.get(normHash)!;
    }
    const m = String(r.model ?? "").replace(/\s+\([0-9a-fA-F]+\)\s*$/, "").toLowerCase();
    return familyByModelName.get(m) ?? m;
  };

  const myRuns = localPassed.filter((r) => String(r.engine ?? "") === engineComponent);
  if (!myRuns.length) {
    const myAnyRuns = rows.filter(
      (r) => r.source !== "community" && String(r.engine ?? "") === engineComponent && Number(r.decode_tps ?? 0) > 0,
    );
    if (myAnyRuns.length) {
      const peakAny = Math.max(...myAnyRuns.map((r) => Number(r.decode_tps ?? 0)));
      return {
        badge: `${myAnyRuns.length} run${myAnyRuns.length === 1 ? "" : "s"}`,
        headline: `Peak ${peakAny.toFixed(1)} tok/s (${myAnyRuns.length} run${myAnyRuns.length === 1 ? "" : "s"})`,
        secondary: "Sanity check did not pass on recorded runs",
        peakTps: peakAny,
      };
    }
    return {
      badge: null,
      headline: "No local benchmarks yet",
      secondary: "Run a quick sweep to measure on this rig",
      peakTps: null,
    };
  }

  const peakRow = myRuns.reduce((a, b) => (Number(b.decode_tps ?? 0) > Number(a.decode_tps ?? 0) ? b : a), myRuns[0]);
  const peakTps = Number(peakRow.decode_tps ?? 0);

  const byFamily = new Map<string, Map<string, number>>();
  for (const r of localPassed) {
    const fk = getFamKey(r);
    const eng = String(r.engine ?? "");
    const dec = Number(r.decode_tps ?? 0);
    if (!byFamily.has(fk)) byFamily.set(fk, new Map());
    const em = byFamily.get(fk)!;
    em.set(eng, Math.max(em.get(eng) ?? 0, dec));
  }

  let shared = 0;
  let wins = 0;
  const deltas: number[] = [];
  for (const em of byFamily.values()) {
    if (em.size >= 2 && em.has(engineComponent)) {
      shared++;
      const mine = em.get(engineComponent)!;
      const maxAll = Math.max(...em.values());
      if (mine >= maxAll) wins++;
      const others = [...em.entries()].filter(([k]) => k !== engineComponent).map(([, v]) => v);
      const base = em.get("llama.cpp:baseline") ?? others.reduce((a, b) => a + b, 0) / others.length;
      if (base > 0) deltas.push(((mine - base) / base) * 100);
    }
  }

  if (shared > 0) {
    const avgDelta = deltas.reduce((a, b) => a + b, 0) / deltas.length;
    const sign = avgDelta >= 0 ? "+" : "";
    return {
      badge: wins === shared ? "Best on Rig" : null,
      headline: `${wins > 0 ? `Fastest on ${wins}/${shared} shared models` : `Benchmarked on ${shared} shared model${shared > 1 ? "s" : ""}`} · ${sign}${Math.round(avgDelta)}% vs baseline`,
      secondary: `Up to ${peakTps.toFixed(1)} tok/s (${String(peakRow.model ?? "")})`,
      peakTps,
    };
  }

  return {
    badge: null,
    headline: `No head-to-head runs yet · up to ${peakTps.toFixed(1)} tok/s`,
    secondary: `Solo benchmark on ${String(peakRow.model ?? "model")}`,
    peakTps,
  };
}

export function compatibleEnginesForFormat(
  format: ArtifactFormat,
  engines?: EngineSummary[],
  opts?: { requireHardwareMatch?: boolean },
): string[] {
  if (!engines || engines.length === 0) return [];
  const norm = format.trim().toLowerCase();
  const formatMatched = engines.filter((e) =>
    (e.supported_formats ?? []).some((f) => f.trim().toLowerCase() === norm),
  );
  if (opts?.requireHardwareMatch) {
    const hwMatched = formatMatched.filter((e) => e.matches_hardware !== false);
    if (hwMatched.length > 0) return hwMatched.map((e) => e.id);
    return [];
  }
  return formatMatched.map((e) => e.id);
}
