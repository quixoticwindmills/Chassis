import type {
  MatrixRow,
  MemorySimulation,
  ModelArtifact,
  ModelFamily,
  RoleDefinition,
  SlotConfig,
} from "../types/chassis";

export function fmtGiB(mib: number): string {
  const gib = mib / 1024;
  return gib >= 100 ? gib.toFixed(0) : gib.toFixed(1);
}

export function fmtBytesGiB(bytes: number): string {
  return (bytes / (1024 * 1024 * 1024)).toFixed(1);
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

export function findRole(roles: RoleDefinition[], roleId: string | null | undefined): RoleDefinition {
  const found = roles.find((r) => r.id === roleId);
  return (
    found ?? {
      id: "unassigned",
      label: "Unassigned",
      color: "#94a3b8",
      api_exposed: false,
      desc: "Launch configs not yet assigned to a role",
    }
  );
}

export function estimateClientMemory(
  artifact: ModelArtifact | undefined,
  slot: SlotConfig,
  poolVramMib: number,
  targetRamMib: number,
): MemorySimulation {
  const weightsMib = artifact ? Math.round(artifact.size_bytes / (1024 * 1024)) : 8192;
  const kvBits = (q: string) => {
    const s = q.toLowerCase();
    if (s.includes("f16") || s.includes("bf16")) return 16;
    if (s.includes("k8v5")) return 6.8;
    if (s.includes("k8v4")) return 6.2;
    if (s.includes("q4") || s.includes("int4") || s.includes("nvfp4")) return 4.5;
    return 8.5;
  };
  const nLayer = artifact?.n_layer ?? 40;
  const nHeadKv = artifact?.n_head_kv ?? 8;
  const headDim = artifact?.head_dim ?? 128;
  const bitsPerToken =
    nLayer * nHeadKv * headDim * (kvBits(slot.runtime.kv_quant.k) + kvBits(slot.runtime.kv_quant.v));
  const kvCacheMib = Math.max(
    128,
    Math.round((bitsPerToken * slot.runtime.n_ctx * slot.runtime.parallel) / (8 * 1024 * 1024)),
  );
  const computeOverheadMib = Math.max(512, Math.round(weightsMib * 0.05));

  const offload = slot.placement.offload_strategy;
  const vramWeights =
    offload === "vram_only" ? weightsMib : Math.round(weightsMib * (offload === "moe_ram_offload" ? 0.65 : 0.45));
  const ramWeights = weightsMib - vramWeights;
  const estimatedVram = vramWeights + kvCacheMib + computeOverheadMib;
  const estimatedRam = ramWeights + 512;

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
      if (v.sha256) familyByModelName.set(v.sha256, fam.family_id);
    }
  }

  const getFamKey = (r: MatrixRow) => {
    if (r.artifact_sha256 && familyByModelName.has(r.artifact_sha256)) {
      return familyByModelName.get(r.artifact_sha256)!;
    }
    const m = String(r.model ?? "").toLowerCase();
    return familyByModelName.get(m) ?? m;
  };

  const myRuns = localPassed.filter((r) => String(r.engine ?? "") === engineComponent);
  if (!myRuns.length) {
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

export function compatibleEnginesForFormat(format: ModelArtifact["format"]): string[] {
  switch (format) {
    case "gguf":
      return ["llama.cpp:llamAmpere", "llama.cpp:baseline", "llama.cpp:custom", "strata:baseline"];
    case "basalt":
      return ["strata:basalt", "strata:basalt-ampere"];
    case "ninfer":
      return ["ninfer:official", "ninfer:community"];
    case "exl3":
      return ["exllamav3:tabbyapi"];
    case "strata":
      return ["strata:baseline"];
    default:
      return ["llama.cpp:baseline", "exllamav3:tabbyapi"];
  }
}
