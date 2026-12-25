import type {
  AdapterMeta,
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

const KV_BITS_PER_ELEMENT: Record<string, number> = {
  f32: 32.0,
  fp32: 32.0,
  f16: 16.0,
  fp16: 16.0,
  bf16: 16.0,
  q8_0: 8.5,
  sjkvarn8: 8.3,
  int8: 8.2,
  fp8: 8.0,
  fp8_e4m3: 8.0,
  q6_k: 6.6,
  k8v5: 6.8,
  sjkvarn6: 6.3,
  k8v4: 6.2,
  turbo6: 6.2,
  tq6: 6.2,
  q5_1: 5.8,
  q5_0: 5.5,
  sjkvarn5: 5.3,
  turbo5: 5.2,
  tq5: 5.2,
  q4_1: 4.8,
  q4_0: 4.5,
  nvfp4: 4.5,
  iq4_nl: 4.5,
  sjkvarn4: 4.3,
  turbo4: 4.2,
  tq4: 4.2,
  sjkvarn3: 3.3,
  turbo3: 3.2,
  tq3: 3.2,
  sjkvarn2: 2.3,
  turbo2: 2.2,
  tq2: 2.2,
};

function kvBitsForQuant(quantName: string): number {
  return KV_BITS_PER_ELEMENT[quantName.trim().toLowerCase()] ?? 8.5;
}

export function estimateClientMemory(
  artifact: ModelArtifact | undefined,
  slot: SlotConfig,
  poolVramMib: number,
  targetRamMib: number,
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
    ((kvBitsForQuant(slot.runtime.kv_quant.k) + kvBitsForQuant(slot.runtime.kv_quant.v)) / 8.0);

  const nCtx = Math.max(1, Math.round(slot.runtime.n_ctx));
  let effTokens = nCtx;
  if ((artifact?.arch ?? "").toLowerCase() === "muse-glimmer") {
    const rawSwa = artifact?.metadata?.sliding_window;
    const window = typeof rawSwa === "number" && rawSwa > 0 ? rawSwa : 2048;
    if (nCtx > window) {
      effTokens = 0.25 * nCtx + 0.75 * window;
    }
  }

  const parallel = Math.max(1, Math.round(slot.runtime.parallel));
  const kvCacheMib = Math.max(
    1,
    Math.round((kvBytesPerToken * effTokens * parallel) / (1024 * 1024)),
  );
  const computeOverheadMib = Math.max(512, Math.min(2048, Math.round(weightsMib * 0.05) + 384));

  const offload = slot.placement.offload_strategy;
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

export function compatibleEnginesForFormat(
  format: ModelArtifact["format"],
  adapters?: AdapterMeta[],
): string[] {
  if (adapters && adapters.some((a) => Array.isArray(a.supported_formats) && a.supported_formats.length > 0)) {
    const matched = adapters
      .filter((a) => a.supported_formats?.includes(format))
      .map((a) => a.component);
    if (matched.length > 0) return matched;
  }
  switch (format) {
    case "gguf":
      return [
        "llama.cpp:llamAmpere",
        "llama.cpp:baseline",
        "llama.cpp:custom",
        "strata:baseline",
        "strata:PolyStrata",
        "strata:pancake-strata",
        "strata:UnbiasedStrata",
        "ninfer:community",
      ];
    case "basalt":
      return ["strata:basalt", "strata:basalt-ampere"];
    case "ninfer":
      return ["ninfer:official", "ninfer:community"];
    case "exl3":
      return ["exllamav3:tabbyapi"];
    case "strata":
      return [
        "strata:baseline",
        "strata:PolyStrata",
        "strata:pancake-strata",
        "strata:UnbiasedStrata",
      ];
    default:
      return ["llama.cpp:baseline", "exllamav3:tabbyapi"];
  }
}
