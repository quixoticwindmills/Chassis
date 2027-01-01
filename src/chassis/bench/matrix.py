"""Privacy-scrubbed Performance Matrix (CSV/TSV/JSONL/Markdown) and `.chassis-recipe.json` import/export."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from chassis.core.models import (
    ConfigPlacement,
    ConfigRuntime,
    HardwareProfile,
    KvQuant,
    ModelArtifact,
    OffloadStrategy,
    RunConfig,
)
from chassis.db.engine import Database

MATRIX_COLUMNS: tuple[str, ...] = (
    "GPU(s)",
    "VRAM (GiB)",
    "System RAM (GiB)",
    "PCIe/P2P",
    "OS & Driver",
    "Model (Repo + SHA)",
    "Quant",
    "Engine & Variant",
    "Version",
    "Offload Mode",
    "Quality Shortcuts",
    "Context (n_ctx)",
    "Parallel",
    "Prompt Fill",
    "KV Quant",
    "Power Cap (W)",
    "Cold TTFT (ms)",
    "Prefill (tok/s)",
    "Decode (tok/s)",
    "Peak VRAM (MiB)",
    "Peak RAM (MiB)",
    "tok/s/W",
    "Sanity Pass",
    "Power Caps (JSON)",
    "Engine Variant",
    "Load Mode",
    "Speculative (JSON)",
    "Template SHA256",
    "LoRAs (JSON)",
    "CUDA",
    "WDDM Mode",
    "OS Platform",
    "Driver Version",
    "Hardware Snapshot (JSON)",
)

# Regexes to scrub accidental local file paths, home dirs, IPv4 addresses, or tokens
_PATH_SCRUB_RE = re.compile(r"(?:/home/[^/\s]+|/Users/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)")
_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IP_SCRUB_RE = re.compile(rf"(?<![\w.])(?:{_IPV4_OCTET}\.){{3}}{_IPV4_OCTET}(?![\w.])")
_SECRET_SCRUB_RE = re.compile(r"\b(?:hf_[A-Za-z0-9]{10,}|chs_[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{10,})\b")
_VERSION_COLUMNS = frozenset({"OS & Driver", "Version"})


def scrub_text(value: Any, *, skip_ip: bool = False) -> str:
    """Strip hostnames, usernames, local home paths, IPs, and tokens from exported matrix fields."""
    if value is None:
        return ""
    s = str(value)
    s = _PATH_SCRUB_RE.sub("<redacted-path>", s)
    if not skip_ip:
        s = _IP_SCRUB_RE.sub("<redacted-ip>", s)
    s = _SECRET_SCRUB_RE.sub("<redacted-secret>", s)
    return s


def build_matrix_row(
    *,
    hw: HardwareProfile,
    artifact_label: str,
    artifact_sha256: str,
    quant: str,
    trial: dict[str, Any],
    gpu_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Map one benchmark trial + per-GPU metrics to the privacy-scrubbed Matrix schema."""
    if gpu_metrics:
        gpu_names = " + ".join(scrub_text(m["gpu_name"]) for m in gpu_metrics)
        vram_gib = round(sum(int(m["vram_total_mib"]) for m in gpu_metrics) / 1024.0, 1)
        peak_vram_mib = sum(int(m["peak_vram_mib"]) for m in gpu_metrics)
    else:
        gpu_names = " + ".join(scrub_text(g.name) for g in hw.gpus) or "CPU"
        vram_gib = round(sum(g.vram_total_mib for g in hw.gpus) / 1024.0, 1)
        peak_vram_mib = 0

    ram_gib = round(hw.host_memory.ram_total_mib / 1024.0, 1)
    trial_gpus = []
    if gpu_metrics:
        metric_uuids = {str(m.get("gpu_uuid")) for m in gpu_metrics if m.get("gpu_uuid")}
        metric_pcis = {str(m.get("pci_bus_id")) for m in gpu_metrics if m.get("pci_bus_id")}
        for g in hw.gpus:
            if (metric_uuids and g.gpu_uuid in metric_uuids) or (metric_pcis and g.pci_bus_id in metric_pcis):
                trial_gpus.append(g)
    if not trial_gpus and hw.gpus:
        trial_gpus = [hw.gpus[0]]
    pcie_parts = [
        f"Gen{g.pcie_gen}x{g.pcie_width}"
        for g in trial_gpus
        if g.pcie_gen and g.pcie_width
    ]
    if pcie_parts:
        pcie_desc = f"{'/'.join(dict.fromkeys(pcie_parts))}/P2P={'yes' if hw.p2p_ready else 'no'}"
    else:
        pcie_desc = f"P2P={'yes' if hw.p2p_ready else 'no'}"
    os_driver = f"{hw.os_name} / {hw.driver_version or 'n/a'}"
    model_col = f"{scrub_text(artifact_label)} ({artifact_sha256[:12]})"

    try:
        shortcuts_list = json.loads(trial.get("quality_shortcuts_json") or "[]")
    except Exception:
        shortcuts_list = []
    shortcuts_str = ", ".join(scrub_text(s) for s in shortcuts_list) if shortcuts_list else "none"

    kv_k = trial.get("kv_quant_k", "")
    kv_v = trial.get("kv_quant_v", "")
    kv_str = kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}"

    sanity_raw = trial.get("sanity_passed")
    sanity_str = "PASS" if sanity_raw == 1 else ("FAIL" if sanity_raw == 0 else "N/A")

    return {
        "GPU(s)": gpu_names,
        "VRAM (GiB)": vram_gib,
        "System RAM (GiB)": ram_gib,
        "PCIe/P2P": pcie_desc,
        "OS & Driver": os_driver,
        "Model (Repo + SHA)": model_col,
        "Quant": scrub_text(quant),
        "Engine & Variant": scrub_text(trial.get("engine_component", "")),
        "Version": scrub_text(trial.get("engine_version", "")),
        "Offload Mode": scrub_text(trial.get("offload_strategy", "")),
        "Quality Shortcuts": shortcuts_str,
        "Context (n_ctx)": int(trial.get("n_ctx", 0)),
        "Parallel": int(trial.get("parallel", 1)),
        "Prompt Fill": int(trial.get("prompt_fill_tokens", 0)),
        "KV Quant": scrub_text(kv_str),
        "Power Cap (W)": trial.get("power_cap_w") if trial.get("power_cap_w") is not None else "",
        "Cold TTFT (ms)": trial.get("client_ttft_ms") if trial.get("client_ttft_ms") is not None else "",
        "Prefill (tok/s)": (
            trial.get("client_effective_prefill_tps")
            if trial.get("client_effective_prefill_tps") is not None
            else ""
        ),
        "Decode (tok/s)": trial.get("client_decode_tps") if trial.get("client_decode_tps") is not None else "",
        "Peak VRAM (MiB)": peak_vram_mib,
        "Peak RAM (MiB)": trial.get("host_peak_rss_mib") or 0,
        "tok/s/W": trial.get("toks_per_watt") if trial.get("toks_per_watt") is not None else "",
        "Sanity Pass": sanity_str,
        "Power Caps (JSON)": scrub_text(trial.get("power_caps_json") or ""),
        "Engine Variant": scrub_text(trial.get("engine_variant") or ""),
        "Load Mode": scrub_text(trial.get("load_mode") or ""),
        "Speculative (JSON)": scrub_text(trial.get("speculative_json") or ""),
        "Template SHA256": scrub_text(trial.get("template_sha256") or ""),
        "LoRAs (JSON)": scrub_text(trial.get("loras_json") or ""),
        "CUDA": scrub_text(trial.get("cuda_version") or ""),
        "WDDM Mode": trial.get("wddm_mode") if trial.get("wddm_mode") is not None else "",
        "OS Platform": scrub_text(trial.get("os_platform") or ""),
        "Driver Version": scrub_text(trial.get("nvidia_driver_version") or ""),
        "Hardware Snapshot (JSON)": scrub_text(trial.get("hardware_snapshot_json") or ""),
    }


async def query_local_matrix_rows(
    db: Database,
    hw: HardwareProfile,
    *,
    artifact_names_by_sha: dict[str, tuple[str, str]] | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Query completed local SQLite benchmark trials into privacy-scrubbed Matrix rows."""
    cur = await db.conn.execute(
        """
        SELECT t.*, r.artifact_sha256, r.config_id, r.os_platform, r.nvidia_driver_version, r.cuda_version, r.wddm_mode, r.hardware_snapshot_json
        FROM benchmark_trials t
        JOIN benchmark_runs r ON t.run_id = r.run_id
        WHERE t.status = 'passed'
        ORDER BY t.finished_at DESC
        LIMIT ?
        """,
        (int(limit),),
    )
    trials = [dict(r) for r in await cur.fetchall()]
    await cur.close()

    # Batch-fetch per-GPU metrics for all trials in one query to avoid N+1 SQLite round-trips.
    metrics_by_trial: dict[str, list[dict[str, Any]]] = {}
    trial_ids = [str(t["trial_id"]) for t in trials]
    if trial_ids:
        placeholders = ",".join("?" for _ in trial_ids)
        g_cur = await db.conn.execute(
            f"SELECT * FROM benchmark_gpu_metrics WHERE trial_id IN ({placeholders}) "
            "ORDER BY trial_id ASC, pci_bus_id ASC",
            tuple(trial_ids),
        )
        for r in await g_cur.fetchall():
            d = dict(r)
            metrics_by_trial.setdefault(str(d["trial_id"]), []).append(d)
        await g_cur.close()

    rows: list[dict[str, Any]] = []
    for trial in trials:
        g_metrics = metrics_by_trial.get(str(trial["trial_id"]), [])

        sha = str(trial["artifact_sha256"])
        art_label, quant = (
            artifact_names_by_sha.get(sha, (trial.get("config_id") or "model", "unknown"))
            if artifact_names_by_sha
            else (trial.get("config_id") or "model", "unknown")
        )
        rows.append(
            {
                **build_matrix_row(
                    hw=hw,
                    artifact_label=art_label,
                    artifact_sha256=sha,
                    quant=quant,
                    trial=trial,
                    gpu_metrics=g_metrics,
                ),
                # Full identifiers for UI filtering; build_matrix_row only embeds
                # a truncated SHA in the display label, and exports ignore these
                # extra keys (DictWriter extrasaction="ignore").
                "artifact_sha256": sha,
                "config_id": str(trial.get("config_id") or ""),
            }
        )
    return rows


def export_matrix_csv(rows: list[dict[str, Any]], *, delimiter: str = ",") -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(MATRIX_COLUMNS), delimiter=delimiter, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {col: scrub_text(row.get(col, ""), skip_ip=col in _VERSION_COLUMNS) for col in MATRIX_COLUMNS}
        )
    return buf.getvalue()


def export_matrix_tsv(rows: list[dict[str, Any]]) -> str:
    """1-click copy-paste TSV format for Google Sheets, Excel, and Notion."""
    return export_matrix_csv(rows, delimiter="\t")


def export_matrix_jsonl(rows: list[dict[str, Any]]) -> str:
    lines = [
        json.dumps(
            {
                col: (
                    scrub_text(row.get(col, ""), skip_ip=col in _VERSION_COLUMNS)
                    if isinstance(row.get(col, ""), str)
                    else row.get(col, "")
                )
                for col in MATRIX_COLUMNS
            },
            ensure_ascii=False,
        )
        for row in rows
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def export_matrix_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(MATRIX_COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in MATRIX_COLUMNS) + " |"
    body = [
        "| "
        + " | ".join(
            scrub_text(row.get(col, ""), skip_ip=col in _VERSION_COLUMNS).replace("|", "\\|")
            for col in MATRIX_COLUMNS
        )
        + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body]) + "\n"


def import_external_matrix(raw_text: str, *, fmt: str = "csv") -> list[dict[str, Any]]:
    """Parse external/community CSV, TSV, or JSONL Performance Matrix sheets for side-by-side comparison."""
    fmt_low = fmt.lower().strip()
    if fmt_low == "jsonl":
        out: list[dict[str, Any]] = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append({col: obj.get(col, "") for col in MATRIX_COLUMNS})
        return out

    delim = "\t" if fmt_low == "tsv" else ","
    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delim)
    return [{col: row.get(col, "") for col in MATRIX_COLUMNS} for row in reader]


_MODEL_SHA_RE = re.compile(r"\(([0-9a-fA-F]{8,64})\)\s*$")


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _parse_sanity_pass(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val in (1, "1"):
        return True
    if val in (0, "0"):
        return False
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"pass", "true", "yes"}:
            return True
        if low in {"fail", "false", "no"}:
            return False
    return None


def normalize_matrix_row_for_ui(
    row: dict[str, Any],
    *,
    source: str = "local",
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Return a UI-friendly snake_case MatrixRow dict (while preserving original spreadsheet columns)."""
    model_raw = str(row.get("model") or row.get("Model (Repo + SHA)") or "")
    sha = artifact_sha256 or (str(row["artifact_sha256"]) if row.get("artifact_sha256") else "")
    if not sha:
        m = _MODEL_SHA_RE.search(model_raw)
        if m:
            sha = m.group(1)

    sanity_raw = row["sanity_pass"] if "sanity_pass" in row else row.get("Sanity Pass")
    return {
        **row,
        "model": model_raw,
        "quant": str(row.get("quant") or row.get("Quant") or ""),
        "engine": str(row.get("engine") or row.get("Engine & Variant") or ""),
        "engine_version": str(row.get("engine_version") or row.get("Version") or ""),
        "gpu": str(row.get("gpu") or row.get("GPU(s)") or ""),
        "offload_mode": str(row.get("offload_mode") or row.get("Offload Mode") or ""),
        "n_ctx": _to_int_or_none(row.get("n_ctx") if "n_ctx" in row else row.get("Context (n_ctx)")) or 0,
        "parallel": _to_int_or_none(row.get("parallel") if "parallel" in row else row.get("Parallel")) or 1,
        "prompt_fill": _to_int_or_none(
            row.get("prompt_fill") if "prompt_fill" in row else row.get("Prompt Fill")
        ) or 0,
        "kv_quant": str(row.get("kv_quant") or row.get("KV Quant") or ""),
        "power_cap_w": _to_float_or_none(
            row.get("power_cap_w") if "power_cap_w" in row else row.get("Power Cap (W)")
        ),
        "power_caps_json": str(row.get("power_caps_json") or row.get("Power Caps (JSON)") or ""),
        "power_profile": str(row.get("power_profile") or ""),
        "config_id": str(row.get("config_id") or ""),
        "cold_ttft_ms": _to_float_or_none(
            row.get("cold_ttft_ms") if "cold_ttft_ms" in row else row.get("Cold TTFT (ms)")
        ),
        "prefill_tps": _to_float_or_none(
            row.get("prefill_tps") if "prefill_tps" in row else row.get("Prefill (tok/s)")
        ),
        "decode_tps": _to_float_or_none(
            row.get("decode_tps") if "decode_tps" in row else row.get("Decode (tok/s)")
        ),
        "peak_vram_mib": _to_int_or_none(
            row.get("peak_vram_mib") if "peak_vram_mib" in row else row.get("Peak VRAM (MiB)")
        ),
        "peak_ram_mib": _to_int_or_none(
            row.get("peak_ram_mib") if "peak_ram_mib" in row else row.get("Peak RAM (MiB)")
        ),
        "toks_per_watt": _to_float_or_none(
            row.get("toks_per_watt") if "toks_per_watt" in row else row.get("tok/s/W")
        ),
        "sanity_pass": _parse_sanity_pass(sanity_raw),
        "quality_shortcuts": str(row.get("quality_shortcuts") or row.get("Quality Shortcuts") or "none"),
        "source": str(row.get("source") or source),
        "artifact_sha256": sha,
    }


def export_row_as_recipe(row: dict[str, Any], *, extra_args: list[str] | None = None) -> dict[str, Any]:
    """Export a Performance Matrix row as a shareable `.chassis-recipe.json` recipe."""
    kv_raw = str(row.get("KV Quant") or row.get("kv_quant") or "q8_0").strip()
    if "/" in kv_raw:
        kv_k, kv_v = kv_raw.split("/", 1)
    else:
        kv_k = kv_v = kv_raw or "q8_0"

    shortcuts_raw = str(row.get("Quality Shortcuts") or row.get("quality_shortcuts") or "none").strip()
    shortcuts = (
        []
        if shortcuts_raw.lower() in {"", "none"}
        else [s.strip() for s in shortcuts_raw.split(",") if s.strip()]
    )

    return {
        "schema_version": 1,
        "type": "chassis_recipe",
        "engine_component": scrub_text(row.get("Engine & Variant") or row.get("engine") or "llama.cpp:baseline"),
        "engine_version": scrub_text(row.get("Version") or row.get("engine_version") or ""),
        "offload_strategy": scrub_text(row.get("Offload Mode") or row.get("offload_mode") or "vram_only") or "vram_only",
        "n_ctx": int(row.get("Context (n_ctx)") or row.get("n_ctx") or 8192),
        "parallel": int(row.get("Parallel") or row.get("parallel") or 1),
        "kv_quant": {"k": kv_k, "v": kv_v},
        "quality_shortcuts": shortcuts,
        "extra_args": list(extra_args or []),
        "reference_model": scrub_text(row.get("Model (Repo + SHA)") or row.get("model") or ""),
        "reference_quant": scrub_text(row.get("Quant") or row.get("quant") or ""),
    }


def apply_recipe_to_config(
    recipe: dict[str, Any],
    *,
    config_id: str,
    artifact: ModelArtifact,
    placement: ConfigPlacement,
) -> RunConfig:
    """Create a pre-filled local `RunConfig` from a `.chassis-recipe.json` mapped onto a local artifact."""
    kv_dict = recipe.get("kv_quant") or {}
    offload_raw = str(recipe.get("offload_strategy", "vram_only"))
    offload: OffloadStrategy = (
        offload_raw
        if offload_raw in ("vram_only", "moe_ram_offload", "tiered_ssd_offload")
        else "vram_only"
    )
    placement_copy = placement.model_copy(deep=True)
    placement_copy.offload_strategy = offload
    return RunConfig(
        config_id=config_id,
        status="uncalibrated",
        artifact_id=artifact.artifact_id,
        engine_component=str(recipe.get("engine_component", "llama.cpp:baseline")),
        placement=placement_copy,
        runtime=ConfigRuntime(
            n_ctx=int(recipe.get("n_ctx", 8192)),
            parallel=int(recipe.get("parallel", 1)),
            kv_quant=KvQuant(k=str(kv_dict.get("k", "q8_0")), v=str(kv_dict.get("v", "q8_0"))),
            quality_shortcuts=[str(s) for s in recipe.get("quality_shortcuts", [])],
            extra_args=[str(a) for a in recipe.get("extra_args", [])],
        ),
    )
