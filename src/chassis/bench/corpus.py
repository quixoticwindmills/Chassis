"""Deterministic non-repetitive mixed code + prose benchmark corpus with cache-busting nonces."""

from __future__ import annotations

import hashlib
import secrets

_TOPICS = (
    "distributed consensus",
    "PCIe BAR1 memory mapping",
    "B-tree page compaction",
    "CUDA warp divergence",
    "lock-free ring buffers",
    "ephemeral container namespaces",
    "KV cache quantization",
    "LSM-tree write amplification",
    "HTTP/2 flow control",
    "NUMA memory interleaving",
    "zero-copy Unix domain sockets",
    "speculative tree verification",
    "asynchronous SQLite WAL checkpoints",
    "thermal throttling hysteresis",
    "paged attention block tables",
    "deterministic replay journals",
)

_VERBS = (
    "reconciles",
    "partitions",
    "amortizes",
    "serializes",
    "prefetches",
    "coalesces",
    "validates",
    "throttles",
    "compresses",
    "schedules",
    "evicts",
    "isolates",
)

_LANGUAGES = ("python", "rust", "sql", "c")


def _generate_segment(index: int, seed: int) -> str:
    """Produce a deterministic, non-repetitive mixed prose + code paragraph for segment `index`."""
    h = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    t1 = _TOPICS[h[0] % len(_TOPICS)]
    t2 = _TOPICS[(h[1] + 3) % len(_TOPICS)]
    verb = _VERBS[h[2] % len(_VERBS)]
    lang = _LANGUAGES[h[3] % len(_LANGUAGES)]
    metric_a = 100 + ((h[4] << 4) | (h[5] & 0xF))
    metric_b = round(1.5 + (h[6] / 17.0), 2)
    tag = h[7:11].hex()

    prose = (
        f"Section {index} ({tag}): When {t1} {verb} {t2}, "
        f"observed latency shifts by {metric_b} ms across {metric_a} buckets. "
        f"Operators verify invariant #{index * 7 + (h[11] % 5)} before promoting checkpoints."
    )
    if lang == "python":
        code = (
            f"def step_{tag}(window: int = {metric_a}, factor: float = {metric_b}) -> int:\n"
            f"    return max(1, int((window ^ 0x{h[12:14].hex()}) * factor) // {(h[14] % 9) + 2})"
        )
    elif lang == "rust":
        code = (
            f"fn config_{tag}(cap: usize) -> usize {{\n"
            f"    cap.saturating_sub({metric_a}).saturating_add({(h[15] % 64) + 1})\n"
            f"}}"
        )
    elif lang == "sql":
        code = (
            f"SELECT bucket_ts, MAX(vram_used_mib) AS peak_{tag} "
            f"FROM telemetry_gpu_samples WHERE ts > {1_700_000_000 + index * 60} GROUP BY bucket_ts;"
        )
    else:
        code = (
            f"static inline uint32_t mask_{tag}(uint32_t x) {{ "
            f"return (x + {metric_a}u) ^ 0x{h[16:18].hex()}u; }}"
        )
    return f"{prose}\n```{lang}\n{code}\n```\n"


def build_corpus_prompt(
    target_tokens: int,
    *,
    seed: int = 42,
    nonce: str | None = None,
    max_n_ctx: int | None = None,
    gen_tokens: int = 0,
) -> str:
    """Build a non-repetitive mixed code + prose prompt targeting ~`target_tokens` tokens."""
    safe_tokens = max(1, int(target_tokens))
    if max_n_ctx is not None:
        headroom_cap = max(1, int(max_n_ctx) - max(0, int(gen_tokens)) - 256)
        safe_tokens = min(safe_tokens, headroom_cap)
    # Conservative 3.0 chars/token estimate ensures high-fill trials (e.g. 85%) never overflow `n_ctx`.
    target_chars = max(64, int(safe_tokens * 3.0))
    parts: list[str] = []
    if nonce is not None:
        parts.append(f"[bench-nonce:{nonce}]\n")
    parts.append(
        "Analyze the following systems engineering log excerpts and summarize the dominant bottleneck "
        "in concise technical prose without repeating input lines.\n\n"
    )
    total_len = sum(len(p) for p in parts)
    seg_idx = 0
    while total_len < target_chars:
        seg = _generate_segment(seg_idx, seed)
        parts.append(seg)
        total_len += len(seg)
        seg_idx += 1

    text = "".join(parts)
    if len(text) > target_chars:
        text = text[:target_chars]
    return text


def make_cold_prompt(
    target_tokens: int,
    *,
    seed: int = 42,
    max_n_ctx: int | None = None,
    gen_tokens: int = 0,
) -> tuple[str, str]:
    """Build a cache-busted prompt prepended with a unique random nonce for Cold Prefill trials."""
    nonce = secrets.token_hex(8)
    return (
        build_corpus_prompt(
            target_tokens,
            seed=seed,
            nonce=nonce,
            max_n_ctx=max_n_ctx,
            gen_tokens=gen_tokens,
        ),
        nonce,
    )
