"""Versioned `.jinja` chat template registry and pre-flight `minja` / `jinja2` dialect validator."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel, Field

from chassis.core.config_store import atomic_write_json, atomic_write_text, read_json
from chassis.core.models import utc_now_iso
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.workspace import Workspace

# Patterns known to break or diverge in llama.cpp's C++ `minja` Jinja subset
_MINJA_UNSUPPORTED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\{%\s*(import|from|include|extends)\b"), "Template uses import/include/extends (unsupported by minja)."),
    (re.compile(r"\|\s*regex_replace\b"), "Filter `regex_replace` is not supported in minja."),
    (re.compile(r"\b(enumerate|zip|isinstance)\s*\("), "Python builtin `enumerate()`/`zip()`/`isinstance()` is unsupported in minja."),
    (re.compile(r"\.(update|setdefault|pop)\s*\("), "Mutating dict methods `.update()`/`.setdefault()`/`.pop()` are unsupported in minja."),
    (re.compile(r"\[\s*[a-zA-Z0-9_]+\s+for\s+[a-zA-Z0-9_]+\s+in\s+"), "Python list comprehensions are unsupported in minja."),
    (re.compile(r"\{[^{}%]+:[^{}%]+\s+for\s+[a-zA-Z0-9_]+\s+in\s+"), "Python dict comprehensions are unsupported in minja."),
]

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

STANDARD_FIXTURE_MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "You are a concise coding assistant."},
    {"role": "user", "content": "Check the weather in Boston."},
    {
        "role": "assistant",
        "reasoning_content": "I should call the weather tool for Boston.",
        "content": "",
        "tool_calls": [
            {
                "id": "call_001",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_001", "name": "get_weather", "content": '{"temp_f": 42}'},
    {"role": "assistant", "content": "It is 42F in Boston."},
    {"role": "user", "content": "Thanks! Summarize in one word."},
]

DICT_ARGS_FIXTURE_MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": "Check the weather in Boston."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_001",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "Boston"}},
            }
        ],
    },
]

STANDARD_FIXTURE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather by city name",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class TemplateDialectReport(BaseModel):
    jinja2_ok: bool
    minja_ok: bool
    supports_thinking: bool = False
    supports_tools: bool = False
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    rendered_preview: str = ""


class ChatTemplateRecord(BaseModel):
    schema_version: int = 1
    template_id: str
    family_id: str | None = None
    source: str
    path: str
    sha256: str
    created_at: str = Field(default_factory=utc_now_iso)
    dialect: TemplateDialectReport


def _raise_exception(message: str) -> str:
    raise RuntimeError(message)


def _strftime_now(fmt: str) -> str:
    return datetime.now(UTC).strftime(fmt)


def validate_template_dialect(jinja_source: str) -> TemplateDialectReport:
    """Dry-run a `.jinja` template against system + multi-turn + tool-call fixture for jinja2 & minja."""
    errors: list[str] = []
    warnings: list[str] = []

    supports_thinking = any(
        tok in jinja_source for tok in ("enable_thinking", "preserve_thinking", "reasoning_content", "reasoning_effort")
    )
    supports_tools = any(tok in jinja_source for tok in ("tool_calls", "tools", "tool_call"))

    for pattern, msg in _MINJA_UNSUPPORTED_PATTERNS:
        if pattern.search(jinja_source):
            warnings.append(msg)

    rendered = ""
    jinja2_ok = False
    try:
        env = SandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
        )
        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = _strftime_now
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)

        tpl = env.from_string(jinja_source)
        rendered = tpl.render(
            messages=STANDARD_FIXTURE_MESSAGES,
            tools=STANDARD_FIXTURE_TOOLS,
            bos_token="<s>",
            eos_token="</s>",
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=True,
        )
        if not rendered.strip():
            errors.append("Template rendered empty output against standard multi-turn fixture.")
        else:
            jinja2_ok = True
            # Secondary smoke test with dict-typed tool_calls arguments (do not fail valid templates).
            try:
                tpl.render(
                    messages=DICT_ARGS_FIXTURE_MESSAGES,
                    tools=STANDARD_FIXTURE_TOOLS,
                    bos_token="<s>",
                    eos_token="</s>",
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except Exception as dict_exc:
                warnings.append(f"Dict-typed tool_calls arguments render error: {dict_exc}")
    except Exception as exc:
        errors.append(f"Jinja2 render error: {exc}")

    minja_ok = jinja2_ok and len(warnings) == 0
    return TemplateDialectReport(
        jinja2_ok=jinja2_ok,
        minja_ok=minja_ok,
        supports_thinking=supports_thinking,
        supports_tools=supports_tools,
        warnings=warnings,
        errors=errors,
        rendered_preview=rendered[:400],
    )


def _validate_hf_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip()
    if not _HF_REPO_ID_RE.match(cleaned):
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    owner, name = cleaned.split("/", 1)
    if owner in {".", ".."} or name in {".", ".."} or ".." in owner or ".." in name:
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    return cleaned


def _extract_chat_template_from_tokenizer_config(
    tok_cfg: dict[str, Any],
    *,
    preferred_name: str | None = None,
) -> str:
    tpl = tok_cfg.get("chat_template")
    if isinstance(tpl, str) and tpl.strip():
        return tpl
    if isinstance(tpl, list):
        entries = [e for e in tpl if isinstance(e, dict) and isinstance(e.get("template"), str) and e["template"].strip()]
        if preferred_name:
            for e in entries:
                if e.get("name") == preferred_name:
                    return str(e["template"])
        for e in entries:
            if e.get("name") == "default":
                return str(e["template"])
        if entries:
            return str(entries[0]["template"])
    raise ValueError("No valid chat_template found in tokenizer_config.json")


def _sanitize_template_id(raw_id: str) -> str:
    return validate_safe_segment(raw_id, field_name="template_id", allow_dot_inside=True)


class ChatTemplateRegistry:
    """Manages versioned, SHA-256-tracked `.jinja` templates inside `data/templates/`."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def template_path(self, template_id: str) -> Path:
        safe = _sanitize_template_id(template_id)
        return safe_resolve_under(self.workspace.templates_dir, f"{safe}.jinja", allow_self=False)

    def meta_path(self, template_id: str) -> Path:
        safe = _sanitize_template_id(template_id)
        return safe_resolve_under(self.workspace.templates_dir, f"{safe}.meta.json", allow_self=False)

    def register_source(
        self,
        template_id: str,
        jinja_source: str,
        *,
        source: str = "inline",
        family_id: str | None = None,
        strict: bool = True,
    ) -> ChatTemplateRecord:
        """Validate, hash, and persist a `.jinja` template with sidecar metadata."""
        safe_id = _sanitize_template_id(template_id)
        report = validate_template_dialect(jinja_source)
        if strict and not report.jinja2_ok:
            raise ValueError(f"Chat template {safe_id!r} failed pre-flight validation: {'; '.join(report.errors)}")

        self.workspace.ensure_layout()
        tpl_path = self.template_path(safe_id)
        atomic_write_text(tpl_path, jinja_source)
        sha256 = hashlib.sha256(jinja_source.encode("utf-8")).hexdigest()

        record = ChatTemplateRecord(
            template_id=safe_id,
            family_id=family_id.strip() if family_id and family_id.strip() else None,
            source=source,
            path=str(tpl_path.resolve()),
            sha256=sha256,
            dialect=report,
        )
        atomic_write_json(self.meta_path(safe_id), record.model_dump(mode="json"))
        return record

    def import_local(
        self,
        file_path: Path,
        *,
        template_id: str | None = None,
        family_id: str | None = None,
        strict: bool = True,
    ) -> ChatTemplateRecord:
        resolved = Path(file_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Template file not found: {resolved}")
        source_text = resolved.read_text(encoding="utf-8")
        tid = template_id or resolved.stem
        return self.register_source(
            tid, source_text, source=f"local:{resolved}", family_id=family_id, strict=strict
        )

    async def import_from_hf(
        self,
        repo_id: str,
        *,
        filename: str = "chat_template.jinja",
        template_id: str | None = None,
        family_id: str | None = None,
        hf_token: str | None = None,
        proxy_url: str | None = None,
        strict: bool = True,
    ) -> ChatTemplateRecord:
        """Fetch a `.jinja` template (or `tokenizer_config.json` fallback) from Hugging Face."""
        safe_repo = _validate_hf_repo_id(repo_id)
        if not filename or "\x00" in filename or "\\" in filename:
            raise ValueError(f"Invalid template filename: {filename!r}")
        rel_path = safe_resolve_under(self.workspace.templates_dir, filename, allow_self=False)
        safe_filename = rel_path.relative_to(self.workspace.templates_dir.resolve()).as_posix()

        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        url = f"https://huggingface.co/{safe_repo}/resolve/main/{quote(safe_filename, safe="/")}"
        async with httpx.AsyncClient(proxy=proxy_url, headers=headers, follow_redirects=True, timeout=30.0) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                jinja_text = resp.text
            else:
                # Fallback to tokenizer_config.json["chat_template"] (supports str and HF list format)
                tok_url = f"https://huggingface.co/{safe_repo}/resolve/main/tokenizer_config.json"
                tok_resp = await client.get(tok_url)
                tok_resp.raise_for_status()
                tok_cfg = tok_resp.json()
                preferred_name = Path(safe_filename).stem if Path(safe_filename).stem != "chat_template" else None
                jinja_text = _extract_chat_template_from_tokenizer_config(
                    tok_cfg, preferred_name=preferred_name
                )

        if template_id:
            tid = template_id
        else:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(safe_filename).stem).strip("-")
            repo_slug = safe_repo.replace("/", "-")
            tid = f"{repo_slug}-{stem}" if stem else repo_slug
        return self.register_source(
            tid,
            jinja_text,
            source=f"hf:{safe_repo}/{safe_filename}",
            family_id=family_id,
            strict=strict,
        )

    def list_templates(self, *, family_id: str | None = None) -> list[ChatTemplateRecord]:
        if not self.workspace.templates_dir.is_dir():
            return []
        records: list[ChatTemplateRecord] = []
        for meta_file in sorted(self.workspace.templates_dir.glob("*.meta.json")):
            rec = ChatTemplateRecord.model_validate(read_json(meta_file))
            if family_id is not None and rec.family_id != family_id:
                continue
            records.append(rec)
        return records

    def get_template(self, template_id: str) -> ChatTemplateRecord | None:
        mp = self.meta_path(template_id)
        if not mp.exists():
            return None
        return ChatTemplateRecord.model_validate(read_json(mp))

    def delete_template(self, template_id: str) -> bool:
        tp = self.template_path(template_id)
        mp = self.meta_path(template_id)
        existed = tp.exists() or mp.exists()
        tp.unlink(missing_ok=True)
        mp.unlink(missing_ok=True)
        return existed
