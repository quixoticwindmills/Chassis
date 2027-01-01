"""Zero-leakage secret storage for secrets.env and llama-swap auth.yaml."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets as py_secrets
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_text, atomic_write_yaml, read_yaml
from chassis.core.workspace import Workspace

_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SESSION_HMAC_CONTEXT = b"chassis-session-v1"


def _validate_env_entry(key: str, value: str) -> None:
    if not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(f"Invalid secret key name: {key!r}")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Secret value for {key!r} must not contain newlines or NUL bytes")


def hash_api_key(plaintext_key: str) -> str:
    """Return a llama-swap compatible `sha256:<hex>` hash of a Bearer key."""
    digest = hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def derive_session_cookie(admin_token: str) -> str:
    """Derive a stateless HMAC-SHA256 browser session cookie value from CHASSIS_ADMIN_TOKEN."""
    digest = hmac.new(
        admin_token.encode("utf-8"),
        _SESSION_HMAC_CONTEXT,
        hashlib.sha256,
    ).hexdigest()
    return f"chs_sess_{digest}"


def generate_api_key(prefix: str = "chs_") -> str:
    """Generate a high-entropy Bearer API key."""
    return f"{prefix}{py_secrets.token_urlsafe(32)}"


class SecretsStore:
    """Manages chmod-0600 `config/secrets.env` and `config/auth.yaml`."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self._env_cache_key: tuple[int, int] | None = None
        self._env_cache_val: dict[str, str] | None = None

    def apply_owner_only_acls(self) -> None:
        for target in (self.workspace.secrets_env, self.workspace.auth_yaml, self.workspace.db_dir):
            if target.exists():
                apply_owner_only_acl(target)

    def ensure_router_admin_token(self, plaintext: str | None = None) -> str:
        existing = self.get_secret("CHASSIS_ROUTER_ADMIN_TOKEN")
        if existing:
            return existing
        token = plaintext or f"chs_router_admin_{py_secrets.token_urlsafe(32)}"
        self.set_secret("CHASSIS_ROUTER_ADMIN_TOKEN", token)
        return token

    def get_router_admin_token(self) -> str | None:
        return self.get_secret("CHASSIS_ROUTER_ADMIN_TOKEN")

    def ensure_admin_token(self, plaintext: str | None = None) -> str:
        """Ensure canonical `CHASSIS_ADMIN_TOKEN` exists, migrating legacy `CHASSIS_DAEMON_TOKEN` if present."""
        env = self.load_env()
        existing = env.get("CHASSIS_ADMIN_TOKEN")
        if existing:
            return existing
        legacy = env.get("CHASSIS_DAEMON_TOKEN")
        token = plaintext or legacy or generate_api_key("chs_admin_")
        env["CHASSIS_ADMIN_TOKEN"] = token
        env.pop("CHASSIS_DAEMON_TOKEN", None)
        self.save_env(env)
        return token

    def rotate_admin_token(self, plaintext: str | None = None) -> str:
        """Replace `CHASSIS_ADMIN_TOKEN` with a new or custom value and remove any legacy daemon token."""
        token = plaintext or generate_api_key("chs_admin_")
        env = self.load_env()
        env["CHASSIS_ADMIN_TOKEN"] = token
        env.pop("CHASSIS_DAEMON_TOKEN", None)
        self.save_env(env)
        return token

    def get_admin_token(self) -> str | None:
        """Return canonical `CHASSIS_ADMIN_TOKEN`, falling back to legacy `CHASSIS_DAEMON_TOKEN`."""
        env = self.load_env()
        return env.get("CHASSIS_ADMIN_TOKEN") or env.get("CHASSIS_DAEMON_TOKEN")

    def ensure_daemon_token(self, plaintext: str | None = None) -> str:
        """Deprecated alias for `ensure_admin_token()`."""
        return self.ensure_admin_token(plaintext)

    def get_daemon_token(self) -> str | None:
        """Deprecated alias for `get_admin_token()`."""
        return self.get_admin_token()

    # ------------------------------------------------------------------
    # Control-plane secrets.env (HF_TOKEN, admin tokens, etc.)
    # ------------------------------------------------------------------
    def load_env(self) -> dict[str, str]:
        path = self.workspace.secrets_env
        try:
            st = path.stat()
        except OSError:
            self._env_cache_key = None
            self._env_cache_val = None
            return {}
        key = (st.st_mtime_ns, st.st_size)
        if self._env_cache_key == key and self._env_cache_val is not None:
            return dict(self._env_cache_val)
        result: dict[str, str] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key_name, val = line.split("=", 1)
            key_name = key_name.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                quote = val[0]
                val = val[1:-1]
                if quote == '"':
                    # Unescape sequences written by save_env() in a single pass
                    out_chars: list[str] = []
                    i = 0
                    while i < len(val):
                        if val[i] == "\\" and i + 1 < len(val) and val[i + 1] in {'"', "\\"}:
                            out_chars.append(val[i + 1])
                            i += 2
                        else:
                            out_chars.append(val[i])
                            i += 1
                    val = "".join(out_chars)
            result[key_name] = val
        self._env_cache_key = key
        self._env_cache_val = dict(result)
        return result

    def save_env(self, values: dict[str, str]) -> Path:
        lines = [
            "# Chassis control-plane secrets (chmod 0600). Never mounted into workers.",
        ]
        for key in sorted(values):
            _validate_env_entry(key, values[key])
            val = values[key].replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{key}="{val}"')
        content = "\n".join(lines) + "\n"
        atomic_write_text(self.workspace.secrets_env, content, mode=0o600)
        apply_owner_only_acl(self.workspace.secrets_env)
        self._env_cache_key = None
        self._env_cache_val = None
        return self.workspace.secrets_env

    def get_secret(self, key: str) -> str | None:
        return self.load_env().get(key)

    def set_secret(self, key: str, value: str) -> None:
        env = self.load_env()
        env[key] = value
        self.save_env(env)

    def delete_secret(self, key: str) -> bool:
        env = self.load_env()
        if key not in env:
            return False
        del env[key]
        self.save_env(env)
        return True

    # ------------------------------------------------------------------
    # Inference router auth.yaml (llama-swap v285+ authFile with sha256: hashes)
    # ------------------------------------------------------------------
    def load_auth_keys(self) -> list[str]:
        path = self.workspace.auth_yaml
        if not path.exists():
            return []
        data: Any = read_yaml(path)
        if not isinstance(data, dict):
            return []
        # llama-swap v285+ authFile format: keys: [{name, key, roles}]
        keys_entries = data.get("keys")
        if isinstance(keys_entries, list):
            extracted: list[str] = []
            for entry in keys_entries:
                if isinstance(entry, dict) and entry.get("key"):
                    extracted.append(str(entry["key"]))
            return extracted
        # Legacy fallback: apiKeys: [sha256:...]
        legacy = data.get("apiKeys", [])
        return [str(k) for k in legacy] if isinstance(legacy, list) else []

    def write_auth_keys(self, hashed_keys: list[str], *, include_admin: bool = True) -> Path:
        """Write sha256-hashed keys to config/auth.yaml, ALWAYS retaining the admin token hash."""
        deduped = list(dict.fromkeys(hashed_keys))
        if include_admin:
            admin = self.get_secret("CHASSIS_ROUTER_ADMIN_TOKEN")
            if admin and hash_api_key(admin) not in deduped:
                deduped.append(hash_api_key(admin))
        for key in deduped:
            if not key.startswith("sha256:"):
                raise ValueError("auth.yaml must only store 'sha256:' hashed keys")
        payload: dict[str, Any] = {
            "roles": [
                {
                    "name": "chassis_admin",
                    "grants": [
                        "inference",
                        "operator",
                        "upstream",
                        {"model": "**"},
                        {"allowHeaderFlag": "*"},
                    ],
                }
            ],
            "keys": [
                {
                    "name": f"chassis-key-{idx}",
                    "key": hashed,
                    "roles": ["chassis_admin"],
                }
                for idx, hashed in enumerate(deduped, start=1)
            ],
        }
        atomic_write_yaml(self.workspace.auth_yaml, payload, mode=0o600)
        apply_owner_only_acl(self.workspace.auth_yaml)
        return self.workspace.auth_yaml

    def write_auth_yaml(self, hashed_keys: list[str], **kwargs: Any) -> Path:
        return self.write_auth_keys(hashed_keys, **kwargs)

    def add_router_api_key(self, plaintext_key: str | None = None) -> tuple[str, str]:
        """Generate (or hash provided) router API key and persist its sha256 hash.

        Returns `(plaintext_key, hashed_key)`.
        """
        raw = plaintext_key or generate_api_key()
        hashed = hash_api_key(raw)
        existing = self.load_auth_keys()
        if hashed not in existing:
            existing.append(hashed)
        self.write_auth_keys(existing)
        return raw, hashed

    def verify_router_api_key(self, plaintext_key: str) -> bool:
        hashed = hash_api_key(plaintext_key)
        matched = False
        for candidate in self.load_auth_keys():
            if hmac.compare_digest(hashed, candidate):
                matched = True
        return matched

    def backup_auth_yaml(self, backup_name: str = "auth.yaml.lease.bak") -> Path | None:
        """Atomically copy current auth.yaml (if present) to a chmod-0600 backup file."""
        src = self.workspace.auth_yaml
        if not src.exists():
            return None
        dst = self.workspace.config_dir / backup_name
        content = src.read_text(encoding="utf-8")
        atomic_write_text(dst, content, mode=0o600)
        apply_owner_only_acl(dst)
        return dst

    def restore_auth_yaml(self, backup_path: str | Path) -> bool:
        """Restore auth.yaml from a backup path and remove the backup file."""
        bak = Path(backup_path)
        if not bak.exists():
            return False
        content = bak.read_text(encoding="utf-8")
        atomic_write_text(self.workspace.auth_yaml, content, mode=0o600)
        apply_owner_only_acl(self.workspace.auth_yaml)
        bak.unlink(missing_ok=True)
        return True


def apply_owner_only_acl(
    path: str | Path,
    *,
    os_name: str | None = None,
    run: Callable[..., Any] = subprocess.run,
    user: str | None = None,
) -> Path:
    """Apply owner-only ACL: chmod 0600/0700 on POSIX; owner-only NTFS DACL via icacls on Windows."""
    target = Path(path)
    name = os_name if os_name is not None else os.name
    if name == "nt":
        username = user or os.environ.get("USERNAME") or os.environ.get("USER") or "SYSTEM"
        grant = "(OI)(CI)F" if target.is_dir() else "(R,W)"
        run(
            ["icacls", str(target), "/inheritance:r", "/grant:r", f"{username}:{grant}"],
            check=True, capture_output=True,
        )
    else:
        target.chmod(0o700 if target.is_dir() else 0o600)
    return target
