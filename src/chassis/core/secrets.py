"""Zero-leakage secret storage for secrets.env and llama-swap auth.yaml."""

from __future__ import annotations

import hashlib
import os
import secrets as py_secrets
import shutil
from pathlib import Path
from typing import Any

from chassis.core.config_store import atomic_write_text, atomic_write_yaml, read_yaml
from chassis.core.workspace import Workspace


def hash_api_key(plaintext_key: str) -> str:
    """Return a llama-swap compatible `sha256:<hex>` hash of a Bearer key."""
    digest = hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def generate_api_key(prefix: str = "chs_") -> str:
    """Generate a high-entropy Bearer API key."""
    return f"{prefix}{py_secrets.token_urlsafe(32)}"


class SecretsStore:
    """Manages chmod-0600 `config/secrets.env` and `config/auth.yaml`."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    # ------------------------------------------------------------------
    # Control-plane secrets.env (HF_TOKEN, admin tokens, etc.)
    # ------------------------------------------------------------------
    def load_env(self) -> dict[str, str]:
        path = self.workspace.secrets_env
        if not path.exists():
            return {}
        result: dict[str, str] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            result[key] = val
        return result

    def save_env(self, values: dict[str, str]) -> Path:
        lines = [
            "# Chassis control-plane secrets (chmod 0600). Never mounted into workers.",
        ]
        for key in sorted(values):
            val = values[key].replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{key}="{val}"')
        content = "\n".join(lines) + "\n"
        atomic_write_text(self.workspace.secrets_env, content, mode=0o600)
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
    # Inference router auth.yaml (llama-swap authFile with sha256: hashes)
    # ------------------------------------------------------------------
    def load_auth_keys(self) -> list[str]:
        path = self.workspace.auth_yaml
        if not path.exists():
            return []
        data: Any = read_yaml(path)
        if isinstance(data, dict):
            keys = data.get("apiKeys", [])
            return [str(k) for k in keys] if isinstance(keys, list) else []
        return []

    def write_auth_keys(self, hashed_keys: list[str]) -> Path:
        """Write sha256-hashed keys to config/auth.yaml with chmod 0600."""
        for key in hashed_keys:
            if not key.startswith("sha256:"):
                raise ValueError("auth.yaml must only store 'sha256:' hashed keys")
        payload = {"apiKeys": list(dict.fromkeys(hashed_keys))}
        atomic_write_yaml(self.workspace.auth_yaml, payload, mode=0o600)
        return self.workspace.auth_yaml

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
        return hashed in self.load_auth_keys()

    def backup_auth_yaml(self, backup_name: str = "auth.yaml.lease.bak") -> Path | None:
        """Copy current auth.yaml (if present) to a chmod-0600 backup file."""
        src = self.workspace.auth_yaml
        if not src.exists():
            return None
        dst = self.workspace.config_dir / backup_name
        shutil.copy2(src, dst)
        if os.name == "posix":
            os.chmod(dst, 0o600)
        return dst

    def restore_auth_yaml(self, backup_path: str | Path) -> bool:
        """Restore auth.yaml from a backup path and remove the backup file."""
        bak = Path(backup_path)
        if not bak.exists():
            return False
        content = bak.read_text(encoding="utf-8")
        atomic_write_text(self.workspace.auth_yaml, content, mode=0o600)
        bak.unlink(missing_ok=True)
        return True
