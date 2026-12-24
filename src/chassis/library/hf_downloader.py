"""Hugging Face Hub browser, optional HF_TOKEN storage, and Xet-accelerated SHA-256 downloader."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from chassis.core.config_store import read_json
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]]

STARTER_MODELS_PATH = Path(__file__).parent / "starter_models.json"


@dataclass
class DownloadResult:
    repo_id: str
    filename: str
    dest_path: Path
    size_bytes: int
    sha256: str
    xet_enabled: bool


def load_starter_models(
    *,
    max_vram_mib: int | None = None,
    max_ram_mib: int | None = None,
    selected_engines: list[str] | None = None,
    include_upcoming: bool = True,
) -> list[dict[str, Any]]:
    """Load the versioned VRAM-tiered starter_models.json catalog, optionally filtered by hardware/engines."""
    data = read_json(STARTER_MODELS_PATH)
    models: list[dict[str, Any]] = list(data.get("models", []))
    engine_set = set(selected_engines) if selected_engines else None

    filtered: list[dict[str, Any]] = []
    for entry in models:
        if not include_upcoming and not str(entry.get("hf_repo") or "").strip():
            continue
        if max_vram_mib is not None:
            min_vram = int(entry.get("min_vram_mib", 0))
            if min_vram > max_vram_mib:
                continue
        if max_ram_mib is not None:
            min_ram = int(entry.get("min_ram_mib", 0))
            if min_ram > max_ram_mib:
                continue
        if engine_set is not None:
            rec_engines = entry.get("recommended_engines") or []
            if rec_engines and not (engine_set & set(rec_engines)):
                continue
        filtered.append(entry)
    return filtered


class HuggingFaceClient:
    """Searches HF Hub and downloads artifacts with optional HF_TOKEN, Xet acceleration, and EgressWatchdog."""

    def __init__(
        self,
        workspace: Workspace,
        secrets: SecretsStore,
        *,
        proxy_url: str | None = None,
        api_base_url: str = "https://huggingface.co",
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.workspace = workspace
        self.secrets = secrets
        self.proxy_url = proxy_url
        self.api_base_url = api_base_url.rstrip("/")
        self.on_progress = on_progress

    def get_token(self) -> str | None:
        return self.secrets.get_secret("HF_TOKEN")

    def save_token(self, token: str) -> None:
        self.secrets.set_secret("HF_TOKEN", token.strip())

    def has_token(self) -> bool:
        return bool(self.get_token())

    def _headers(self) -> dict[str, str]:
        token = self.get_token()
        if token:
            return {"Authorization": f"Bearer {token}"}
        return {}

    def _xet_env_ready(self) -> bool:
        """Enable HF Xet high-performance transfer flags inside the download environment."""
        os.environ.setdefault("HF_HUB_CACHE", str(self.workspace.hf_cache_dir))
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        return True

    async def search_models(
        self,
        query: str,
        *,
        limit: int = 20,
        filter_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "search": query,
            "limit": max(1, min(limit, 100)),
            "sort": "downloads",
            "direction": "-1",
        }
        if filter_tag:
            params["filter"] = filter_tag
        async with httpx.AsyncClient(
            proxy=self.proxy_url,
            headers=self._headers(),
            timeout=20.0,
        ) as client:
            resp = await client.get(f"{self.api_base_url}/api/models", params=params)
            resp.raise_for_status()
            items = resp.json()
        return [
            {
                "repo_id": item.get("id") or item.get("modelId"),
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "gated": bool(item.get("gated", False)),
                "tags": item.get("tags", []),
            }
            for item in items
            if isinstance(item, dict)
        ]

    async def list_repo_files(self, repo_id: str) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(
            proxy=self.proxy_url,
            headers=self._headers(),
            timeout=20.0,
        ) as client:
            resp = await client.get(f"{self.api_base_url}/api/models/{repo_id}/tree/main")
            resp.raise_for_status()
            entries = resp.json()
        files: list[dict[str, Any]] = []
        for item in entries:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
            files.append(
                {
                    "path": item.get("path"),
                    "size_bytes": int(lfs.get("size") or item.get("size") or 0),
                    "sha256": lfs.get("oid"),
                }
            )
        return files

    async def download_file(
        self,
        repo_id: str,
        filename: str,
        *,
        dest_subdir: str | None = None,
        expected_sha256: str | None = None,
    ) -> DownloadResult:
        """Download a file from HF Hub (via EgressWatchdog when set), stream progress, and verify SHA-256."""
        self.workspace.ensure_layout()
        xet_enabled = self._xet_env_ready()

        safe_repo_dir = dest_subdir or repo_id.replace("/", "__")
        target_dir = (self.workspace.models_dir / safe_repo_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (target_dir / Path(filename).name).resolve()
        tmp_path = target_dir / f".{dest_path.name}.part"

        url = f"{self.api_base_url}/{repo_id}/resolve/main/{filename}"
        hasher = hashlib.sha256()
        downloaded = 0

        try:
            async with httpx.AsyncClient(
                proxy=self.proxy_url,
                headers=self._headers(),
                follow_redirects=True,
                timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0),
            ) as client, client.stream("GET", url) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length") or 0)
                with tmp_path.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if self.on_progress is not None:
                            await self.on_progress(
                                {
                                    "type": "download_progress",
                                    "repo_id": repo_id,
                                    "filename": filename,
                                    "downloaded_bytes": downloaded,
                                    "total_bytes": total_bytes,
                                }
                            )

            actual_sha = hasher.hexdigest()
            if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                tmp_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {repo_id}/{filename}: "
                    f"expected {expected_sha256}, got {actual_sha}"
                )

            os.replace(tmp_path, dest_path)
            return DownloadResult(
                repo_id=repo_id,
                filename=filename,
                dest_path=dest_path,
                size_bytes=downloaded,
                sha256=actual_sha,
                xet_enabled=xet_enabled,
            )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
