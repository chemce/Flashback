from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

APP_VERSION = "0.6"
GITHUB_REPO = "chemce/Flashback"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
GITHUB_RELEASES_PAGE = f"https://github.com/{GITHUB_REPO}/releases"

DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Extract numeric version tuple from strings like 'v0.5', '0.6.1', 'v1.0-beta'."""
    nums = [int(x) for x in re.findall(r"\d+", str(version_str or ""))]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    a = list(parse_version_tuple(latest))
    b = list(parse_version_tuple(current))
    max_len = max(len(a), len(b))
    a.extend([0] * (max_len - len(a)))
    b.extend([0] * (max_len - len(b)))
    return tuple(a) > tuple(b)


@dataclass
class AppUpdateState:
    current_version: str = APP_VERSION
    latest_version: str = APP_VERSION
    update_available: bool = False
    release_name: str = ""
    release_notes: str = ""
    release_url: str = GITHUB_RELEASES_PAGE
    asset_name: str = ""
    asset_size_bytes: int = 0
    download_url: str = ""
    checked_at: float = 0.0
    downloading: bool = False
    progress_pct: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    ready_installer_path: str = ""
    error: str | None = None
    _download_task: asyncio.Task[None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_version": self.current_version,
            "latest_version": self.latest_version,
            "update_available": self.update_available,
            "release_name": self.release_name,
            "release_notes": self.release_notes,
            "release_url": self.release_url,
            "asset_name": self.asset_name,
            "asset_size_bytes": self.asset_size_bytes,
            "download_url": self.download_url,
            "downloading": self.downloading,
            "progress_pct": round(self.progress_pct, 1),
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "ready_installer_path": self.ready_installer_path,
            "has_installer_ready": bool(
                self.ready_installer_path and Path(self.ready_installer_path).is_file()
            ),
            "error": self.error,
        }


_update_state = AppUpdateState()


def get_update_state() -> AppUpdateState:
    return _update_state


async def check_for_app_update(
    storage_dir: Path, force: bool = False
) -> dict[str, Any]:
    """Query GitHub latest release and update cached AppUpdateState."""
    st = _update_state
    now = time.time()
    if not force and st.checked_at > 0 and (now - st.checked_at) < 900:
        return st.to_dict()

    st.error = None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"Flashback/{APP_VERSION}",
    }
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(GITHUB_LATEST_RELEASE_API, headers=headers)
            if resp.status_code == 404:
                st.checked_at = now
                st.update_available = False
                return st.to_dict()
            resp.raise_for_status()
            data = resp.json()

        tag = str(data.get("tag_name") or "").strip()
        latest_ver = tag.lstrip("vV") or APP_VERSION
        st.latest_version = latest_ver
        st.update_available = is_newer_version(latest_ver, APP_VERSION)
        st.release_name = str(data.get("name") or f"Flashback v{latest_ver}").strip()
        st.release_notes = str(data.get("body") or "").strip()[:2000]
        st.release_url = str(data.get("html_url") or GITHUB_RELEASES_PAGE).strip()

        exe_asset = None
        for asset in data.get("assets") or []:
            name = str(asset.get("name") or "")
            if name.lower().endswith(".exe"):
                exe_asset = asset
                if "setup" in name.lower() or "flashback" in name.lower():
                    break

        if exe_asset:
            st.asset_name = str(exe_asset.get("name") or "")
            st.asset_size_bytes = int(exe_asset.get("size") or 0)
            st.download_url = str(exe_asset.get("browser_download_url") or "")
            candidate = storage_dir / "updates" / st.asset_name
            if candidate.is_file() and (
                st.asset_size_bytes == 0 or candidate.stat().st_size == st.asset_size_bytes
            ):
                st.ready_installer_path = str(candidate)
                st.progress_pct = 100.0
            else:
                st.ready_installer_path = ""
        else:
            st.asset_name = ""
            st.asset_size_bytes = 0
            st.download_url = ""
            st.ready_installer_path = ""

        st.checked_at = now
    except Exception as exc:
        st.error = f"Impossible de vérifier les mises à jour : {exc}"

    return st.to_dict()


async def _run_download(storage_dir: Path) -> None:
    st = _update_state
    updates_dir = storage_dir / "updates"
    updates_dir.mkdir(parents=True, exist_ok=True)
    target = updates_dir / (st.asset_name or f"Flashback_Setup_v{st.latest_version}.exe")
    part = target.with_suffix(".exe.part")

    st.downloading = True
    st.error = None
    st.downloaded_bytes = 0
    st.total_bytes = st.asset_size_bytes
    st.progress_pct = 0.0

    try:
        headers = {"User-Agent": f"Flashback/{APP_VERSION}"}
        async with httpx.AsyncClient(timeout=None, follow_redirects=True) as client:
            async with client.stream("GET", st.download_url, headers=headers) as resp:
                resp.raise_for_status()
                header_total = int(resp.headers.get("content-length") or 0)
                if header_total > 0:
                    st.total_bytes = header_total
                with part.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=131072):
                        fh.write(chunk)
                        st.downloaded_bytes += len(chunk)
                        if st.total_bytes > 0:
                            st.progress_pct = min(
                                100.0, (st.downloaded_bytes / st.total_bytes) * 100.0
                            )
        part.replace(target)
        st.ready_installer_path = str(target)
        st.progress_pct = 100.0
    except Exception as exc:
        st.error = f"Téléchargement impossible : {exc}"
        try:
            part.unlink(missing_ok=True)
        except Exception:
            pass
    finally:
        st.downloading = False


async def start_update_download(storage_dir: Path) -> dict[str, Any]:
    st = _update_state
    if not st.download_url:
        await check_for_app_update(storage_dir, force=True)
    if not st.download_url:
        return {
            **st.to_dict(),
            "status": "no_asset",
        }
    if st.ready_installer_path and Path(st.ready_installer_path).is_file():
        return {
            **st.to_dict(),
            "status": "ready",
        }
    if st.downloading and st._download_task and not st._download_task.done():
        return {
            **st.to_dict(),
            "status": "downloading",
        }
    st._download_task = asyncio.create_task(_run_download(storage_dir))
    return {
        **st.to_dict(),
        "status": "started",
    }


def launch_downloaded_installer() -> dict[str, Any]:
    st = _update_state
    path = Path(st.ready_installer_path) if st.ready_installer_path else None
    if not path or not path.is_file():
        return {"status": "missing", "release_url": st.release_url}
    if os.name == "nt":
        subprocess.Popen(
            [str(path)],
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )
    return {"status": "launched", "installer_path": str(path)}
