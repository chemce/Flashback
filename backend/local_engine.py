from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

ENGINE_PORT_EMBED = 8766
ENGINE_PORT_GEN = 8767
LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: str  # "embedding" | "chat" | "vlm"
    size_mb: int
    quant: str
    badge: str
    recommended: bool
    languages: str
    description: str
    filename: str
    url: str
    mmproj_filename: str | None = None
    mmproj_url: str | None = None
    capabilities: tuple[str, ...] = ()

    def effective_capabilities(self) -> tuple[str, ...]:
        return self.capabilities if self.capabilities else (self.category,)

    def supports(self, role: str) -> bool:
        return role in self.effective_capabilities()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "capabilities": list(self.effective_capabilities()),
            "size_mb": self.size_mb,
            "quant": self.quant,
            "badge": self.badge,
            "recommended": self.recommended,
            "languages": self.languages,
            "description": self.description,
            "filename": self.filename,
            "mmproj_filename": self.mmproj_filename,
        }


MODEL_CATALOG: list[ModelSpec] = [
    # --- Embeddings ---
    ModelSpec(
        id="text-embedding-nomic-embed-text-v1.5",
        name="Nomic Embed v1.5",
        category="embedding",
        size_mb=80,
        quant="Q4_K_M",
        badge="Rapide · 80 Mo",
        recommended=False,
        languages="FR / EN",
        description="Ultraléger (80 Mo) et très rapide pour la vectorisation locale.",
        filename="nomic-embed-text-v1.5.Q4_K_M.gguf",
        url="https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf",
    ),
    ModelSpec(
        id="Qwen3-Embedding-0.6B",
        name="Qwen3 Embedding 0.6B",
        category="embedding",
        size_mb=610,
        quant="Q8_0",
        badge="Multilingue",
        recommended=False,
        languages="FR / AR / EN",
        description="Haute précision multilingue (Français, Arabe, Anglais, 100+ langues).",
        filename="Qwen3-Embedding-0.6B-Q8_0.gguf",
        url="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf",
    ),
    ModelSpec(
        id="bge-m3",
        name="BGE-M3 Multilingue",
        category="embedding",
        size_mb=605,
        quant="Q8_0",
        badge="Recommandé",
        recommended=True,
        languages="FR / AR / EN",
        description="Modèle dense robuste sur longs extraits et multilingue natif.",
        filename="bge-m3-q8_0.gguf",
        url="https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf",
    ),
    # --- Chat / RAG ---
    ModelSpec(
        id="Qwen3-1.7B",
        name="Qwen3 1.7B",
        category="chat",
        size_mb=1223,
        quant="Q4_K_M",
        badge="Léger CPU",
        recommended=False,
        languages="FR / AR / EN",
        description="Compact (~1,2 Go) et réactif sur PC modeste ou sans carte graphique.",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        url="https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
    ),
    ModelSpec(
        id="Qwen2.5-3B-Instruct",
        name="Qwen 2.5 3B Instruct",
        category="chat",
        size_mb=2007,
        quant="Q4_K_M",
        badge="Polyvalent",
        recommended=False,
        languages="FR / AR / EN",
        description="Meilleur compromis rapidité / qualité RAG et multilingue.",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        url="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
    ModelSpec(
        id="Llama-3.2-3B-Instruct",
        name="Llama 3.2 3B Instruct",
        category="chat",
        size_mb=1926,
        quant="Q4_K_M",
        badge="Rapide",
        recommended=False,
        languages="FR / EN",
        description="Fluide, réponses claires et directes en français et anglais.",
        filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        url="https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    ),
    ModelSpec(
        id="Qwen3-4B",
        name="Qwen3 4B",
        category="chat",
        size_mb=2382,
        quant="Q4_K_M",
        badge="Avancé",
        recommended=False,
        languages="FR / AR / EN",
        description="Raisonnement avancé pour questions complexes et recherche croisée.",
        filename="Qwen3-4B-Q4_K_M.gguf",
        url="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
    ),
    ModelSpec(
        id="Qwen2.5-7B-Instruct",
        name="Qwen 2.5 7B Instruct",
        category="chat",
        size_mb=4466,
        quant="Q4_K_M",
        badge="Haute précision",
        recommended=False,
        languages="FR / AR / EN",
        description="Qualité maximale pour RAG (conseillé avec 8+ Go de RAM/VRAM libre).",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        url="https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
    # --- Tout-en-un : Chat + Vision (Omni) ---
    ModelSpec(
        id="LFM3-Omni-2B",
        name="LFM3 Omni 2B (Chat + Vision)",
        category="omni",
        capabilities=("chat", "vlm"),
        size_mb=1532,
        quant="Q4_K_M",
        badge="2-en-1 Chat+VLM",
        recommended=False,
        languages="FR / AR / EN",
        description="Modèle hybride LiquidAI : fonctionne à la fois comme Chat / RAG et Vision (VLM) sans recharger de modèle.",
        filename="LFM3-Omni-2B-Q4_K_M.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_K_M.gguf",
        mmproj_filename="mmproj-LFM3-Omni-2B-Q8_0.gguf",
        mmproj_url="https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-Q8_0.gguf",
    ),
    # --- Vision / VLM ---
    ModelSpec(
        id="LFM3-VL-2B",
        name="LFM3 VL 2B",
        category="vlm",
        capabilities=("vlm",),
        size_mb=1242,
        quant="Q4_K_M",
        badge="Recommandé · FR/AR",
        recommended=True,
        languages="FR / AR / EN",
        description="Modèle Vision compact LiquidAI (~1,2 Go), rapide pour OCR et descriptions visuelles.",
        filename="LFM3-VL-2B-Q4_K_M.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-Q4_K_M.gguf",
        mmproj_filename="mmproj-LFM3-VL-2B-Q8_0.gguf",
        mmproj_url="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-Q8_0.gguf",
    ),
    ModelSpec(
        id="Qwen2.5-VL-3B-Instruct",
        name="Qwen 2.5 VL 3B",
        category="vlm",
        capabilities=("vlm",),
        size_mb=2646,
        quant="Q4_K_M",
        badge="OCR avancé",
        recommended=False,
        languages="FR / AR / EN",
        description="Très bon OCR (français/arabe/anglais) et lecture de captures web/vidéo.",
        filename="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        url="https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        mmproj_url="https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
    ),
    ModelSpec(
        id="Qwen2.5-VL-7B-Instruct",
        name="Qwen 2.5 VL 7B",
        category="vlm",
        capabilities=("vlm",),
        size_mb=5280,
        quant="Q4_K_M",
        badge="Haute précision",
        recommended=False,
        languages="FR / AR / EN",
        description="Compréhension visuelle et lecture de détails très haute précision.",
        filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        url="https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        mmproj_url="https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
    ),
    # --- OCR (Extraction rapide de texte dans les images) ---
    ModelSpec(
        id="SmolVLM-256M-Instruct",
        name="SmolVLM 256M OCR",
        category="ocr",
        capabilities=("ocr",),
        size_mb=266,
        quant="Q8_0",
        badge="Ultra-léger · 266 Mo",
        recommended=False,
        languages="FR / EN",
        description="Modèle OCR/Vision ultra-léger (266 Mo) et très rapide sur CPU sans carte graphique.",
        filename="SmolVLM-256M-Instruct-Q8_0.gguf",
        url="https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf",
        mmproj_filename="mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
        mmproj_url="https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
    ),
    ModelSpec(
        id="SmolVLM2-256M-Video-Instruct",
        name="SmolVLM2 256M Écran/Vidéo",
        category="ocr",
        capabilities=("ocr",),
        size_mb=266,
        quant="Q8_0",
        badge="Écrans & Diapos · 266 Mo",
        recommended=False,
        languages="FR / EN",
        description="Compact (266 Mo) et optimisé pour lire le texte sur les captures d'écran et vidéos.",
        filename="SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
        url="https://huggingface.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF/resolve/main/SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
        mmproj_filename="mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
        mmproj_url="https://huggingface.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF/resolve/main/mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
    ),
    ModelSpec(
        id="SmolVLM-500M-Instruct",
        name="SmolVLM 500M OCR",
        category="ocr",
        capabilities=("ocr",),
        size_mb=520,
        quant="Q8_0",
        badge="Rapide CPU · 520 Mo",
        recommended=False,
        languages="FR / EN",
        description="Bon équilibre vitesse/précision (~520 Mo) pour extraire le texte sur PC standard.",
        filename="SmolVLM-500M-Instruct-Q8_0.gguf",
        url="https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        mmproj_filename="mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
        mmproj_url="https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
    ),
]

MODEL_BY_ID: dict[str, ModelSpec] = {m.id: m for m in MODEL_CATALOG}


@dataclass
class DownloadState:
    target_id: str
    status: str = "idle"  # queued | downloading | extracting | done | error | cancelled
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    speed_bps: float = 0.0
    label: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.target_id,
            "status": self.status,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "percent": round(self.percent, 1),
            "speed_bps": round(self.speed_bps, 0),
            "label": self.label,
            "error": self.error,
        }


class LocalEngineError(Exception):
    """Raised when the built-in llama-server engine fails to install or run."""


class LocalEngineManager:
    """Manages built-in model downloads and llama-server child processes."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = Path(storage_dir).resolve()
        self.engine_dir = self.storage_dir / "engine"
        self.models_dir = self.storage_dir / "models"
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._downloads: dict[str, DownloadState] = {}
        self._download_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_flags: set[str] = set()
        self._pause_flags: set[str] = set()
        self._engine_install_lock = asyncio.Lock()
        self._engine_update_cache: tuple[float, dict[str, Any]] | None = None
        self._engine_update_task: asyncio.Task[Path] | None = None

        self._embed_lock = asyncio.Lock()
        self._gen_lock = asyncio.Lock()
        self._embed_proc: subprocess.Popen[bytes] | None = None
        self._embed_model_id: str = ""
        self._gen_proc: subprocess.Popen[bytes] | None = None
        self._gen_model_id: str = ""

    def set_storage_dir(self, new_dir: Path) -> None:
        self.storage_dir = Path(new_dir).resolve()
        self.engine_dir = self.storage_dir / "engine"
        self.models_dir = self.storage_dir / "models"
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Paths & Installed Inspection
    # ------------------------------------------------------------------

    def _seed_bundled_engine_if_needed(self) -> None:
        if not getattr(sys, "frozen", False):
            return
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        local_bin = self.engine_dir / exe_name
        if local_bin.is_file():
            return
        bundled_dir = Path(sys.executable).resolve().parent / "engine"
        if not (bundled_dir / exe_name).is_file():
            return
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        for item in bundled_dir.iterdir():
            if item.is_file() and item.suffix.lower() != ".log":
                dest = self.engine_dir / item.name
                if not dest.exists():
                    shutil.copy2(item, dest)

    def get_engine_binary(self) -> Path | None:
        self._seed_bundled_engine_if_needed()
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        local_bin = self.engine_dir / exe_name
        if local_bin.is_file():
            return local_bin
        in_path = shutil.which(exe_name)
        return Path(in_path) if in_path else None

    def get_engine_meta(self) -> dict[str, Any]:
        meta_file = self.engine_dir / "engine_meta.json"
        if meta_file.is_file():
            try:
                return json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def model_folder(self, spec: ModelSpec) -> Path:
        return self.models_dir / spec.category / spec.id

    def model_file_path(self, spec: ModelSpec) -> Path:
        return self.model_folder(spec) / spec.filename

    def mmproj_file_path(self, spec: ModelSpec) -> Path | None:
        if not spec.mmproj_filename:
            return None
        return self.model_folder(spec) / spec.mmproj_filename

    def is_model_installed(self, model_id: str) -> bool:
        spec = MODEL_BY_ID.get(model_id)
        if not spec:
            return False
        m_path = self.model_file_path(spec)
        if not m_path.is_file() or m_path.stat().st_size < 1024 * 1024:
            return False
        mm_path = self.mmproj_file_path(spec)
        if mm_path is not None:
            if not mm_path.is_file() or mm_path.stat().st_size < 1024 * 1024:
                return False
        return True

    def installed_disk_bytes(self, spec: ModelSpec) -> int:
        folder = self.model_folder(spec)
        if not folder.exists():
            return 0
        return sum(
            f.stat().st_size
            for f in folder.glob("*")
            if f.is_file() and not f.name.endswith(".part")
        )

    def list_installed_ids(self, category: str | None = None) -> list[str]:
        res: list[str] = []
        for spec in MODEL_CATALOG:
            if category and not spec.supports(category):
                continue
            if self.is_model_installed(spec.id):
                res.append(spec.id)
        return res

    def pick_local_model(self, category: str, configured_name: str = "") -> str:
        installed = self.list_installed_ids(category)
        if not installed:
            return ""
        cfg_clean = (configured_name or "").strip()
        if cfg_clean in installed:
            return cfg_clean
        # Case-insensitive or stem match
        low_cfg = cfg_clean.lower()
        for mid in installed:
            if mid.lower() == low_cfg or (low_cfg and low_cfg in mid.lower()):
                return mid
        # Prefer recommended model if installed, otherwise first installed
        for mid in installed:
            if MODEL_BY_ID[mid].recommended:
                return mid
        return installed[0]

    def has_any_installed_model(self) -> bool:
        return len(self.list_installed_ids()) > 0

    def _partial_download_state(self, spec: ModelSpec) -> DownloadState | None:
        folder = self.model_folder(spec)
        if not folder.exists():
            return None
        dest_model = self.model_file_path(spec)
        part_model = dest_model.with_name(dest_model.name + ".part")
        dest_mm = self.mmproj_file_path(spec)
        part_mm = dest_mm.with_name(dest_mm.name + ".part") if dest_mm else None

        has_part = part_model.is_file() or bool(part_mm and part_mm.is_file())
        if not has_part:
            return None

        downloaded = 0
        if part_model.is_file():
            downloaded += part_model.stat().st_size
        elif dest_model.is_file():
            downloaded += dest_model.stat().st_size
        if part_mm and part_mm.is_file():
            downloaded += part_mm.stat().st_size
        elif dest_mm and dest_mm.is_file():
            downloaded += dest_mm.stat().st_size

        total = max(downloaded, spec.size_mb * 1024 * 1024)
        pct = min(99.5, (downloaded / total) * 100.0) if total > 0 else 0.0
        return DownloadState(
            target_id=spec.id,
            status="paused",
            downloaded_bytes=downloaded,
            total_bytes=total,
            percent=pct,
            speed_bps=0.0,
            label="En pause",
        )

    def get_status(self) -> dict[str, Any]:
        engine_bin = self.get_engine_binary()
        engine_meta = self.get_engine_meta()
        models_out: list[dict[str, Any]] = []
        for spec in MODEL_CATALOG:
            installed = self.is_model_installed(spec.id)
            dl = self._downloads.get(spec.id)
            if dl is None and not installed:
                dl = self._partial_download_state(spec)
            entry = spec.to_dict()
            entry["installed"] = installed
            entry["disk_bytes"] = self.installed_disk_bytes(spec) if installed else 0
            entry["download"] = dl.to_dict() if dl else None
            models_out.append(entry)

        engine_dl = self._downloads.get("__engine__")
        active_downloads = any(
            d.status in ("queued", "downloading", "extracting")
            for d in self._downloads.values()
        )
        return {
            "engine_installed": engine_bin is not None,
            "engine_path": str(engine_bin) if engine_bin else None,
            "engine_version": engine_meta.get("tag", ""),
            "engine_variant": engine_meta.get("variant", ""),
            "engine_download": engine_dl.to_dict() if engine_dl else None,
            "embed_running": self._is_proc_alive(self._embed_proc),
            "embed_model": self._embed_model_id if self._is_proc_alive(self._embed_proc) else "",
            "gen_running": self._is_proc_alive(self._gen_proc),
            "gen_model": self._gen_model_id if self._is_proc_alive(self._gen_proc) else "",
            "active_downloads": active_downloads,
            "unique_installed": len(self.list_installed_ids()),
            "installed_counts": {
                "embedding": len(self.list_installed_ids("embedding")),
                "chat": len(self.list_installed_ids("chat")),
                "vlm": len(self.list_installed_ids("vlm")),
            },
            "models": models_out,
        }

    # ------------------------------------------------------------------
    # Downloading Engine & GGUF Models
    # ------------------------------------------------------------------

    async def _stream_download_file(
        self,
        url: str,
        dest: Path,
        state: DownloadState,
        *,
        base_offset: int = 0,
        combined_total: int = 0,
    ) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_name(dest.name + ".part")
        last_tick = time.monotonic()
        bytes_since_tick = 0

        resume_from = part_path.stat().st_size if part_path.is_file() else 0
        req_headers: dict[str, str] = {}
        if resume_from > 0:
            req_headers["Range"] = f"bytes={resume_from}-"

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=15.0),
            follow_redirects=True,
        ) as client:
            async with client.stream("GET", url, headers=req_headers) as resp:
                if resp.status_code == 416 and resume_from > 0:
                    content_range = resp.headers.get("content-range", "")
                    total_part = content_range.split("/")[-1].strip() if "/" in content_range else ""
                    if total_part.isdigit() and int(total_part) == resume_from:
                        if dest.exists():
                            dest.unlink()
                        part_path.replace(dest)
                        return
                    part_path.unlink(missing_ok=True)
                    resume_from = 0
                    async with client.stream("GET", url) as resp2:
                        await self._consume_stream_response(
                            resp2, part_path, state, base_offset, combined_total, 0, last_tick, bytes_since_tick
                        )
                else:
                    await self._consume_stream_response(
                        resp, part_path, state, base_offset, combined_total, resume_from, last_tick, bytes_since_tick
                    )

        if state.target_id in self._cancel_flags or state.target_id in self._pause_flags:
            if state.target_id in self._cancel_flags:
                part_path.unlink(missing_ok=True)
            raise asyncio.CancelledError()

        if dest.exists():
            dest.unlink()
        part_path.replace(dest)

    async def _consume_stream_response(
        self,
        resp: httpx.Response,
        part_path: Path,
        state: DownloadState,
        base_offset: int,
        combined_total: int,
        resume_from: int,
        last_tick: float,
        bytes_since_tick: int,
    ) -> None:
        if resp.status_code >= 400:
            raise LocalEngineError(f"Téléchargement échoué (HTTP {resp.status_code}).")

        is_partial = resp.status_code == 206 and resume_from > 0
        downloaded_here = resume_from if is_partial else 0
        file_mode = "ab" if is_partial else "wb"

        resp_len = int(resp.headers.get("content-length") or 0)
        file_total = (resume_from + resp_len) if is_partial and resp_len > 0 else resp_len
        effective_total = combined_total or (base_offset + file_total)
        if effective_total > 0:
            state.total_bytes = max(state.total_bytes, effective_total)

        if is_partial:
            total_done = base_offset + downloaded_here
            state.downloaded_bytes = total_done
            if state.total_bytes > 0:
                state.percent = min(99.5, (total_done / state.total_bytes) * 100.0)

        with open(part_path, file_mode) as fp:
            async for chunk in resp.aiter_bytes(chunk_size=262144):
                if state.target_id in self._cancel_flags or state.target_id in self._pause_flags:
                    raise asyncio.CancelledError()
                fp.write(chunk)
                n = len(chunk)
                downloaded_here += n
                bytes_since_tick += n
                total_done = base_offset + downloaded_here
                state.downloaded_bytes = total_done
                if state.total_bytes > 0:
                    state.percent = min(99.5, (total_done / state.total_bytes) * 100.0)
                now = time.monotonic()
                dt = now - last_tick
                if dt >= 0.4:
                    state.speed_bps = bytes_since_tick / dt
                    bytes_since_tick = 0
                    last_tick = now

    async def _fetch_latest_engine_release(
        self, *, prefer_cpu: bool = False
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            rel_resp = await client.get(
                LLAMA_RELEASES_API,
                headers={"Accept": "application/vnd.github+json"},
            )
            if rel_resp.status_code >= 400:
                raise LocalEngineError(f"GitHub API HTTP {rel_resp.status_code}")
            releases = rel_resp.json()

        wanted_patterns = (
            ["win-cpu-x64.zip"] if prefer_cpu else ["win-vulkan-x64.zip", "win-cpu-x64.zip"]
        )
        for pat in wanted_patterns:
            for rel in releases:
                for asset in rel.get("assets", []):
                    name = str(asset.get("name", "")).lower()
                    if pat in name and name.endswith(".zip"):
                        return {
                            "tag": str(rel.get("tag_name", "")),
                            "variant": "cpu" if "cpu" in pat else "vulkan",
                            "asset": asset,
                        }
        raise LocalEngineError("Aucun binaire Windows llama-server trouvé dans les releases.")

    async def check_engine_update(self, *, force: bool = False) -> dict[str, Any]:
        installed = self.get_engine_binary() is not None
        meta = self.get_engine_meta()
        current_tag = str(meta.get("tag") or "").strip()
        current_variant = str(meta.get("variant") or "").strip()

        if (
            not force
            and self._engine_update_cache is not None
            and (time.monotonic() - self._engine_update_cache[0]) < 900.0
        ):
            cached = dict(self._engine_update_cache[1])
            cached["engine_installed"] = installed
            cached["current_version"] = current_tag
            cached["update_available"] = bool(
                installed and cached.get("latest_version") and cached["latest_version"] != current_tag
            )
            return cached

        try:
            prefer_cpu = current_variant == "cpu"
            latest = await self._fetch_latest_engine_release(prefer_cpu=prefer_cpu)
            latest_tag = str(latest["tag"]).strip()
            asset = latest["asset"]
            info = {
                "engine_installed": installed,
                "current_version": current_tag,
                "latest_version": latest_tag,
                "variant": latest["variant"],
                "size_bytes": int(asset.get("size") or 0),
                "update_available": bool(installed and latest_tag and latest_tag != current_tag),
                "error": None,
            }
            self._engine_update_cache = (time.monotonic(), dict(info))
            return info
        except Exception as exc:
            return {
                "engine_installed": installed,
                "current_version": current_tag,
                "latest_version": "",
                "variant": current_variant,
                "size_bytes": 0,
                "update_available": False,
                "error": str(exc),
            }

    async def ensure_engine_installed(
        self, *, prefer_cpu: bool = False, force_update: bool = False
    ) -> Path:
        existing = self.get_engine_binary()
        if existing is not None and not prefer_cpu and not force_update:
            return existing

        async with self._engine_install_lock:
            existing = self.get_engine_binary()
            if existing is not None and not prefer_cpu and not force_update:
                return existing

            if force_update:
                await self._stop_slot("embed")
                await self._stop_slot("gen")

            dl = DownloadState(
                target_id="__engine__",
                status="downloading",
                label="Recherche de mise à jour llama-server..." if force_update else "Recherche de llama-server...",
            )
            self._downloads["__engine__"] = dl

            try:
                latest = await self._fetch_latest_engine_release(prefer_cpu=prefer_cpu)
                chosen_asset = latest["asset"]
                chosen_tag = latest["tag"]
                chosen_variant = latest["variant"]

                dl.total_bytes = int(chosen_asset.get("size") or 0)
                dl.label = f"Téléchargement du moteur ({chosen_variant}, {chosen_tag})..."
                zip_path = self.engine_dir / "llama-server.zip"
                await self._stream_download_file(
                    chosen_asset["browser_download_url"],
                    zip_path,
                    dl,
                    combined_total=dl.total_bytes,
                )

                if force_update:
                    await self._stop_slot("embed")
                    await self._stop_slot("gen")

                dl.status = "extracting"
                dl.label = "Extraction du moteur..."
                await asyncio.to_thread(self._extract_engine_zip, zip_path)
                zip_path.unlink(missing_ok=True)

                meta = {
                    "tag": chosen_tag,
                    "variant": chosen_variant,
                    "asset": chosen_asset.get("name"),
                }
                (self.engine_dir / "engine_meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
                self._engine_update_cache = None
                dl.status = "done"
                dl.percent = 100.0
                dl.label = f"Moteur prêt ({chosen_tag})"
                final_bin = self.get_engine_binary()
                if final_bin is None:
                    raise LocalEngineError("llama-server.exe introuvable après extraction.")
                return final_bin
            except asyncio.CancelledError:
                dl.status = "cancelled"
                dl.label = "Téléchargement annulé"
                raise
            except Exception as exc:
                dl.status = "error"
                dl.error = str(exc)
                dl.label = "Erreur moteur"
                raise LocalEngineError(str(exc)) from exc

    def start_engine_update(self) -> bool:
        if self._engine_update_task and not self._engine_update_task.done():
            return False
        prefer_cpu = self.get_engine_meta().get("variant") == "cpu"
        self._engine_update_task = asyncio.create_task(
            self.ensure_engine_installed(prefer_cpu=prefer_cpu, force_update=True)
        )
        return True

    def _extract_engine_zip(self, zip_path: Path) -> None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                low = fname.lower()
                if low.endswith(".exe") or low.endswith(".dll"):
                    target = self.engine_dir / fname
                    with zf.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    async def _download_model_worker(self, model_id: str) -> None:
        spec = MODEL_BY_ID[model_id]
        dl = self._downloads.setdefault(
            model_id,
            DownloadState(
                target_id=model_id,
                status="downloading",
                total_bytes=spec.size_mb * 1024 * 1024,
                label=f"Préparation de {spec.name}...",
            ),
        )
        dl.status = "downloading"
        dl.error = None
        self._cancel_flags.discard(model_id)
        self._pause_flags.discard(model_id)

        try:
            if self.get_engine_binary() is None:
                dl.label = "Installation du moteur IA..."
                await self.ensure_engine_installed()

            # Compute exact remote sizes via HEAD when available
            model_len = 0
            mmproj_len = 0
            try:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    h1 = await client.head(spec.url)
                    model_len = int(h1.headers.get("content-length") or 0)
                    if spec.mmproj_url:
                        h2 = await client.head(spec.mmproj_url)
                        mmproj_len = int(h2.headers.get("content-length") or 0)
            except Exception:
                pass

            combined_total = model_len + mmproj_len
            if combined_total > 0:
                dl.total_bytes = combined_total

            dest_model = self.model_file_path(spec)
            model_already_done = (
                dest_model.is_file()
                and dest_model.stat().st_size > 1024 * 1024
                and (model_len == 0 or dest_model.stat().st_size == model_len)
            )
            if not model_already_done:
                dl.label = f"Téléchargement de {spec.name}..."
                await self._stream_download_file(
                    spec.url,
                    dest_model,
                    dl,
                    base_offset=0,
                    combined_total=combined_total,
                )

            if spec.mmproj_url and spec.mmproj_filename:
                dest_mm = self.mmproj_file_path(spec)
                assert dest_mm is not None
                mm_already_done = (
                    dest_mm.is_file()
                    and dest_mm.stat().st_size > 1024 * 1024
                    and (mmproj_len == 0 or dest_mm.stat().st_size == mmproj_len)
                )
                if not mm_already_done:
                    dl.label = f"Téléchargement du module Vision ({spec.name})..."
                    await self._stream_download_file(
                        spec.mmproj_url,
                        dest_mm,
                        dl,
                        base_offset=dest_model.stat().st_size,
                        combined_total=combined_total,
                    )

            dl.status = "done"
            dl.percent = 100.0
            dl.speed_bps = 0.0
            dl.label = "Installé"
        except asyncio.CancelledError:
            dl.speed_bps = 0.0
            if model_id in self._pause_flags:
                dl.status = "paused"
                dl.label = "En pause"
            else:
                dl.status = "cancelled"
                dl.label = "Annulé"
                self._cleanup_partial_files(spec)
        except Exception as exc:
            dl.status = "error"
            dl.speed_bps = 0.0
            dl.error = str(exc)
            dl.label = "Erreur"
            self._cleanup_partial_files(spec)

    def _cleanup_partial_files(self, spec: ModelSpec) -> bool:
        removed = False
        folder = self.model_folder(spec)
        if folder.exists():
            for p in folder.glob("*.part"):
                p.unlink(missing_ok=True)
                removed = True
        return removed

    def start_downloads(self, model_ids: list[str]) -> list[str]:
        started: list[str] = []
        for mid in model_ids:
            spec = MODEL_BY_ID.get(mid)
            if not spec:
                continue
            if self.is_model_installed(mid):
                continue
            existing_task = self._download_tasks.get(mid)
            if existing_task and not existing_task.done():
                continue
            self._pause_flags.discard(mid)
            self._cancel_flags.discard(mid)
            prev = self._downloads.get(mid) or self._partial_download_state(spec)
            if prev and prev.status == "paused":
                prev.status = "queued"
                prev.label = f"Reprise : {spec.name}..."
                prev.error = None
                self._downloads[mid] = prev
            else:
                self._downloads[mid] = DownloadState(
                    target_id=mid,
                    status="queued",
                    total_bytes=spec.size_mb * 1024 * 1024,
                    label=f"En attente : {spec.name}",
                )
            task = asyncio.create_task(self._download_model_worker(mid))
            self._download_tasks[mid] = task
            started.append(mid)
        return started

    async def pause_download(self, model_id: str) -> bool:
        self._pause_flags.add(model_id)
        self._cancel_flags.discard(model_id)
        task = self._download_tasks.get(model_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
            return True
        dl = self._downloads.get(model_id)
        if dl and dl.status in ("queued", "downloading"):
            dl.status = "paused"
            dl.speed_bps = 0.0
            dl.label = "En pause"
            return True
        return False

    async def cancel_download(self, model_id: str) -> bool:
        self._pause_flags.discard(model_id)
        self._cancel_flags.add(model_id)
        spec = MODEL_BY_ID.get(model_id)
        task = self._download_tasks.get(model_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
            return True
        dl = self._downloads.get(model_id)
        removed_parts = self._cleanup_partial_files(spec) if spec else False
        if dl and dl.status in ("queued", "downloading", "paused"):
            dl.status = "cancelled"
            dl.downloaded_bytes = 0
            dl.percent = 0.0
            dl.speed_bps = 0.0
            dl.label = "Annulé"
            return True
        return removed_parts

    async def delete_model(self, model_id: str) -> bool:
        spec = MODEL_BY_ID.get(model_id)
        if not spec:
            return False
        await self.cancel_download(model_id)
        if self._embed_model_id == model_id:
            await self._stop_slot("embed")
        if self._gen_model_id == model_id:
            await self._stop_slot("gen")

        folder = self.model_folder(spec)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        self._downloads.pop(model_id, None)
        return True

    # ------------------------------------------------------------------
    # Subprocess Management (llama-server.exe)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_proc_alive(proc: subprocess.Popen[bytes] | None) -> bool:
        return proc is not None and proc.poll() is None

    async def _stop_slot(self, slot: str) -> None:
        proc = self._embed_proc if slot == "embed" else self._gen_proc
        if slot == "embed":
            self._embed_proc = None
            self._embed_model_id = ""
        else:
            self._gen_proc = None
            self._gen_model_id = ""

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                await asyncio.to_thread(proc.wait, 3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    async def _wait_server_ready(self, port: int, proc: subprocess.Popen[bytes], timeout: float = 45.0) -> None:
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{port}/health"
        async with httpx.AsyncClient(timeout=2.5) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise LocalEngineError(f"llama-server arrêté prématurément (code {proc.returncode}).")
                try:
                    r = await client.get(url)
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.35)
        raise LocalEngineError("Délai dépassé lors du démarrage de llama-server.")

    async def ensure_model_running(self, slot: str, model_id: str) -> str:
        """Ensure the requested local model is loaded and return its OpenAI base URL."""
        spec = MODEL_BY_ID.get(model_id)
        if not spec or not self.is_model_installed(model_id):
            raise LocalEngineError(f"Modèle local non installé : {model_id}")

        binary = self.get_engine_binary()
        if binary is None:
            raise LocalEngineError("Moteur llama-server non installé.")

        lock = self._embed_lock if slot == "embed" else self._gen_lock
        port = ENGINE_PORT_EMBED if slot == "embed" else ENGINE_PORT_GEN

        async with lock:
            current_proc = self._embed_proc if slot == "embed" else self._gen_proc
            current_id = self._embed_model_id if slot == "embed" else self._gen_model_id
            if current_id == model_id and self._is_proc_alive(current_proc):
                return f"http://127.0.0.1:{port}"

            await self._stop_slot(slot)
            model_path = self.model_file_path(spec)
            mmproj_path = self.mmproj_file_path(spec)

            force_cpu = os.environ.get("FLASHBACK_FORCE_CPU", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            ngl_candidates = ("0",) if force_cpu else ("99", "0")
            for ngl_layers in ngl_candidates:
                ctx_size = "4096" if slot == "embed" else "6144"
                n_parallel = "1" if slot == "embed" else "2"
                cmd = [
                    str(binary),
                    "-m",
                    str(model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "-c",
                    ctx_size,
                    "-np",
                    n_parallel,
                    "-ngl",
                    ngl_layers,
                ]
                if slot == "embed":
                    cmd.extend(["--embeddings", "-b", ctx_size, "-ub", ctx_size])
                else:
                    cmd.extend(["--jinja", "--cache-reuse", "256"])
                if mmproj_path is not None:
                    cmd.extend(["--mmproj", str(mmproj_path), "--image-max-tokens", "1024"])

                log_file = self.engine_dir / f"{slot}.log"
                log_fp = open(log_file, "ab")
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(self.engine_dir),
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                        creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                finally:
                    log_fp.close()

                try:
                    await self._wait_server_ready(port, proc, timeout=50.0)
                    if slot == "embed":
                        self._embed_proc = proc
                        self._embed_model_id = model_id
                    else:
                        self._gen_proc = proc
                        self._gen_model_id = model_id
                    return f"http://127.0.0.1:{port}"
                except LocalEngineError:
                    if proc.poll() is None:
                        proc.kill()
                    if ngl_layers == "0":
                        raise
            raise LocalEngineError(f"Impossible de démarrer {spec.name}.")

    async def warmup_installed_models(
        self, embed_model: str = "", gen_model: str = ""
    ) -> None:
        """Preload installed embed & chat/VLM models concurrently so the first query is instant."""
        if self.get_engine_binary() is None:
            return
        tasks = []
        e_id = self.pick_local_model("embedding", embed_model)
        if e_id:
            tasks.append(self.ensure_model_running("embed", e_id))
        g_id = self.pick_local_model("chat", gen_model) or self.pick_local_model("vlm", gen_model)
        if g_id:
            tasks.append(self.ensure_model_running("gen", g_id))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        for task in list(self._download_tasks.values()):
            if not task.done():
                task.cancel()
        await self._stop_slot("embed")
        await self._stop_slot("gen")
