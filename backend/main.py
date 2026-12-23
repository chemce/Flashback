from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from database import (
    FlashbackConfig,
    FlashbackDB,
    build_chunk_embed_text,
    chunk_text,
    clean_noise_text,
    compute_content_hash,
    extract_domain,
    extract_rag_search_query,
    extract_site_filter_from_query,
    get_social_feed_key,
    is_video_url,
    load_config,
    migrate_storage_directory,
    rerank_and_deduplicate_rag_sources,
    save_config,
)
from lmstudio_client import (
    LMStudioError,
    chat_completion,
    clear_lmstudio_caches,
    describe_frame_vlm,
    describe_web_image_vlm,
    expand_query_multilingual,
    extract_image_search_query_vlm,
    extract_text_ocr_vlm,
    get_embeddings,
    get_last_vlm_error,
    get_single_embedding,
    is_reasoning_model,
    list_models,
    pick_chat_model,
    pick_vlm_model,
    stream_chat_completion,
    structure_page_text_llm,
)
from local_engine import LocalEngineError, LocalEngineManager, MODEL_BY_ID
from ocr_engine import clean_ocr_text, extract_text_from_image_b64, extract_text_from_image_path
from updater import (
    check_for_app_update,
    launch_downloaded_installer,
    start_update_download,
)
from visual_search import compute_visual_vector_from_b64
from youtube_handler import (
    chunk_transcript_entries,
    fetch_and_chunk_transcript,
    get_last_transcript_error,
    get_last_transcript_status,
    reset_last_transcript_state,
)


@dataclass
class ReindexStatus:
    running: bool = False
    mode: str = "idle"
    done: int = 0
    total: int = 0
    current_model: str = ""
    errors: int = 0
    last_error: str | None = None
    last_completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "mode": self.mode,
            "done": self.done,
            "total": self.total,
            "current_model": self.current_model,
            "errors": self.errors,
            "last_error": self.last_error,
            "last_completed_at": self.last_completed_at,
        }


@dataclass
class AppState:
    config: FlashbackConfig
    db: FlashbackDB
    engine: LocalEngineManager
    reindex: ReindexStatus = field(default_factory=ReindexStatus)
    reindex_task: asyncio.Task[None] | None = None
    warmup_task: asyncio.Task[None] | None = None


_state: AppState | None = None


def get_state() -> AppState:
    if _state is None:
        raise RuntimeError("Backend non initialisé.")
    return _state


def init_state(storage_dir: Path | None = None) -> AppState:
    global _state
    cfg = load_config(storage_dir)
    s_dir = Path(cfg.storage_dir)
    db = FlashbackDB(s_dir)
    db.purge_expired(cfg.retention_days)
    engine = LocalEngineManager(s_dir)
    _state = AppState(config=cfg, db=db, engine=engine)
    return _state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    st = init_state()
    if (
        not os.environ.get("PYTEST_CURRENT_TEST")
        and (st.config.ai_backend or "auto").lower() != "lmstudio"
        and st.engine.get_engine_binary() is not None
    ):
        st.warmup_task = asyncio.create_task(
            st.engine.warmup_installed_models(
                st.config.embedding_model,
                st.config.chat_model or st.config.vlm_model,
            )
        )
    yield
    if _state is not None:
        if _state.warmup_task and not _state.warmup_task.done():
            _state.warmup_task.cancel()
        if _state.reindex_task and not _state.reindex_task.done():
            _state.reindex_task.cancel()
        await _state.engine.shutdown()
        _state.db.close()


app = FastAPI(
    title="Flashback Local API",
    version="0.1.0",
    description="Serveur local RAG & mémoire Chrome pour l'extension Flashback",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension://.*|moz-extension://.*|extension://.*|https?://(localhost|127\.0\.0\.1)(:\d+)?)$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class CaptureRequest(BaseModel):
    url: str
    title: str = ""
    text: str = ""
    image_base64: str | None = None
    source_type: str = "web"
    video_id: str | None = None
    timestamp_sec: int | None = None
    is_image_page: bool = False
    is_video_page: bool = False
    is_pdf: bool = False
    force: bool = False
    video_key: str | None = None


class YouTubeCheckRequest(BaseModel):
    video_id: str
    title: str = ""
    url: str = ""
    image_base64: str | None = None
    transcript_segments: list[dict[str, Any]] | None = None
    transcript_language: str | None = None


class YouTubeCaptionAppendRequest(BaseModel):
    video_id: str
    title: str = ""
    image_base64: str | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = ""
    date_filter: str = "all"
    type_filter: str = "all"
    domain_filter: str = ""
    tag_filter: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    limit: int = Field(default=30, ge=1, le=100)
    multilingual: bool = True


class ImageSearchRequest(BaseModel):
    image_base64: str
    date_filter: str = "all"
    type_filter: str = "all"
    domain_filter: str = ""
    tag_filter: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    limit: int = Field(default=30, ge=1, le=100)


class AskRequest(BaseModel):
    question: str
    date_filter: str = "all"
    type_filter: str = "all"
    domain_filter: str = ""
    tag_filter: str = "all"
    date_from: str | None = None
    date_to: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    storage_dir: str | None = None
    ai_backend: str | None = None
    lmstudio_url: str | None = None
    embedding_model: str | None = None
    chat_model: str | None = None
    vlm_enabled: bool | None = None
    vlm_model: str | None = None
    ocr_enabled: bool | None = None
    ocr_model: str | None = None
    fast_ai_mode: bool | None = None
    ai_structuring_enabled: bool | None = None
    excluded_domains: list[str] | None = None
    youtube_interval_seconds: int | None = Field(default=None, ge=3, le=300)
    retention_days: int | None = Field(default=None, ge=0, le=3650)
    capture_paused: bool | None = None


class DownloadModelsRequest(BaseModel):
    model_ids: list[str] = Field(default_factory=list)
    activate: bool = True


class LocalModelActionRequest(BaseModel):
    model_id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_domain_excluded(url: str, excluded_domains: list[str]) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            return True
        if (parsed.hostname or "").lower() in ("127.0.0.1", "localhost") and parsed.port == 8765:
            return True
    except Exception:
        return True

    domain = extract_domain(url)
    if not domain:
        return True

    for pattern in excluded_domains:
        clean = pattern.strip().lower().lstrip("*.")
        if not clean:
            continue
        if domain == clean or domain.endswith(f".{clean}"):
            return True
    return False


def _can_use_builtin(state: AppState, category: str) -> bool:
    mode = (state.config.ai_backend or "auto").lower()
    if mode == "lmstudio":
        return False
    has_bin = state.engine.get_engine_binary() is not None
    has_mod = len(state.engine.list_installed_ids(category)) > 0
    if mode == "builtin":
        return True
    return has_bin and has_mod


async def _resolve_embed_endpoint(state: AppState) -> tuple[str, str]:
    if _can_use_builtin(state, "embedding"):
        local_id = state.engine.pick_local_model("embedding", state.config.embedding_model)
        if not local_id:
            raise LMStudioError("Aucun modèle d'embeddings local installé.")
        try:
            url = await state.engine.ensure_model_running("embed", local_id)
            return url, local_id
        except LocalEngineError as exc:
            raise LMStudioError(str(exc)) from exc
    return state.config.lmstudio_url, state.config.embedding_model


async def _embed_single(state: AppState, text: str) -> Any:
    try:
        url, model = await _resolve_embed_endpoint(state)
    except LMStudioError:
        return None
    return await get_single_embedding(url, text, model)


async def _embed_batch(
    state: AppState, texts: list[str], batch_size: int = 16
) -> tuple[list[Any], str]:
    url, model = await _resolve_embed_endpoint(state)
    vecs = await get_embeddings(url, texts, model, batch_size=batch_size)
    return vecs, model


async def _resolve_chat_endpoint(
    state: AppState, lm_info: dict[str, Any] | None = None
) -> tuple[str, str, bool]:
    if _can_use_builtin(state, "chat"):
        local_id = state.engine.pick_local_model("chat", state.config.chat_model)
        if not local_id:
            return "", "", True
        url = await state.engine.ensure_model_running("gen", local_id)
        return url, local_id, True

    mode = (state.config.ai_backend or "auto").lower()
    if mode != "builtin":
        info = lm_info if lm_info is not None else await list_models(state.config.lmstudio_url)
        if info.get("connected"):
            model = pick_chat_model(info.get("models", []), state.config.chat_model)
            return state.config.lmstudio_url, model, False

    # Fallback: if no dedicated Chat/Omni model is installed locally and LM Studio is offline,
    # allow an installed local VLM (e.g., LFM3-VL-2B) to handle text-only chat/RAG.
    if mode != "lmstudio" and state.engine.get_engine_binary() is not None:
        vlm_fallback = state.engine.pick_local_model(
            "vlm", state.config.chat_model or state.config.vlm_model
        )
        if vlm_fallback:
            url = await state.engine.ensure_model_running("gen", vlm_fallback)
            return url, vlm_fallback, True

    if mode == "builtin":
        return "", "", True
    return state.config.lmstudio_url, "", False


async def _resolve_vlm_endpoint(
    state: AppState, lm_info: dict[str, Any] | None = None
) -> tuple[str, str, bool]:
    if _can_use_builtin(state, "vlm"):
        local_id = state.engine.pick_local_model("vlm", state.config.vlm_model)
        if not local_id:
            return "", "", True
        url = await state.engine.ensure_model_running("gen", local_id)
        return url, local_id, True

    if state.config.vlm_model:
        return state.config.lmstudio_url, state.config.vlm_model, False

    info = lm_info if lm_info is not None else await list_models(state.config.lmstudio_url)
    if not info.get("connected"):
        return state.config.lmstudio_url, "", False
    model = pick_vlm_model(info.get("models", []), "")
    return state.config.lmstudio_url, model, False


async def _effective_ai_info(state: AppState) -> dict[str, Any]:
    lm_info = await list_models(state.config.lmstudio_url)
    engine_ok = state.engine.get_engine_binary() is not None
    local_ids = state.engine.list_installed_ids()
    mode = (state.config.ai_backend or "auto").lower()

    builtin_ready = (mode != "lmstudio") and engine_ok and len(local_ids) > 0
    lm_ready = (mode != "builtin") and bool(lm_info.get("connected"))
    active_backend = (
        "builtin"
        if (mode == "builtin" and engine_ok and len(local_ids) > 0) or (mode == "auto" and builtin_ready)
        else ("lmstudio" if lm_ready else "none")
    )
    merged_models = list(
        dict.fromkeys([*(local_ids if engine_ok else []), *(lm_info.get("models") or [])])
    )
    return {
        "connected": builtin_ready or lm_ready,
        "active_backend": active_backend,
        "builtin_ready": builtin_ready,
        "lmstudio_connected": bool(lm_info.get("connected")),
        "needs_setup": (not builtin_ready) and (not lm_info.get("connected")) and (mode != "lmstudio"),
        "models": merged_models,
        "local_models": local_ids,
        "lmstudio_models": lm_info.get("models") or [],
        "lm_info": lm_info,
    }


async def _run_embedding_job(rows: list[dict[str, Any]]) -> None:
    state = get_state()
    model = state.config.embedding_model

    batch_size = 16
    try:
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            texts = [
                build_chunk_embed_text(
                    title=r.get("title") or "",
                    domain=r.get("domain") or "",
                    created_at=r.get("created_at") or "",
                    chunk_text_val=r["chunk_text"],
                )
                for r in batch
            ]
            try:
                vecs, model_used = await _embed_batch(state, texts, batch_size=batch_size)
                updates = [(int(r["id"]), vec) for r, vec in zip(batch, vecs)]
                state.db.update_chunk_embeddings(updates, model_used or model)
            except LMStudioError as exc:
                state.reindex.errors += len(batch)
                state.reindex.last_error = str(exc)
            except Exception as exc:
                state.reindex.errors += len(batch)
                state.reindex.last_error = str(exc)

            state.reindex.done = min(len(rows), i + len(batch))
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


async def _extract_ocr_text(
    state: AppState,
    *,
    image_b64: str | None = None,
    image_path: Path | None = None,
) -> str:
    """Extract text from image using either built-in Windows OCR or a downloaded OCR/VLM model."""
    selected = (state.config.ocr_model or "windows-ocr").strip()
    if selected and selected != "windows-ocr":
        b64 = image_b64
        if not b64 and image_path and image_path.is_file():
            b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        if b64:
            spec = MODEL_BY_ID.get(selected)
            try:
                if spec and state.engine.is_model_installed(selected) and _can_use_builtin(state, "ocr"):
                    url = await state.engine.ensure_model_running("gen", selected)
                    raw = await extract_text_ocr_vlm(url, b64, selected)
                    cleaned = clean_ocr_text(raw)
                    if cleaned:
                        return cleaned
            except Exception:
                pass
    if image_path is not None:
        return await asyncio.to_thread(extract_text_from_image_path, image_path)
    if image_b64:
        return await asyncio.to_thread(extract_text_from_image_b64, image_b64)
    return ""


async def _run_ocr_enrich_job(targets: list[dict[str, Any]]) -> None:
    state = get_state()
    try:
        for idx, cap in enumerate(targets):
            img_rel = str(cap.get("image_path") or "").strip()
            img_path = state.db.images_dir / img_rel if img_rel else None
            if not img_path or not img_path.is_file():
                state.db.mark_ocr_status(int(cap["id"]), 1)
                state.reindex.done = idx + 1
                continue

            ocr_txt = await _extract_ocr_text(state, image_path=img_path)
            if ocr_txt:
                embed_input = f"{cap.get('title') or ''}\n[Texte image (OCR)]\n{ocr_txt}".strip()
                vec = await _embed_single(state, embed_input)
                state.db.add_ocr_text_to_capture(
                    int(cap["id"]),
                    ocr_txt,
                    vec,
                    state.config.embedding_model if vec is not None else None,
                )
            else:
                state.db.mark_ocr_status(int(cap["id"]), 1)

            state.reindex.done = idx + 1
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


async def _run_structure_all_job(
    targets: list[dict[str, Any]], chat_model: str, chat_url: str
) -> None:
    state = get_state()
    try:
        for idx, cap in enumerate(targets):
            title = cap.get("title") or cap.get("url") or ""
            url = cap.get("url") or ""
            full_text = cap.get("full_text") or ""
            is_yt_transcript = cap.get("source_type") == "youtube_transcript"
            structured = await structure_page_text_llm(
                chat_url,
                chat_model,
                title,
                url,
                full_text,
                fast_mode=state.config.fast_ai_mode,
                include_cleaned_text=not is_yt_transcript,
            )
            if structured:
                merged_text, replaced = _apply_structured_llm_output(
                    full_text, structured, allow_replace=not is_yt_transcript
                )
                created_date = str(cap.get("created_at") or "")[:10] or datetime.now(
                    timezone.utc
                ).strftime("%Y-%m-%d")
                domain_val = cap.get("domain") or extract_domain(url)
                if replaced:
                    raw_chunks = chunk_text(merged_text) or [merged_text]
                    embed_inputs = [
                        build_chunk_embed_text(
                            title=title,
                            domain=domain_val,
                            created_at=created_date,
                            chunk_text_val=ch,
                        )
                        for ch in raw_chunks
                    ]
                    vecs: list[Any] = [None] * len(raw_chunks)
                    model_used: str | None = None
                    try:
                        vecs, model_used = await _embed_batch(state, embed_inputs)
                    except LMStudioError:
                        pass
                    cleaned_chunks = [
                        {"chunk_text": ch, "embedding": v}
                        for ch, v in zip(raw_chunks, vecs)
                    ]
                    state.db.add_structured_summary_to_capture(
                        int(cap["id"]),
                        merged_text,
                        None,
                        model_used,
                        replace_with_cleaned=True,
                        cleaned_chunks=cleaned_chunks,
                    )
                else:
                    embed_input = build_chunk_embed_text(
                        title=title,
                        domain=domain_val,
                        created_at=created_date,
                        chunk_text_val=merged_text,
                    )
                    vec = await _embed_single(state, embed_input)
                    state.db.add_structured_summary_to_capture(
                        int(cap["id"]),
                        merged_text,
                        vec,
                        state.config.embedding_model if vec is not None else None,
                    )
            else:
                state.reindex.errors += 1
                state.reindex.last_error = f"Échec de structuration LLM pour capture #{cap['id']}."

            state.reindex.done = idx + 1
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health() -> dict[str, Any]:
    state = get_state()
    ai_info = await _effective_ai_info(state)
    lm_info = ai_info["lm_info"]
    stats = state.db.get_stats(state.config.embedding_model)
    engine_status = state.engine.get_status()
    return {
        "status": "ok",
        "lmstudio": lm_info,
        "local_engine": engine_status,
        "ai_status": {
            "active_backend": ai_info["active_backend"],
            "connected": ai_info["connected"],
            "builtin_ready": ai_info["builtin_ready"],
            "lmstudio_connected": ai_info["lmstudio_connected"],
            "needs_setup": ai_info["needs_setup"],
        },
        "config": {
            "storage_dir": state.config.storage_dir,
            "ai_backend": state.config.ai_backend,
            "lmstudio_url": state.config.lmstudio_url,
            "embedding_model": state.config.embedding_model,
            "chat_model": state.config.chat_model,
            "vlm_enabled": state.config.vlm_enabled,
            "vlm_model": state.config.vlm_model,
            "fast_ai_mode": state.config.fast_ai_mode,
            "ai_structuring_enabled": state.config.ai_structuring_enabled,
            "youtube_interval_seconds": state.config.youtube_interval_seconds,
            "retention_days": state.config.retention_days,
            "capture_paused": state.config.capture_paused,
        },
        "stats": stats,
        "reindex": state.reindex.to_dict(),
        "vlm_error": get_last_vlm_error(),
    }


@app.get("/api/lmstudio/models")
async def lmstudio_models() -> dict[str, Any]:
    state = get_state()
    ai_info = await _effective_ai_info(state)
    return {
        "connected": ai_info["connected"],
        "active_backend": ai_info["active_backend"],
        "models": ai_info["models"],
        "local_models": ai_info["local_models"],
        "lmstudio_models": ai_info["lmstudio_models"],
        "lmstudio_connected": ai_info["lmstudio_connected"],
    }


async def _resolve_vlm_model(state: AppState) -> str:
    _, model, _ = await _resolve_vlm_endpoint(state)
    return model


async def _run_vlm_enrich_job(targets: list[dict[str, Any]], vlm_model: str, vlm_url: str) -> None:
    state = get_state()
    try:
        for idx, cap in enumerate(targets):
            img_path = state.db.images_dir / str(cap["image_path"])
            if not img_path.is_file():
                state.db.mark_vlm_status(int(cap["id"]), -1)
                state.reindex.errors += 1
                state.reindex.done = idx + 1
                continue

            img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            desc = await describe_web_image_vlm(
                vlm_url,
                img_b64,
                cap["title"] or cap["url"],
                cap["url"],
                vlm_model,
                fast_mode=state.config.fast_ai_mode,
                context_text=cap.get("full_text") or "",
                is_video=(cap.get("source_type") == "video" or is_video_url(cap.get("url") or "")),
            )
            if desc:
                vec = await _embed_single(
                    state,
                    f"{cap['title'] or ''}\n{_format_vlm_block(desc)}".strip(),
                )
                state.db.add_visual_description_to_capture(
                    int(cap["id"]),
                    desc,
                    vec,
                    state.config.embedding_model if vec is not None else None,
                )
            else:
                state.reindex.errors += 1
                state.reindex.last_error = get_last_vlm_error() or "Échec de description VLM."

            state.reindex.done = idx + 1
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


async def _extract_ocr_text(
    state: AppState,
    *,
    image_b64: str | None = None,
    image_path: Path | None = None,
) -> str:
    """Extract text from image using either built-in Windows OCR or a downloaded OCR/VLM model."""
    selected = (state.config.ocr_model or "windows-ocr").strip()
    if selected and selected != "windows-ocr":
        b64 = image_b64
        if not b64 and image_path and image_path.is_file():
            b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        if b64:
            spec = MODEL_BY_ID.get(selected)
            try:
                if spec and state.engine.is_model_installed(selected) and _can_use_builtin(state, "ocr"):
                    url = await state.engine.ensure_model_running("gen", selected)
                    raw = await extract_text_ocr_vlm(url, b64, selected)
                    cleaned = clean_ocr_text(raw)
                    if cleaned:
                        return cleaned
            except Exception:
                pass
    if image_path is not None:
        return await asyncio.to_thread(extract_text_from_image_path, image_path)
    if image_b64:
        return await asyncio.to_thread(extract_text_from_image_b64, image_b64)
    return ""


async def _run_ocr_enrich_job(targets: list[dict[str, Any]]) -> None:
    state = get_state()
    try:
        for idx, cap in enumerate(targets):
            img_rel = str(cap.get("image_path") or "").strip()
            img_path = state.db.images_dir / img_rel if img_rel else None
            if not img_path or not img_path.is_file():
                state.db.mark_ocr_status(int(cap["id"]), 1)
                state.reindex.done = idx + 1
                continue

            ocr_txt = await _extract_ocr_text(state, image_path=img_path)
            if ocr_txt:
                embed_input = f"{cap.get('title') or ''}\n[Texte image (OCR)]\n{ocr_txt}".strip()
                vec = await _embed_single(state, embed_input)
                state.db.add_ocr_text_to_capture(
                    int(cap["id"]),
                    ocr_txt,
                    vec,
                    state.config.embedding_model if vec is not None else None,
                )
            else:
                state.db.mark_ocr_status(int(cap["id"]), 1)

            state.reindex.done = idx + 1
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


async def _run_structure_all_job(
    targets: list[dict[str, Any]], chat_model: str, chat_url: str
) -> None:
    state = get_state()
    try:
        for idx, cap in enumerate(targets):
            title = cap.get("title") or cap.get("url") or ""
            url = cap.get("url") or ""
            full_text = cap.get("full_text") or ""
            is_yt_transcript = cap.get("source_type") == "youtube_transcript"
            structured = await structure_page_text_llm(
                chat_url,
                chat_model,
                title,
                url,
                full_text,
                fast_mode=state.config.fast_ai_mode,
                include_cleaned_text=not is_yt_transcript,
            )
            if structured:
                merged_text, replaced = _apply_structured_llm_output(
                    full_text, structured, allow_replace=not is_yt_transcript
                )
                created_date = str(cap.get("created_at") or "")[:10] or datetime.now(
                    timezone.utc
                ).strftime("%Y-%m-%d")
                domain_val = cap.get("domain") or extract_domain(url)
                if replaced:
                    raw_chunks = chunk_text(merged_text) or [merged_text]
                    embed_inputs = [
                        build_chunk_embed_text(
                            title=title,
                            domain=domain_val,
                            created_at=created_date,
                            chunk_text_val=ch,
                        )
                        for ch in raw_chunks
                    ]
                    vecs: list[Any] = [None] * len(raw_chunks)
                    model_used: str | None = None
                    try:
                        vecs, model_used = await _embed_batch(state, embed_inputs)
                    except LMStudioError:
                        pass
                    cleaned_chunks = [
                        {"chunk_text": ch, "embedding": v}
                        for ch, v in zip(raw_chunks, vecs)
                    ]
                    state.db.add_structured_summary_to_capture(
                        int(cap["id"]),
                        merged_text,
                        None,
                        model_used,
                        replace_with_cleaned=True,
                        cleaned_chunks=cleaned_chunks,
                    )
                else:
                    embed_input = build_chunk_embed_text(
                        title=title,
                        domain=domain_val,
                        created_at=created_date,
                        chunk_text_val=merged_text,
                    )
                    vec = await _embed_single(state, embed_input)
                    state.db.add_structured_summary_to_capture(
                        int(cap["id"]),
                        merged_text,
                        vec,
                        state.config.embedding_model if vec is not None else None,
                    )
            else:
                state.reindex.errors += 1
                state.reindex.last_error = f"Échec de structuration LLM pour capture #{cap['id']}."

            state.reindex.done = idx + 1
            await asyncio.sleep(0)
    finally:
        state.reindex.running = False
        state.reindex.last_completed_at = datetime.now(timezone.utc).isoformat()


def _format_vlm_block(vlm_desc: str) -> str:
    clean = (vlm_desc or "").strip()
    if not clean:
        return ""
    return clean if "[Description visuelle]" in clean else f"[Description visuelle] {clean}"


def _format_structured_block(structured: str) -> str:
    clean = (structured or "").strip()
    if not clean:
        return ""
    if clean.startswith("[Synthèse structurée]"):
        return clean
    return f"[Synthèse structurée]\n{clean}"


def _apply_structured_llm_output(
    original_text: str, llm_output: str, *, allow_replace: bool
) -> tuple[str, bool]:
    """Combine LLM structured summary (and optional [Texte nettoyé]) with original text.

    Returns (result_text, replaced_original). When replaced_original is False,
    result_text is only the formatted [Synthèse structurée] header block.
    """
    formatted = _format_structured_block(llm_output)
    marker = "[Texte nettoyé]"
    if allow_replace and marker in formatted:
        summary_part, cleaned_part = formatted.split(marker, 1)
        cleaned_body = cleaned_part.strip()
        if len(cleaned_body) >= 20:
            vlm_idx = (original_text or "").find("[Description visuelle]")
            vlm_tail = (
                f"\n\n{original_text[vlm_idx:].strip()}"
                if vlm_idx != -1 and "[Description visuelle]" not in summary_part
                else ""
            )
            merged = f"{summary_part.strip()}\n\n{marker}\n{cleaned_body}{vlm_tail}".strip()
            return merged, True
        formatted = _format_structured_block(summary_part)
    return formatted, False


async def _maybe_structure_text(
    state: AppState,
    title: str,
    url: str,
    text: str,
    *,
    include_cleaned_text: bool = True,
) -> tuple[str | None, bool]:
    if (
        not state.config.ai_structuring_enabled
        or len((text or "").strip()) < 60
        or text.lstrip().startswith("[Synthèse structurée]")
    ):
        return None, False
    try:
        chat_url, chat_model, _ = await _resolve_chat_endpoint(state)
    except LocalEngineError:
        return None, False
    if not chat_url or not chat_model:
        return None, False
    structured = await structure_page_text_llm(
        chat_url,
        chat_model,
        title or url,
        url,
        text,
        fast_mode=state.config.fast_ai_mode,
        include_cleaned_text=include_cleaned_text,
    )
    if not structured:
        return None, False
    out_text, replaced = _apply_structured_llm_output(
        text, structured, allow_replace=include_cleaned_text
    )
    return out_text, replaced


async def _extract_pdf_text_from_url(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    max_bytes = 15 * 1024 * 1024
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(url)
            if resp.status_code >= 400:
                return None
            ctype = (resp.headers.get("content-type") or "").lower()
            raw = resp.content[: max_bytes + 1]
    except Exception:
        return None

    if not raw or len(raw) > max_bytes:
        return None
    if "pdf" not in ctype and not url.lower().split("?", 1)[0].endswith(".pdf"):
        if not raw.startswith(b"%PDF"):
            return None

    def _parse_pdf() -> tuple[str, str] | None:
        reader = PdfReader(io.BytesIO(raw))
        meta_title = ""
        try:
            if reader.metadata and getattr(reader.metadata, "title", None):
                meta_title = str(reader.metadata.title).strip()
        except Exception:
            pass
        pages_text: list[str] = []
        total_chars = 0
        for page in reader.pages[:40]:
            txt = (page.extract_text() or "").strip()
            if not txt:
                continue
            pages_text.append(txt)
            total_chars += len(txt)
            if total_chars >= 30000:
                break
        combined = "\n\n".join(pages_text)[:30000].strip()
        if not combined:
            return None
        return meta_title, combined

    try:
        return await asyncio.to_thread(_parse_pdf)
    except Exception:
        return None


async def _smart_hybrid_search(
    state: AppState,
    *,
    query: str,
    date_filter: str,
    type_filter: str,
    domain_filter: str = "",
    tag_filter: str = "all",
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int,
    multilingual: bool = True,
    seed_queries: list[str] | None = None,
    lm_info: dict[str, Any] | None = None,
    on_stage: Callable[[str, str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    raw_q = (query or "").strip()
    clean_q, parsed_site = extract_site_filter_from_query(raw_q)
    effective_domain = (domain_filter or parsed_site or "").strip()

    seed_list = [s.strip() for s in (seed_queries or []) if s and s.strip() and s.strip().lower() != clean_q.lower()]
    query_vec = None
    seed_vecs: list[Any] = [None] * len(seed_list)

    if clean_q and seed_list:
        if on_stage:
            await on_stage("embedding", "Vectorisation de la requête...")
        try:
            all_vecs, _ = await _embed_batch(state, [clean_q, *seed_list], batch_size=12)
            query_vec = all_vecs[0] if all_vecs else None
            seed_vecs = all_vecs[1:] if len(all_vecs) > 1 else seed_vecs
        except LMStudioError:
            pass
    elif clean_q:
        if on_stage:
            await on_stage("embedding", "Vectorisation de la requête...")
        query_vec = await _embed_single(state, clean_q)
    elif seed_list:
        try:
            seed_vecs, _ = await _embed_batch(state, seed_list, batch_size=8)
        except LMStudioError:
            pass

    if on_stage:
        await on_stage("matching", "Traitement et recherche hybride...")

    initial_extra = list(zip(seed_list, seed_vecs)) if seed_list else None
    res = state.db.search_hybrid(
        query=clean_q,
        query_vec=query_vec,
        embedding_model=state.config.embedding_model,
        date_filter=date_filter,
        type_filter=type_filter,
        domain_filter=effective_domain,
        tag_filter=tag_filter,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        extra_queries=initial_extra,
    )
    expanded_queries: list[str] = list(seed_list)

    if clean_q and multilingual:
        db_langs = state.db.detect_db_languages()
        has_arabic_db = "arabe" in db_langs
        has_arabic_query = any("\u0600" <= ch <= "\u06ff" for ch in clean_q)
        top_score = res["results"][0]["score"] if res["results"] else 0.0
        cross_script_needed = (has_arabic_db and not has_arabic_query) or (
            not has_arabic_db and has_arabic_query
        )
        needs_expansion = (
            not res["results"]
            or (top_score or 0.0) < 0.45
            or cross_script_needed
            or (len(db_langs) > 1 and (top_score or 0.0) < 0.72)
        )

        if needs_expansion:
            try:
                chat_url, chat_model, _ = await _resolve_chat_endpoint(state, lm_info=lm_info)
            except LocalEngineError:
                chat_url, chat_model = "", ""
            if chat_model and chat_url:
                if on_stage:
                    await on_stage("expanding", "Affinage multilingue & tolérance fautes...")
                llm_variants = await expand_query_multilingual(
                    chat_url,
                    clean_q,
                    db_langs or ["français", "anglais", "arabe"],
                    chat_model,
                    fast_mode=state.config.fast_ai_mode,
                )
                if llm_variants:
                    llm_vecs: list[Any] = [None] * len(llm_variants)
                    try:
                        llm_vecs, _ = await _embed_batch(state, llm_variants, batch_size=8)
                    except LMStudioError:
                        pass
                    merged_extra = [
                        *(initial_extra or []),
                        *list(zip(llm_variants, llm_vecs)),
                    ]
                    expanded_queries.extend(llm_variants)
                    res = state.db.search_hybrid(
                        query=clean_q,
                        query_vec=query_vec,
                        embedding_model=state.config.embedding_model,
                        date_filter=date_filter,
                        type_filter=type_filter,
                        domain_filter=effective_domain,
                        tag_filter=tag_filter,
                        date_from=date_from,
                        date_to=date_to,
                        limit=limit,
                        extra_queries=merged_extra,
                    )

    res["lmstudio_online"] = query_vec is not None
    res["expanded_queries"] = expanded_queries
    res["active_domain"] = effective_domain
    return res


@app.post("/api/capture")
async def capture_page(payload: CaptureRequest) -> dict[str, Any]:
    state = get_state()
    if state.config.capture_paused:
        return {"status": "paused"}

    if _is_domain_excluded(payload.url, state.config.excluded_domains):
        return {"status": "excluded"}

    if payload.source_type == "youtube_frame":
        ts = max(0, int(payload.timestamp_sec or 0))
        vid = payload.video_id or ""
        if vid:
            existing_transcript_id = state.db.has_youtube_transcript(vid)
            if existing_transcript_id is not None:
                return {"status": "transcript_exists", "capture_id": existing_transcript_id}
        deep_link = (
            f"https://www.youtube.com/watch?v={vid}&t={ts}s" if vid else payload.url
        )
        img_hash = hashlib.sha256(
            (payload.image_base64 or "").encode("utf-8", errors="ignore")
        ).hexdigest()[:16]
        c_hash = hashlib.sha256(f"yt_frame::{vid}::{ts}::{img_hash}".encode()).hexdigest()

        dup_id = state.db.find_recent_duplicate(c_hash, within_seconds=600)
        if dup_id is not None:
            return {"status": "duplicate", "capture_id": dup_id}

        mins, secs = divmod(ts, 60)
        fallback_caption = f"Capture vidéo YouTube « {payload.title} » à {mins:02d}:{secs:02d}."
        description: str | None = None

        if state.config.vlm_enabled and payload.image_base64:
            try:
                vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
            except LocalEngineError:
                vlm_url, vlm_model = "", ""
            if vlm_model and vlm_url:
                description = await describe_frame_vlm(
                    vlm_url,
                    payload.image_base64,
                    payload.title or "Vidéo YouTube",
                    ts,
                    vlm_model,
                    fast_mode=state.config.fast_ai_mode,
                )

        final_text = description if description else fallback_caption
        vec = await _embed_single(state, f"{payload.title}\n{final_text}")
        stored = state.db.append_youtube_chunk(
            video_id=vid,
            title=payload.title or f"YouTube ({vid})",
            chunk_text=final_text,
            start_time=ts,
            deep_link=deep_link,
            embedding=vec,
            embedding_model=state.config.embedding_model if vec is not None else None,
            image_b64=payload.image_base64,
            vlm_used=bool(description),
            source_type="youtube_frame",
        )
        return {
            "status": "stored" if vec is not None else "stored_pending",
            "capture_id": stored["capture_id"],
            "vlm_used": bool(description),
            "pending_embedding": vec is None,
        }

    # Standard web, social/web video, or PDF capture
    is_pdf_target = payload.is_pdf or payload.url.lower().split("?", 1)[0].endswith(".pdf")
    is_video_target = (not is_pdf_target) and (
        payload.source_type == "video"
        or payload.is_video_page
        or is_video_url(payload.url)
    )
    clean_text = clean_noise_text((payload.text or "").strip())
    effective_title = payload.title.strip()
    effective_source_type = (
        "pdf" if is_pdf_target else ("video" if is_video_target else "web")
    )
    effective_is_image_page = (
        False if (is_pdf_target or is_video_target) else payload.is_image_page
    )

    if is_pdf_target:
        pdf_res = await _extract_pdf_text_from_url(payload.url)
        if pdf_res:
            pdf_title, pdf_text = pdf_res
            clean_text = clean_noise_text(pdf_text)
            if pdf_title and (not effective_title or effective_title.lower().endswith(".pdf")):
                effective_title = pdf_title

    if (
        len(clean_text) < 20
        and not effective_title
        and not effective_is_image_page
        and not is_video_target
        and not is_pdf_target
        and not (payload.force and payload.image_base64)
    ):
        return {"status": "skipped_empty"}

    should_run_vlm = (
        state.config.vlm_enabled
        and bool(payload.image_base64)
        and (effective_is_image_page or is_video_target or len(clean_text) < 800)
    )

    feed_key = None if (payload.force or payload.video_key) else get_social_feed_key(payload.url)
    if payload.video_key:
        c_hash = hashlib.sha256(f"social_video::{payload.video_key}".encode()).hexdigest()
        dup_id = None if payload.force else state.db.find_recent_duplicate(c_hash, within_seconds=86400)
    elif feed_key:
        c_hash = hashlib.sha256(f"social_feed::{feed_key}".encode()).hexdigest()
        dup_id = state.db.find_recent_duplicate(c_hash, within_seconds=86400)
    else:
        c_hash = compute_content_hash(payload.url, clean_text or effective_title)
        dup_id = None if payload.force else state.db.find_recent_duplicate(c_hash, within_seconds=1800)
    if dup_id is not None:
        if should_run_vlm:
            existing = state.db.get_capture_text(dup_id)
            if existing and "[Description visuelle]" not in (existing.get("full_text") or ""):
                try:
                    vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
                except LocalEngineError:
                    vlm_url, vlm_model = "", ""
                if vlm_model and vlm_url:
                    vlm_desc = await describe_web_image_vlm(
                        vlm_url,
                        payload.image_base64 or "",
                        effective_title or payload.url,
                        payload.url,
                        vlm_model,
                        fast_mode=state.config.fast_ai_mode,
                        context_text=clean_text,
                        is_video=is_video_target,
                    )
                    if vlm_desc:
                        vec = await _embed_single(
                            state,
                            f"{effective_title}\n{_format_vlm_block(vlm_desc)}".strip(),
                        )
                        state.db.add_visual_description_to_capture(
                            dup_id,
                            vlm_desc,
                            vec,
                            state.config.embedding_model if vec is not None else None,
                        )
                        return {
                            "status": "enriched_existing",
                            "capture_id": dup_id,
                            "vlm_used": True,
                        }
        return {"status": "duplicate", "capture_id": dup_id}

    vlm_used = False
    if should_run_vlm:
        embed_warmup_task = None
        if _can_use_builtin(state, "embedding") and not os.environ.get("PYTEST_CURRENT_TEST"):
            e_id = state.engine.pick_local_model("embedding", state.config.embedding_model)
            if e_id:
                embed_warmup_task = asyncio.create_task(state.engine.ensure_model_running("embed", e_id))
        try:
            vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
        except LocalEngineError:
            vlm_url, vlm_model = "", ""
        if vlm_model and vlm_url:
            vlm_desc = await describe_web_image_vlm(
                vlm_url,
                payload.image_base64 or "",
                effective_title or payload.url,
                payload.url,
                vlm_model,
                fast_mode=state.config.fast_ai_mode,
                context_text=clean_text,
                is_video=is_video_target,
            )
            if vlm_desc:
                vlm_used = True
                vlm_block = _format_vlm_block(vlm_desc)
                clean_text = (
                    f"{clean_text}\n\n{vlm_block}".strip()
                    if clean_text
                    else vlm_block
                )
        if embed_warmup_task is not None:
            await asyncio.gather(embed_warmup_task, return_exceptions=True)

    ocr_used = False
    if (
        state.config.ocr_enabled
        and payload.image_base64
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        ocr_text = await _extract_ocr_text(state, image_b64=payload.image_base64)
        if ocr_text:
            ocr_used = True
            ocr_block = f"[Texte image (OCR)]\n{ocr_text}"
            clean_text = f"{clean_text}\n\n{ocr_block}".strip() if clean_text else ocr_block

    structured_text, replaced_original = await _maybe_structure_text(
        state,
        effective_title or payload.url,
        payload.url,
        clean_text,
        include_cleaned_text=True,
    )
    if structured_text:
        clean_text = (
            structured_text
            if replaced_original
            else f"{structured_text}\n\n{clean_text}"
        )

    raw_chunks = chunk_text(clean_text) if clean_text else [effective_title or payload.url]
    if not raw_chunks:
        raw_chunks = [effective_title or payload.url]

    # Prefix every chunk with title, domain, and date so mid-page chunks keep full context
    now_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    domain_hint = extract_domain(payload.url)
    embed_inputs = [
        build_chunk_embed_text(
            title=effective_title,
            domain=domain_hint,
            created_at=now_date,
            chunk_text_val=ch,
        )
        for ch in raw_chunks
    ]

    vectors: list[Any] = [None] * len(raw_chunks)
    embedding_model_used: str | None = None
    pending_embedding = True

    try:
        vecs, embedding_model_used = await _embed_batch(state, embed_inputs)
        vectors = vecs
        pending_embedding = False
    except LMStudioError:
        pass

    chunks_data = [
        {
            "chunk_text": ch,
            "start_time": None,
            "deep_link": payload.url,
            "embedding": vec,
        }
        for ch, vec in zip(raw_chunks, vectors)
    ]

    web_vlm_status = (
        1
        if vlm_used
        else (0 if (effective_is_image_page or is_video_target or len(clean_text) < 800) else 2)
    )
    stored = state.db.insert_capture_with_chunks(
        source_type=effective_source_type,
        url=payload.url,
        title=effective_title or payload.url,
        full_text=clean_text or effective_title or payload.url,
        chunks_data=chunks_data,
        content_hash=c_hash,
        image_b64=payload.image_base64,
        embedding_model=embedding_model_used,
        vlm_status=web_vlm_status,
        ocr_status=1 if (ocr_used or not payload.image_base64 or not state.config.ocr_enabled) else 0,
        is_image_page=effective_is_image_page,
        is_video_page=is_video_target,
    )

    return {
        "status": "stored_pending" if pending_embedding else "stored",
        "capture_id": stored["capture_id"],
        "chunks_count": len(chunks_data),
        "pending_embedding": pending_embedding,
        "vlm_used": vlm_used,
        "ocr_used": ocr_used,
    }


@app.post("/api/youtube/check")
async def youtube_check(payload: YouTubeCheckRequest) -> dict[str, Any]:
    state = get_state()
    if state.config.capture_paused:
        return {"mode": "paused", "status": "paused"}

    video_url = payload.url or f"https://www.youtube.com/watch?v={payload.video_id}"
    if _is_domain_excluded(video_url, state.config.excluded_domains):
        return {"mode": "excluded", "status": "excluded"}

    existing_id = state.db.has_youtube_transcript(payload.video_id)
    if existing_id is not None:
        if payload.image_base64:
            state.db.attach_thumbnail_if_missing(existing_id, payload.image_base64)
        return {
            "mode": "transcript",
            "status": "already_indexed",
            "video_id": payload.video_id,
            "capture_id": existing_id,
        }

    transcript_data: dict[str, Any] | None = None
    transcript_source = "none"
    if payload.transcript_segments:
        transcript_data = chunk_transcript_entries(
            payload.transcript_segments,
            payload.video_id,
            chunk_seconds=45,
            language=payload.transcript_language or "unknown",
        )
        if transcript_data is not None:
            transcript_source = "browser"

    if transcript_data is None:
        reset_last_transcript_state()
        transcript_data = await asyncio.to_thread(
            fetch_and_chunk_transcript, payload.video_id, chunk_seconds=45
        )
        if transcript_data is not None:
            transcript_source = "api"

    if transcript_data is None:
        if get_last_transcript_status() == "error":
            return {
                "mode": "error",
                "status": "transcript_fetch_failed",
                "reason": get_last_transcript_error(),
                "video_id": payload.video_id,
            }
        return {
            "mode": "frames",
            "interval_seconds": state.config.youtube_interval_seconds,
            "video_id": payload.video_id,
        }

    yt_url = f"https://www.youtube.com/watch?v={payload.video_id}"
    yt_title = payload.title or f"YouTube ({payload.video_id})"
    yt_full_text = transcript_data["full_text"]
    yt_chunks = list(transcript_data["chunks"])

    structured_block, _ = await _maybe_structure_text(
        state,
        yt_title,
        yt_url,
        yt_full_text,
        include_cleaned_text=False,
    )
    if structured_block:
        yt_full_text = f"{structured_block}\n\n{yt_full_text}".strip()
        yt_chunks.insert(
            0,
            {
                "chunk_text": structured_block,
                "start_time": 0,
                "deep_link": yt_url,
            },
        )

    now_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    embed_inputs = [
        build_chunk_embed_text(
            title=payload.title or payload.video_id,
            domain="youtube.com",
            created_at=now_date,
            chunk_text_val=c["chunk_text"],
        )
        for c in yt_chunks
    ]

    vectors: list[Any] = [None] * len(yt_chunks)
    embedding_model_used: str | None = None
    pending_embedding = True

    try:
        vecs, embedding_model_used = await _embed_batch(state, embed_inputs)
        vectors = vecs
        pending_embedding = False
    except LMStudioError:
        pass

    chunks_data = [
        {
            "chunk_text": c["chunk_text"],
            "start_time": c["start_time"],
            "deep_link": c["deep_link"],
            "embedding": vec,
        }
        for c, vec in zip(yt_chunks, vectors)
    ]

    c_hash = hashlib.sha256(f"yt_transcript::{payload.video_id}".encode()).hexdigest()
    stored = state.db.insert_capture_with_chunks(
        source_type="youtube_transcript",
        url=yt_url,
        title=yt_title,
        full_text=yt_full_text,
        chunks_data=chunks_data,
        video_id=payload.video_id,
        timestamp_sec=0,
        content_hash=c_hash,
        image_b64=payload.image_base64,
        embedding_model=embedding_model_used,
    )

    return {
        "mode": "transcript",
        "status": "indexed_pending" if pending_embedding else "indexed",
        "video_id": payload.video_id,
        "capture_id": stored["capture_id"],
        "chunks_count": len(chunks_data),
        "language": transcript_data["language"],
        "pending_embedding": pending_embedding,
    }


@app.post("/api/youtube/caption-append")
async def youtube_caption_append(payload: YouTubeCaptionAppendRequest) -> dict[str, Any]:
    state = get_state()
    if state.config.capture_paused:
        return {"status": "paused"}
    vid = (payload.video_id or "").strip()
    if not vid:
        return {"status": "ignored"}

    existing_transcript_id = state.db.has_youtube_transcript(vid)
    if existing_transcript_id is not None:
        return {"status": "transcript_exists", "capture_id": existing_transcript_id}

    chunked = chunk_transcript_entries(payload.segments, vid, chunk_seconds=45)
    if not chunked or not chunked.get("chunks"):
        return {"status": "empty"}

    capture_id: int | None = None
    added = 0
    for ch in chunked["chunks"]:
        vec = await _embed_single(state, f"{payload.title or vid}\n{ch['chunk_text']}")
        res = state.db.append_youtube_chunk(
            video_id=vid,
            title=payload.title or f"YouTube ({vid})",
            chunk_text=ch["chunk_text"],
            start_time=ch["start_time"],
            deep_link=ch["deep_link"],
            embedding=vec,
            embedding_model=state.config.embedding_model if vec is not None else None,
            image_b64=payload.image_base64,
            vlm_used=False,
            source_type="youtube_frame",
        )
        capture_id = res["capture_id"]
        if not res.get("deduped"):
            added += 1

    return {"status": "ok", "capture_id": capture_id, "added_chunks": added}


@app.post("/api/dedup")
@app.post("/api/youtube/dedup")
async def dedup_all_captures() -> dict[str, Any]:
    state = get_state()
    res = state.db.merge_all_duplicates()
    return {
        "status": "ok",
        **res,
        "stats": state.db.get_stats(state.config.embedding_model),
    }


@app.post("/api/search")
async def search(payload: SearchRequest) -> dict[str, Any]:
    state = get_state()
    return await _smart_hybrid_search(
        state,
        query=payload.query,
        date_filter=payload.date_filter,
        type_filter=payload.type_filter,
        domain_filter=payload.domain_filter,
        tag_filter=payload.tag_filter,
        date_from=payload.date_from,
        date_to=payload.date_to,
        limit=payload.limit,
        multilingual=payload.multilingual,
    )


@app.post("/api/search/image")
async def search_by_image_endpoint(payload: ImageSearchRequest) -> dict[str, Any]:
    state = get_state()

    # Run visual feature vector, embedding server warmup, fast Windows OCR, and VLM analysis concurrently
    async def _run_visual() -> Any:
        return await asyncio.to_thread(compute_visual_vector_from_b64, payload.image_base64)

    async def _warmup_embed() -> None:
        if _can_use_builtin(state, "embedding") and not os.environ.get("PYTEST_CURRENT_TEST"):
            e_id = state.engine.pick_local_model("embedding", state.config.embedding_model)
            if e_id:
                try:
                    await state.engine.ensure_model_running("embed", e_id)
                except Exception:
                    pass

    async def _run_fast_ocr() -> str:
        if not state.config.ocr_enabled or os.environ.get("PYTEST_CURRENT_TEST"):
            return ""
        if (state.config.ocr_model or "windows-ocr") != "windows-ocr":
            return ""
        return await _extract_ocr_text(state, image_b64=payload.image_base64)

    async def _run_vlm() -> tuple[str, list[str]]:
        try:
            vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
        except LocalEngineError:
            return "", []
        if not vlm_url or not vlm_model:
            return "", []
        vlm_info = await extract_image_search_query_vlm(
            vlm_url,
            payload.image_base64,
            vlm_model,
            fast_mode=state.config.fast_ai_mode,
        )
        return str(vlm_info.get("context") or "").strip(), list(vlm_info.get("keywords") or [])

    q_vec, _warmup, ocr_text, (vlm_context, vlm_keywords) = await asyncio.gather(
        _run_visual(),
        _warmup_embed(),
        _run_fast_ocr(),
        _run_vlm(),
    )
    if q_vec is None:
        raise HTTPException(status_code=400, detail="Image invalide ou illisible.")

    # Fallback to downloaded OCR model only if VLM gave no context and Windows OCR wasn't used
    if (
        not vlm_context
        and not vlm_keywords
        and not ocr_text
        and state.config.ocr_enabled
        and (state.config.ocr_model or "windows-ocr") != "windows-ocr"
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        ocr_text = await _extract_ocr_text(state, image_b64=payload.image_base64)

    # 3. Semantic + keyword search from VLM context + top keywords + OCR (single batch embed, skip redundant LLM expansion)
    semantic_results: list[dict[str, Any]] = []
    primary_query = vlm_context or (vlm_keywords[0] if vlm_keywords else "")
    seed_terms: list[str] = []
    for kw in vlm_keywords[:5]:
        if kw and kw.lower() != primary_query.lower():
            seed_terms.append(kw)
    if ocr_text:
        clean_ocr_line = " ".join(ocr_text.split())[:100]
        if clean_ocr_line and clean_ocr_line.lower() != primary_query.lower():
            seed_terms.append(clean_ocr_line)

    semantic_online = False
    if primary_query:
        sem_res = await _smart_hybrid_search(
            state,
            query=primary_query,
            seed_queries=seed_terms,
            date_filter=payload.date_filter,
            type_filter=payload.type_filter,
            domain_filter=payload.domain_filter,
            tag_filter=payload.tag_filter,
            date_from=payload.date_from,
            date_to=payload.date_to,
            limit=payload.limit,
            multilingual=False,
        )
        semantic_results = list(sem_res.get("results") or [])
        semantic_online = bool(sem_res.get("lmstudio_online"))

    # 4. Pixel visual similarity (only embed OCR when VLM produced no semantic query)
    ocr_vec = await _embed_single(state, ocr_text[:300]) if (ocr_text and not primary_query) else None
    vis_res = state.db.search_by_image(
        query_vec=q_vec,
        ocr_text="" if primary_query else ocr_text,
        ocr_embedding=ocr_vec,
        embedding_model=state.config.embedding_model,
        date_filter=payload.date_filter,
        type_filter=payload.type_filter,
        domain_filter=payload.domain_filter,
        tag_filter=payload.tag_filter,
        date_from=payload.date_from,
        date_to=payload.date_to,
        limit=payload.limit,
        min_visual_score=0.58 if semantic_results else 0.22,
    )

    # 5. Fuse semantic VLM results + pixel visual matches
    merged_by_cap: dict[int, dict[str, Any]] = {}
    for item in semantic_results:
        cid = int(item["capture_id"])
        copy_item = dict(item)
        copy_item["match_type"] = "vlm+semantic"
        merged_by_cap[cid] = copy_item

    for item in vis_res.get("results") or []:
        cid = int(item["capture_id"])
        vis_score = float(item.get("score") or 0.0)
        if cid in merged_by_cap:
            existing = merged_by_cap[cid]
            existing["score"] = round(
                min(1.0, max(float(existing.get("score") or 0.0), vis_score) + (0.10 if vis_score >= 0.72 else 0.0)),
                4,
            )
            existing["match_type"] = "vlm+visual"
        else:
            merged_by_cap[cid] = dict(item)

    ordered = sorted(
        merged_by_cap.values(),
        key=lambda x: (float(x.get("score") or 0.0), str(x.get("created_at") or "")),
        reverse=True,
    )[: payload.limit]

    return {
        "results": ordered,
        "count": len(ordered),
        "ocr_text": ocr_text,
        "vlm_context": vlm_context,
        "vlm_keywords": vlm_keywords,
        "vlm_used": bool(vlm_context or vlm_keywords),
        "lmstudio_online": semantic_online or bool(vis_res.get("semantic_used")),
        "query_type": "visual",
    }


async def _stream_with_stages(
    work_fn: Callable[[Callable[[str, str], Awaitable[None]]], Awaitable[Any]],
):
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def on_stage(step: str, label: str) -> None:
        await queue.put({"type": "stage", "step": step, "label": label})

    async def runner() -> None:
        try:
            result = await work_fn(on_stage)
            await queue.put({"type": "_done_result", "result": result})
        except HTTPException as exc:
            await queue.put({"type": "error", "detail": exc.detail})
        except Exception as exc:
            await queue.put({"type": "error", "detail": str(exc)})
        finally:
            await queue.put(None)

    task = asyncio.create_task(runner())
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        if not task.done():
            task.cancel()


@app.post("/api/search/stream")
async def search_stream(payload: SearchRequest) -> StreamingResponse:
    state = get_state()

    async def _event_stream():
        async def _work(on_stage):
            return await _smart_hybrid_search(
                state,
                query=payload.query,
                date_filter=payload.date_filter,
                type_filter=payload.type_filter,
                domain_filter=payload.domain_filter,
                tag_filter=payload.tag_filter,
                date_from=payload.date_from,
                date_to=payload.date_to,
                limit=payload.limit,
                multilingual=payload.multilingual,
                on_stage=on_stage,
            )

        async for evt in _stream_with_stages(_work):
            if evt["type"] == "_done_result":
                yield f"data: {json.dumps({'type': 'stage', 'step': 'done', 'label': 'Résultats prêts'}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'results', 'data': evt['result']}, ensure_ascii=False)}\n\n"
            else:
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _prepare_rag_context(
    state: AppState,
    payload: AskRequest,
    *,
    on_stage: Callable[[str, str], Awaitable[None]] | None = None,
) -> tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    if on_stage:
        await on_stage("searching", "Vérification du moteur IA...")

    lm_info = None
    mode = (state.config.ai_backend or "auto").lower()
    if mode != "builtin" and not _can_use_builtin(state, "chat"):
        lm_info = await list_models(state.config.lmstudio_url)
    try:
        chat_url, chat_model, is_builtin_chat = await _resolve_chat_endpoint(state, lm_info=lm_info)
    except LocalEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not chat_model:
        if is_builtin_chat or mode == "builtin":
            detail = "Aucun modèle Chat intégré installé : téléchargez un modèle Chat/Omni (ou démarrez LM Studio)."
        else:
            detail = "Aucun modèle Chat actif : téléchargez un modèle Chat intégré ou démarrez LM Studio."
        raise HTTPException(status_code=503, detail=detail)

    sanitized_history: list[dict[str, str]] = []
    for item in (payload.history or [])[-6:]:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            sanitized_history.append({"role": role, "content": content[:1200]})

    rag_query = extract_rag_search_query(question)
    if sanitized_history and len(rag_query.split()) < 4:
        for prev in reversed(sanitized_history):
            if prev["role"] == "user":
                prev_q = extract_rag_search_query(prev["content"])
                if prev_q and prev_q.lower() != rag_query.lower():
                    rag_query = f"{prev_q} {rag_query}".strip()
                break

    if on_stage:
        await on_stage("searching", "Recherche des souvenirs pertinents...")

    search_res = await _smart_hybrid_search(
        state,
        query=rag_query,
        date_filter=payload.date_filter,
        type_filter=payload.type_filter,
        domain_filter=payload.domain_filter,
        tag_filter=payload.tag_filter,
        date_from=payload.date_from,
        date_to=payload.date_to,
        limit=18,
        multilingual=True,
        lm_info=lm_info,
        on_stage=on_stage,
    )
    if not search_res["results"] and rag_query.lower() != question.lower():
        search_res = await _smart_hybrid_search(
            state,
            query=question,
            date_filter=payload.date_filter,
            type_filter=payload.type_filter,
            domain_filter=payload.domain_filter,
            tag_filter=payload.tag_filter,
            date_from=payload.date_from,
            date_to=payload.date_to,
            limit=18,
            multilingual=True,
            lm_info=lm_info,
            on_stage=on_stage,
        )

    max_sources = 4 if state.config.fast_ai_mode else 6
    max_ctx_chars = 450 if state.config.fast_ai_mode else 800
    if on_stage and search_res["results"]:
        await on_stage("reranking", "Reclassement des meilleures preuves...")
    top_sources = rerank_and_deduplicate_rag_sources(
        search_res["results"],
        rag_query or question,
        max_sources=max_sources,
    )

    if not top_sources and not sanitized_history:
        return chat_url, chat_model, [], []

    context_blocks = []
    for idx, src in enumerate(top_sources, start=1):
        ts_note = ""
        if src.get("timestamp_sec") is not None:
            m, s = divmod(int(src["timestamp_sec"]), 60)
            ts_note = f" (vidéo à {m:02d}:{s:02d})"
        primary_txt = src.get("chunk_text") or src.get("snippet") or ""
        excerpt = state.db.get_capture_context_for_rag(
            int(src["capture_id"]),
            primary_txt,
            query=rag_query or question,
            max_chars=max_ctx_chars,
        )
        context_blocks.append(
            f"[{idx}] {src['title']}{ts_note}\n"
            f"Lien : {src['deep_link']}\n"
            f"Extrait : {excerpt}"
        )

    system_prompt = (
        "Tu es Flashback. Fais un RÉSUMÉ TRÈS COURT et ciblé uniquement sur le sujet recherché, "
        "en utilisant seulement les extraits fournis et l'historique de conversation. "
        "Format strict : 1 phrase de résumé + au maximum 3 puces courtes (80 mots max au total). "
        "Cite les sources [1], [2]. Interdiction d'écrire de longs paragraphes ou de recopier le texte."
    )
    if context_blocks:
        user_prompt = (
            f"Sujet recherché : {question}\n\nExtraits :\n"
            + "\n\n---\n".join(context_blocks)
            + "\n\nRésume brièvement (≤ 80 mots) uniquement par rapport au sujet recherché."
        )
    else:
        user_prompt = (
            f"Question de suivi : {question}\n"
            "(Aucun nouvel extrait trouvé ; réponds brièvement en t'appuyant sur les messages précédents.)"
        )
    messages = [{"role": "system", "content": system_prompt}, *sanitized_history, {"role": "user", "content": user_prompt}]
    return chat_url, chat_model, top_sources, messages


def _rag_max_tokens(state: AppState, chat_model: str) -> int:
    if state.config.fast_ai_mode:
        return 900 if is_reasoning_model(chat_model) else 280
    return 1536 if is_reasoning_model(chat_model) else 500


@app.post("/api/ask")
async def ask_ai(payload: AskRequest) -> dict[str, Any]:
    state = get_state()
    chat_url, chat_model, top_sources, messages = await _prepare_rag_context(state, payload)

    if not top_sources and not payload.history:
        return {
            "answer": "Aucun souvenir pertinent trouvé dans votre historique local pour cette question.",
            "sources": [],
            "model_used": chat_model,
        }

    try:
        answer = await chat_completion(
            chat_url,
            messages,
            chat_model,
            temperature=0.1,
            max_tokens=_rag_max_tokens(state, chat_model),
            timeout=120.0,
            fast_mode=state.config.fast_ai_mode,
        )
    except LMStudioError as exc:
        return {
            "answer": (
                f"⚠️ Synthèse IA impossible avec « {chat_model} » ({exc}).\n\n"
                "Voici néanmoins les résultats correspondants retrouvés dans votre historique :"
            ),
            "sources": top_sources,
            "model_used": chat_model,
            "error": str(exc),
        }

    return {
        "answer": answer,
        "sources": top_sources,
        "model_used": chat_model,
    }


@app.post("/api/ask/stream")
async def ask_ai_stream(payload: AskRequest) -> StreamingResponse:
    state = get_state()
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="La question est vide.")

    async def _event_stream():
        prep_result = None
        async for evt in _stream_with_stages(
            lambda on_stage: _prepare_rag_context(state, payload, on_stage=on_stage)
        ):
            if evt["type"] == "_done_result":
                prep_result = evt["result"]
            elif evt["type"] == "error":
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                yield 'data: {"type": "done"}\n\n'
                return
            else:
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

        if prep_result is None:
            yield 'data: {"type": "done"}\n\n'
            return

        chat_url, chat_model, top_sources, messages = prep_result
        init_payload = {
            "type": "sources",
            "sources": top_sources,
            "model_used": chat_model,
        }
        yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

        if not top_sources and not payload.history:
            done_msg = {
                "type": "token",
                "text": "Aucun souvenir pertinent trouvé dans votre historique local pour cette question.",
            }
            yield f"data: {json.dumps(done_msg, ensure_ascii=False)}\n\n"
            yield 'data: {"type": "done"}\n\n'
            return

        yield f"data: {json.dumps({'type': 'stage', 'step': 'thinking', 'label': f'Réflexion avec {chat_model}...'}, ensure_ascii=False)}\n\n"
        first_token_sent = False
        try:
            async for piece in stream_chat_completion(
                chat_url,
                messages,
                chat_model,
                temperature=0.1,
                max_tokens=_rag_max_tokens(state, chat_model),
                timeout=120.0,
                fast_mode=state.config.fast_ai_mode,
                max_visible_chars=650 if state.config.fast_ai_mode else 0,
            ):
                if not first_token_sent:
                    first_token_sent = True
                    yield f"data: {json.dumps({'type': 'stage', 'step': 'generating', 'label': 'Rédaction de la synthèse...'}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'text': piece}, ensure_ascii=False)}\n\n"
        except LMStudioError as exc:
            err_msg = (
                f"⚠️ Synthèse IA impossible avec « {chat_model} » ({exc}).\n\n"
                "Consultez les sources retrouvées ci-dessous :"
            )
            yield f"data: {json.dumps({'type': 'error', 'detail': err_msg}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'stage', 'step': 'done', 'label': 'Synthèse terminée'}, ensure_ascii=False)}\n\n"
        yield 'data: {"type": "done"}\n\n'

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/timeline")
async def timeline(
    date_filter: str = Query(default="all"),
    type_filter: str = Query(default="all"),
    domain_filter: str = Query(default=""),
    tag_filter: str = Query(default="all"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    state = get_state()
    items = state.db.get_timeline(
        date_filter=date_filter,
        type_filter=type_filter,
        domain_filter=domain_filter,
        tag_filter=tag_filter,
        date_from=date_from,
        date_to=date_to,
        offset=offset,
        limit=limit,
    )
    return {"results": items}


@app.get("/api/timeline/histogram")
async def timeline_histogram(
    days: int = Query(default=30, ge=7, le=90),
    type_filter: str = Query(default="all"),
    domain_filter: str = Query(default=""),
    tag_filter: str = Query(default="all"),
) -> dict[str, Any]:
    state = get_state()
    return state.db.get_timeline_histogram(
        days=days,
        type_filter=type_filter,
        domain_filter=domain_filter,
        tag_filter=tag_filter,
    )


@app.get("/api/export")
async def export_captures(
    format: str = Query(default="markdown"),
    date_filter: str = Query(default="all"),
    type_filter: str = Query(default="all"),
    domain_filter: str = Query(default=""),
    tag_filter: str = Query(default="all"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
) -> Response:
    state = get_state()
    items = state.db.get_export_items(
        date_filter=date_filter,
        type_filter=type_filter,
        domain_filter=domain_filter,
        tag_filter=tag_filter,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    fmt = (format or "markdown").strip().lower()
    if fmt == "json":
        payload = json.dumps(
            {
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "count": len(items),
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        )
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="flashback-export.json"'},
        )

    lines = [
        "# Flashback — Export de souvenirs",
        "",
        f"- Date d'export : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Nombre d'entrées : {len(items)}",
        "",
    ]
    for item in items:
        tags_str = ", ".join(item.get("tags") or [])
        lines.append(f"## {item.get('title') or item.get('url')}")
        lines.append(f"- **URL** : {item.get('deep_link') or item.get('url')}")
        lines.append(f"- **Date** : {item.get('created_at')}")
        lines.append(f"- **Type** : {item.get('source_type')}")
        if tags_str:
            lines.append(f"- **Tags** : {tags_str}")
        lines.append("")
        body = (item.get("full_text") or item.get("snippet") or "").strip()
        if body:
            lines.append(body[:6000])
            lines.append("")
        lines.append("---")
        lines.append("")

    return Response(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="flashback-export.md"'},
    )


@app.post("/api/captures/{capture_id}/vlm")
async def analyze_single_capture_vlm(capture_id: int) -> dict[str, Any]:
    state = get_state()
    cap = state.db.get_capture_text(capture_id)
    if not cap:
        raise HTTPException(status_code=404, detail="Capture introuvable.")

    image_rel = str(cap.get("image_path") or "").strip()
    img_path = state.db.images_dir / image_rel if image_rel else None
    if not img_path or not img_path.is_file():
        raise HTTPException(
            status_code=400, detail="Aucune miniature enregistrée pour cette capture."
        )

    try:
        vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
    except LocalEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not vlm_model:
        raise HTTPException(
            status_code=400,
            detail="Aucun modèle Vision (VLM) actif. Téléchargez-en un dans le gestionnaire ou démarrez LM Studio.",
        )

    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    desc = await describe_web_image_vlm(
        vlm_url,
        img_b64,
        cap.get("title") or cap.get("url") or "",
        cap.get("url") or "",
        vlm_model,
        fast_mode=state.config.fast_ai_mode,
        context_text=cap.get("full_text") or "",
        is_video=(cap.get("source_type") == "video" or is_video_url(cap.get("url") or "")),
    )
    if not desc:
        raise HTTPException(
            status_code=502,
            detail=get_last_vlm_error() or "Échec de l'analyse visuelle VLM.",
        )

    vec = await _embed_single(
        state,
        f"{cap.get('title') or ''}\n{_format_vlm_block(desc)}".strip(),
    )
    state.db.add_visual_description_to_capture(
        capture_id,
        desc,
        vec,
        state.config.embedding_model if vec is not None else None,
    )
    return {
        "status": "ok",
        "capture_id": capture_id,
        "description": desc,
        "model": vlm_model,
        "vlm_done": True,
    }


@app.get("/api/captures/{capture_id}")
async def get_capture_detail(capture_id: int) -> dict[str, Any]:
    state = get_state()
    detail = state.db.get_capture_text(capture_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Capture introuvable.")
    return detail


@app.delete("/api/captures/{capture_id}")
async def delete_capture(capture_id: int) -> dict[str, Any]:
    state = get_state()
    deleted = state.db.delete_capture(capture_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Capture introuvable.")
    return {"status": "deleted", "capture_id": capture_id}


def _start_embedding_job_sync(state: AppState, *, only_pending: bool) -> dict[str, Any]:
    rows = state.db.get_chunks_for_embedding(only_pending=only_pending)
    state.reindex.running = True
    state.reindex.mode = "pending" if only_pending else "reindex"
    state.reindex.done = 0
    state.reindex.total = len(rows)
    state.reindex.current_model = state.config.embedding_model
    state.reindex.errors = 0
    state.reindex.last_error = None
    state.reindex_task = asyncio.create_task(_run_embedding_job(rows))
    return {"status": "started", "reindex": state.reindex.to_dict()}


@app.post("/api/reindex")
async def trigger_reindex() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        return {"status": "already_running", "reindex": state.reindex.to_dict()}

    ai_info = await _effective_ai_info(state)
    if not ai_info["connected"]:
        raise HTTPException(
            status_code=503,
            detail="Aucun modèle d'embeddings actif (téléchargez un modèle intégré ou démarrez LM Studio).",
        )

    return _start_embedding_job_sync(state, only_pending=False)


@app.post("/api/embed-pending")
async def trigger_embed_pending() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        return {"status": "already_running", "reindex": state.reindex.to_dict()}

    ai_info = await _effective_ai_info(state)
    if not ai_info["connected"]:
        raise HTTPException(
            status_code=503,
            detail="Aucun modèle d'embeddings actif (téléchargez un modèle intégré ou démarrez LM Studio).",
        )

    return _start_embedding_job_sync(state, only_pending=True)


@app.post("/api/vlm-enrich")
async def trigger_vlm_enrich() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        return {"status": "already_running", "reindex": state.reindex.to_dict()}

    try:
        vlm_url, vlm_model, _ = await _resolve_vlm_endpoint(state)
    except LocalEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not vlm_model or not vlm_url:
        raise HTTPException(
            status_code=400,
            detail="Aucun modèle Vision (VLM) actif. Téléchargez un VLM dans le gestionnaire ou démarrez LM Studio.",
        )

    targets = state.db.get_captures_needing_vlm(limit=200)
    if not targets:
        return {"status": "nothing_to_do", "reindex": state.reindex.to_dict()}

    state.reindex.running = True
    state.reindex.mode = "vlm"
    state.reindex.done = 0
    state.reindex.total = len(targets)
    state.reindex.current_model = vlm_model
    state.reindex.errors = 0
    state.reindex.last_error = None
    state.reindex_task = asyncio.create_task(_run_vlm_enrich_job(targets, vlm_model, vlm_url))
    return {"status": "started", "reindex": state.reindex.to_dict()}


@app.post("/api/ocr-enrich")
async def trigger_ocr_enrich() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        return {"status": "already_running", "reindex": state.reindex.to_dict()}

    targets = state.db.get_captures_needing_ocr(limit=500)
    if not targets:
        return {"status": "nothing_to_do", "reindex": state.reindex.to_dict()}

    state.reindex.running = True
    state.reindex.mode = "ocr"
    state.reindex.done = 0
    state.reindex.total = len(targets)
    state.reindex.current_model = state.config.ocr_model or "Windows OCR"
    state.reindex.errors = 0
    state.reindex.last_error = None
    state.reindex_task = asyncio.create_task(_run_ocr_enrich_job(targets))
    return {"status": "started", "reindex": state.reindex.to_dict()}


@app.post("/api/structure-all")
async def trigger_structure_all() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        return {"status": "already_running", "reindex": state.reindex.to_dict()}

    try:
        chat_url, chat_model, _ = await _resolve_chat_endpoint(state)
    except LocalEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not chat_model or not chat_url:
        raise HTTPException(
            status_code=400,
            detail="Aucun modèle Chat/LLM actif. Téléchargez un modèle dans le gestionnaire ou démarrez LM Studio.",
        )

    targets = state.db.get_captures_needing_structuring(limit=500)
    if not targets:
        return {"status": "nothing_to_do", "reindex": state.reindex.to_dict()}

    state.reindex.running = True
    state.reindex.mode = "structure"
    state.reindex.done = 0
    state.reindex.total = len(targets)
    state.reindex.current_model = chat_model
    state.reindex.errors = 0
    state.reindex.last_error = None
    state.reindex_task = asyncio.create_task(
        _run_structure_all_job(targets, chat_model, chat_url)
    )
    return {"status": "started", "reindex": state.reindex.to_dict()}


@app.post("/api/vlm-dismiss")
async def dismiss_vlm_pending() -> dict[str, Any]:
    state = get_state()
    updated = state.db.dismiss_pending_vlm()
    return {
        "status": "ok",
        "dismissed_count": updated,
        "stats": state.db.get_stats(state.config.embedding_model),
    }


@app.get("/api/reindex/status")
async def reindex_status() -> dict[str, Any]:
    state = get_state()
    return state.reindex.to_dict()


@app.get("/api/models/local")
async def list_local_models() -> dict[str, Any]:
    state = get_state()
    status = state.engine.get_status()
    status["ai_backend"] = state.config.ai_backend
    status["active_models"] = {
        "embedding": state.config.embedding_model,
        "chat": state.config.chat_model,
        "vlm": state.config.vlm_model,
        "vlm_enabled": state.config.vlm_enabled,
        "ocr": state.config.ocr_model or "windows-ocr",
        "ocr_enabled": state.config.ocr_enabled,
    }
    return status


@app.post("/api/models/local/engine")
async def install_local_engine() -> dict[str, Any]:
    state = get_state()
    if state.engine.get_engine_binary() is not None:
        return {"status": "already_installed", "local_engine": state.engine.get_status()}
    asyncio.create_task(state.engine.ensure_engine_installed())
    return {"status": "started", "local_engine": state.engine.get_status()}


@app.get("/api/models/local/engine/check")
async def check_local_engine_update(force: bool = Query(default=False)) -> dict[str, Any]:
    state = get_state()
    return await state.engine.check_engine_update(force=force)


@app.post("/api/models/local/engine/update")
async def update_local_engine() -> dict[str, Any]:
    state = get_state()
    started = state.engine.start_engine_update()
    return {
        "status": "started" if started else "already_running",
        "local_engine": state.engine.get_status(),
    }


@app.post("/api/models/local/download")
async def download_local_models(payload: DownloadModelsRequest) -> dict[str, Any]:
    state = get_state()
    valid_ids = [mid for mid in payload.model_ids if mid in MODEL_BY_ID]
    if not valid_ids:
        raise HTTPException(status_code=400, detail="Aucun modèle valide sélectionné.")

    started = state.engine.start_downloads(valid_ids)

    if payload.activate:
        cfg = state.config.model_copy()
        if cfg.ai_backend == "lmstudio":
            cfg.ai_backend = "auto"
        for mid in valid_ids:
            spec = MODEL_BY_ID[mid]
            caps = spec.effective_capabilities()
            if "embedding" in caps:
                cfg.embedding_model = mid
            if "chat" in caps:
                cfg.chat_model = mid
            if "vlm" in caps:
                cfg.vlm_model = mid
                cfg.vlm_enabled = True
            if "ocr" in caps and spec.category == "ocr":
                cfg.ocr_model = mid
                cfg.ocr_enabled = True
        save_config(cfg)
        state.config = cfg

    return {
        "status": "started" if started else "up_to_date",
        "started": started,
        "local_engine": state.engine.get_status(),
    }


@app.post("/api/models/local/pause")
async def pause_local_download(payload: LocalModelActionRequest) -> dict[str, Any]:
    state = get_state()
    paused = await state.engine.pause_download(payload.model_id)
    return {
        "status": "paused" if paused else "not_running",
        "local_engine": state.engine.get_status(),
    }


@app.post("/api/models/local/cancel")
async def cancel_local_download(payload: LocalModelActionRequest) -> dict[str, Any]:
    state = get_state()
    cancelled = await state.engine.cancel_download(payload.model_id)
    return {
        "status": "cancelled" if cancelled else "not_running",
        "local_engine": state.engine.get_status(),
    }


@app.post("/api/models/local/activate")
async def activate_local_model(payload: LocalModelActionRequest) -> dict[str, Any]:
    state = get_state()
    if payload.model_id == "windows-ocr":
        cfg = state.config.model_copy()
        cfg.ocr_model = "windows-ocr"
        cfg.ocr_enabled = True
        save_config(cfg)
        state.config = cfg
        return {
            "status": "activated",
            "settings": cfg.model_dump(),
            "stats": state.db.get_stats(cfg.embedding_model),
        }

    spec = MODEL_BY_ID.get(payload.model_id)
    if not spec or not state.engine.is_model_installed(payload.model_id):
        raise HTTPException(status_code=404, detail="Modèle local introuvable ou non téléchargé.")

    cfg = state.config.model_copy()
    if cfg.ai_backend == "lmstudio":
        cfg.ai_backend = "auto"
    caps = spec.effective_capabilities()
    if "embedding" in caps:
        cfg.embedding_model = spec.id
    if "chat" in caps:
        cfg.chat_model = spec.id
    if "vlm" in caps:
        cfg.vlm_model = spec.id
        cfg.vlm_enabled = True
    if "ocr" in caps and spec.category == "ocr":
        cfg.ocr_model = spec.id
        cfg.ocr_enabled = True
    save_config(cfg)
    state.config = cfg
    return {
        "status": "activated",
        "settings": cfg.model_dump(),
        "stats": state.db.get_stats(cfg.embedding_model),
    }


@app.delete("/api/models/local/{model_id}")
async def delete_local_model(model_id: str) -> dict[str, Any]:
    state = get_state()
    deleted = await state.engine.delete_model(model_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Modèle inconnu.")
    return {
        "status": "deleted",
        "local_engine": state.engine.get_status(),
    }


@app.get("/api/settings")
async def get_settings() -> dict[str, Any]:
    state = get_state()
    stats = state.db.get_stats(state.config.embedding_model)
    return {
        "settings": state.config.model_dump(),
        "stats": stats,
    }


@app.post("/api/settings")
@app.put("/api/settings")
async def update_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
    state = get_state()
    if state.reindex.running and payload.storage_dir:
        raise HTTPException(
            status_code=409,
            detail="Impossible de déplacer le dossier pendant une ré-indexation.",
        )

    cfg = state.config.model_copy()

    if payload.ai_backend is not None and payload.ai_backend in ("auto", "builtin", "lmstudio"):
        cfg.ai_backend = payload.ai_backend
    if payload.lmstudio_url is not None:
        cfg.lmstudio_url = payload.lmstudio_url.strip().rstrip("/")
    if payload.embedding_model is not None:
        cfg.embedding_model = payload.embedding_model.strip() or cfg.embedding_model
    if payload.chat_model is not None:
        cfg.chat_model = payload.chat_model.strip()
    if payload.vlm_enabled is not None:
        cfg.vlm_enabled = payload.vlm_enabled
    if payload.vlm_model is not None:
        cfg.vlm_model = payload.vlm_model.strip()
    if payload.ocr_enabled is not None:
        cfg.ocr_enabled = payload.ocr_enabled
    if payload.ocr_model is not None:
        cfg.ocr_model = payload.ocr_model.strip() or "windows-ocr"
    if payload.fast_ai_mode is not None:
        cfg.fast_ai_mode = payload.fast_ai_mode
    if payload.ai_structuring_enabled is not None:
        cfg.ai_structuring_enabled = payload.ai_structuring_enabled
    if payload.excluded_domains is not None:
        cfg.excluded_domains = payload.excluded_domains
    if payload.youtube_interval_seconds is not None:
        cfg.youtube_interval_seconds = payload.youtube_interval_seconds
    if payload.retention_days is not None:
        cfg.retention_days = payload.retention_days
    if payload.capture_paused is not None:
        cfg.capture_paused = payload.capture_paused

    if payload.storage_dir is not None and payload.storage_dir.strip():
        old_dir = Path(cfg.storage_dir).resolve()
        new_dir = Path(payload.storage_dir.strip()).expanduser().resolve()
        if new_dir != old_dir:
            await state.engine.shutdown()
            state.db.close()
            migrate_storage_directory(old_dir, new_dir)
            cfg.storage_dir = str(new_dir)
            state.db = FlashbackDB(new_dir)
            state.engine.set_storage_dir(new_dir)

    save_config(cfg)
    state.config = cfg
    purged = state.db.purge_expired(cfg.retention_days)
    stats = state.db.get_stats(cfg.embedding_model)

    return {
        "status": "updated",
        "purged_count": purged,
        "settings": cfg.model_dump(),
        "stats": stats,
    }


@app.post("/api/purge")
async def manual_purge() -> dict[str, Any]:
    state = get_state()
    purged = state.db.purge_expired(state.config.retention_days)
    return {
        "status": "ok",
        "purged_count": purged,
        "stats": state.db.get_stats(state.config.embedding_model),
    }


@app.post("/api/reset")
async def reset_database() -> dict[str, Any]:
    state = get_state()
    if state.reindex.running:
        raise HTTPException(
            status_code=409,
            detail="Une tâche d'indexation est en cours. Patientez avant de réinitialiser.",
        )
    res = state.db.reset_all()
    state.config.ai_backend = "auto"
    save_config(state.config)
    clear_lmstudio_caches()
    state.reindex = ReindexStatus()
    return {
        "status": "reset",
        "deleted_captures": res["deleted_captures"],
        "removed_files": res["removed_files"],
        "stats": state.db.get_stats(state.config.embedding_model),
    }


@app.get("/api/app-update")
async def get_app_update(force: bool = Query(default=False)) -> dict[str, Any]:
    state = get_state()
    return await check_for_app_update(Path(state.config.storage_dir), force=force)


@app.post("/api/app-update/download")
async def download_app_update() -> dict[str, Any]:
    state = get_state()
    return await start_update_download(Path(state.config.storage_dir))


@app.post("/api/app-update/install")
async def install_app_update() -> dict[str, Any]:
    return launch_downloaded_installer()


@app.get("/api/images/{filename}")
async def serve_image(filename: str) -> FileResponse:
    state = get_state()
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
    file_path = state.db.images_dir / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image introuvable.")
    return FileResponse(file_path, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# OpenAI-Compatible Relay (/v1/*) for Sharing Loaded Models (e.g. Orbit AI)
# ---------------------------------------------------------------------------


@app.get("/v1/models")
async def openai_list_models() -> dict[str, Any]:
    """Expose loaded/available local models in OpenAI format (generation models listed first)."""
    state = get_state()
    ai_info = await _effective_ai_info(state)
    ordered_ids: list[str] = []

    if ai_info["active_backend"] == "builtin":
        gen_first = [
            *state.engine.list_installed_ids("chat"),
            *state.engine.list_installed_ids("vlm"),
        ]
        embed_next = state.engine.list_installed_ids("embedding")
        ordered_ids = list(dict.fromkeys([*gen_first, *embed_next]))
    else:
        raw_lms = list(ai_info.get("lmstudio_models") or [])
        gen_lms = [m for m in raw_lms if "embed" not in m.lower() and "bge-" not in m.lower()]
        emb_lms = [m for m in raw_lms if m not in gen_lms]
        ordered_ids = list(dict.fromkeys([*gen_lms, *emb_lms]))

    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": 0,
                "owned_by": "flashback",
            }
            for mid in ordered_ids
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request) -> Response:
    """Relay OpenAI-compatible chat requests to the active Flashback/LM Studio model in VRAM."""
    state = get_state()
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="JSON invalide.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Corps JSON objet requis.")

    try:
        target_url, resolved_model, _ = await _resolve_chat_endpoint(state)
    except LocalEngineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not target_url or not resolved_model:
        raise HTTPException(
            status_code=503,
            detail="Aucun modèle Chat/VLM actif dans Flashback ou LM Studio.",
        )

    forward_payload = dict(payload)
    req_model = str(forward_payload.get("model") or "").strip()
    if not req_model or req_model.lower() == "auto" or req_model in MODEL_BY_ID:
        forward_payload["model"] = resolved_model

    upstream_url = f"{target_url.rstrip('/')}/v1/chat/completions"

    if forward_payload.get("stream"):
        async def _relay_stream():
            async with httpx.AsyncClient(timeout=180.0) as client:
                async with client.stream("POST", upstream_url, json=forward_payload) as resp:
                    if resp.status_code >= 400:
                        err_body = await resp.aread()
                        yield err_body
                        return
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            _relay_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(upstream_url, json=forward_payload)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


@app.post("/v1/embeddings")
async def openai_embeddings(request: Request) -> Response:
    """Relay OpenAI-compatible embeddings requests to the active Flashback/LM Studio engine."""
    state = get_state()
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="JSON invalide.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Corps JSON objet requis.")

    try:
        target_url, resolved_model = await _resolve_embed_endpoint(state)
    except LMStudioError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    forward_payload = dict(payload)
    if not str(forward_payload.get("model") or "").strip():
        forward_payload["model"] = resolved_model

    upstream_url = f"{target_url.rstrip('/')}/v1/embeddings"
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(upstream_url, json=forward_payload)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ---------------------------------------------------------------------------
# Web UI Hosting (http://127.0.0.1:8765/)
# ---------------------------------------------------------------------------

_EXTENSION_DIR = (
    Path(sys.executable).resolve().parent / "extension"
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent / "extension"
)


def _extension_file(rel_path: str) -> Path:
    target = (_EXTENSION_DIR / rel_path).resolve()
    if not str(target).startswith(str(_EXTENSION_DIR.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Fichier UI introuvable.")
    return target


_NO_CACHE_HEADERS = {"Cache-Control": "no-cache, no-store, must-revalidate"}


@app.get("/")
async def ui_index() -> FileResponse:
    return FileResponse(
        _extension_file("timeline.html"),
        media_type="text/html",
        headers=_NO_CACHE_HEADERS,
    )


@app.get("/styles.css")
async def ui_styles() -> FileResponse:
    return FileResponse(
        _extension_file("styles.css"),
        media_type="text/css",
        headers=_NO_CACHE_HEADERS,
    )


@app.get("/timeline.js")
async def ui_script() -> FileResponse:
    return FileResponse(
        _extension_file("timeline.js"),
        media_type="application/javascript",
        headers=_NO_CACHE_HEADERS,
    )


@app.get("/logo-1000.png")
async def ui_logo() -> FileResponse:
    return FileResponse(_extension_file("logo-1000.png"), media_type="image/png")


@app.get("/icon-512.png")
async def ui_icon_512() -> FileResponse:
    return FileResponse(_extension_file("icon-512.png"), media_type="image/png")


@app.get("/favicon.ico")
async def ui_favicon() -> FileResponse:
    return FileResponse(
        _extension_file("icons/icon32.png"),
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/icons/{filename}")
async def ui_icon(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Icône invalide.")
    return FileResponse(
        _extension_file(f"icons/{safe_name}"),
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )
