from __future__ import annotations

import base64
import io
import json
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import numpy as np
from PIL import Image

_ORIGIN_HTTPX_CLIENT = httpx.AsyncClient
_SHARED_HTTP_CLIENT: httpx.AsyncClient | None = None
_MODELS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MODELS_CACHE_TTL = 8.0

_EXPANSION_CACHE: OrderedDict[tuple[str, tuple[str, ...], str], list[str]] = OrderedDict()
_EXPANSION_CACHE_MAX = 128
_LAST_VLM_ERROR: str | None = None

_VLM_NAME_HINTS = (
    "vl",
    "vision",
    "llava",
    "pixtral",
    "minicpm",
    "internvl",
    "molmo",
    "moondream",
    "smolvlm",
    "paligemma",
    "gemma-3",
    "gemma3",
    "phi-3.5-vision",
    "phi-4-multimodal",
    "janus",
    "florence",
)


def get_last_vlm_error() -> str | None:
    return _LAST_VLM_ERROR


class LMStudioError(RuntimeError):
    """Raised when LM Studio is unreachable or returns an invalid response."""


def _normalize_base_url(base_url: str) -> str:
    return (base_url or "http://localhost:1234").strip().rstrip("/")


def _fast_loopback_url(base_url: str) -> str:
    """Avoid Windows IPv6 ::1 2-second SYN delay on localhost probes."""
    norm = _normalize_base_url(base_url)
    return re.sub(r"^(https?://)localhost(?=(:\d+)?(?:/|$))", r"\g<1>127.0.0.1", norm, flags=re.IGNORECASE)


@asynccontextmanager
async def _http_client_ctx(
    timeout: float | httpx.Timeout,
) -> AsyncIterator[tuple[httpx.AsyncClient, bool]]:
    """Reuse keep-alive HTTP connections in production while staying compatible with test mocks."""
    global _SHARED_HTTP_CLIENT
    if httpx.AsyncClient is not _ORIGIN_HTTPX_CLIENT:
        async with httpx.AsyncClient(timeout=timeout) as mocked_client:
            yield mocked_client, False
        return

    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTPX_CLOSED(_SHARED_HTTP_CLIENT):
        _SHARED_HTTP_CLIENT = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
            timeout=60.0,
        )
    yield _SHARED_HTTP_CLIENT, True


def _SHARED_HTTPX_CLOSED(client: httpx.AsyncClient) -> bool:
    return bool(getattr(client, "is_closed", False))


async def list_models(base_url: str) -> dict[str, Any]:
    """Query GET /v1/models from LM Studio with fast loopback and short TTL cache."""
    norm = _normalize_base_url(base_url)
    use_cache = httpx.AsyncClient is _ORIGIN_HTTPX_CLIENT
    if use_cache:
        cached = _MODELS_CACHE.get(norm)
        if cached and (time.monotonic() - cached[0]) < _MODELS_CACHE_TTL:
            return dict(cached[1])

    url = f"{_fast_loopback_url(norm)}/v1/models"
    try:
        timeout = httpx.Timeout(connect=0.6, read=1.8, write=1.5, pool=1.0)
        async with _http_client_ctx(timeout) as (client, pooled):
            req_kw = {"timeout": timeout} if pooled else {}
            resp = await client.get(url, **req_kw)
            resp.raise_for_status()
            data = resp.json()
        raw_models = data.get("data", [])
        model_ids = [
            str(m["id"]) for m in raw_models if isinstance(m, dict) and m.get("id")
        ]
        result = {"connected": True, "models": model_ids, "error": None}
    except Exception as exc:
        result = {"connected": False, "models": [], "error": str(exc)}

    if use_cache:
        _MODELS_CACHE[norm] = (time.monotonic(), dict(result))
    return result


async def _post_embeddings_raw(
    client: httpx.AsyncClient,
    req_kw: dict[str, Any],
    url: str,
    model: str,
    batch: list[str],
) -> list[np.ndarray]:
    resp = await client.post(
        url,
        json={"model": model, "input": batch},
        **req_kw,
    )
    resp.raise_for_status()
    payload = resp.json()
    items = sorted(payload.get("data", []), key=lambda x: x.get("index", 0))
    if len(items) != len(batch):
        raise LMStudioError(
            f"Nombre de vecteurs inattendu ({len(items)} != {len(batch)})."
        )
    return [np.asarray(item["embedding"], dtype=np.float32) for item in items]


async def _embed_single_with_400_fallback(
    client: httpx.AsyncClient,
    req_kw: dict[str, Any],
    url: str,
    model: str,
    text: str,
) -> np.ndarray:
    """Retry a single oversized embedding input with progressive truncation on HTTP 400."""
    candidate = text[:8000] if text else " "
    for limit in (None, 4000, 2000, 1000, 500, 250):
        trimmed = (candidate[:limit].strip() or " ") if limit is not None else candidate
        if limit is not None and len(trimmed) >= len(candidate):
            continue
        try:
            vecs = await _post_embeddings_raw(client, req_kw, url, model, [trimmed])
            return vecs[0]
        except httpx.HTTPStatusError as exc:
            if exc.response is None or exc.response.status_code != 400 or limit == 250:
                raise
            candidate = trimmed
    raise LMStudioError("Impossible de vectoriser ce texte après réduction.")


async def get_embeddings(
    base_url: str,
    texts: list[str],
    model: str,
    *,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Generate float32 embeddings via POST /v1/embeddings."""
    if not texts:
        return []
    if not model:
        raise LMStudioError("Aucun modèle d'embeddings configuré.")

    url = f"{_normalize_base_url(base_url)}/v1/embeddings"
    vectors: list[np.ndarray] = []

    try:
        async with _http_client_ctx(45.0) as (client, pooled):
            req_kw = {"timeout": 45.0} if pooled else {}
            for i in range(0, len(texts), batch_size):
                batch = [t[:8000] if t else " " for t in texts[i : i + batch_size]]
                try:
                    vectors.extend(
                        await _post_embeddings_raw(client, req_kw, url, model, batch)
                    )
                except httpx.HTTPStatusError as exc:
                    if exc.response is None or exc.response.status_code != 400:
                        raise
                    for item_text in batch:
                        vectors.append(
                            await _embed_single_with_400_fallback(
                                client, req_kw, url, model, item_text
                            )
                        )
        return vectors
    except LMStudioError:
        raise
    except Exception as exc:
        raise LMStudioError(f"Erreur LM Studio (/v1/embeddings): {exc}") from exc


async def get_single_embedding(
    base_url: str, text: str, model: str
) -> np.ndarray | None:
    """Return a single query embedding or None if LM Studio is offline."""
    try:
        vecs = await get_embeddings(base_url, [text], model, batch_size=1)
        return vecs[0] if vecs else None
    except LMStudioError:
        return None


def clear_lmstudio_caches() -> None:
    global _LAST_VLM_ERROR
    _EXPANSION_CACHE.clear()
    _MODELS_CACHE.clear()
    _LAST_VLM_ERROR = None


def _is_vlm_name(model_id: str) -> bool:
    low = model_id.lower()
    return any(hint in low for hint in _VLM_NAME_HINTS)


def pick_chat_model(available_models: list[str], configured_model: str) -> str:
    """Return configured chat model or auto-select a loaded text chat model."""
    if configured_model and configured_model.strip():
        return configured_model.strip()
    non_embed = [m for m in available_models if "embed" not in m.lower()]
    for mid in non_embed:
        if not _is_vlm_name(mid):
            return mid
    return non_embed[0] if non_embed else ""


def pick_vlm_model(available_models: list[str], configured_model: str) -> str:
    """Return configured VLM model or auto-select a loaded vision-capable model."""
    if configured_model and configured_model.strip():
        return configured_model.strip()
    non_embed = [m for m in available_models if "embed" not in m.lower()]
    for mid in non_embed:
        if _is_vlm_name(mid):
            return mid
    return non_embed[0] if non_embed else ""


def _extract_message_text(message: dict[str, Any], *, allow_reasoning_fallback: bool = True) -> str:
    raw = message.get("content", "")
    if isinstance(raw, list):
        parts = [
            str(p.get("text", ""))
            for p in raw
            if isinstance(p, dict) and p.get("type") in ("text", "output_text")
        ]
        text = " ".join(parts)
    else:
        text = str(raw or "")

    # Strip complete <think>...</think> blocks emitted by reasoning models
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip trailing unclosed <think>... if something existed before it
    before_open_think = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
    if before_open_think:
        return before_open_think

    if not allow_reasoning_fallback:
        return ""

    # Fallback: some thinking models put everything in reasoning_content or an unclosed <think>
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    if reasoning:
        return reasoning
    if "<think>" in text:
        inner = re.sub(r"</?think>", "", text).strip()
        if inner:
            return inner
    return ""


_REASONING_NAME_HINTS = ("qwen3", "lfm3", "deepseek-r1", "qwq", "thinking", "reasoning", "gpt-oss")


def is_reasoning_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(hint in low for hint in _REASONING_NAME_HINTS)


def _apply_fast_thinking_hint(
    messages: list[dict[str, Any]], model: str, fast_mode: bool
) -> list[dict[str, Any]]:
    """Disable extended reasoning overhead on Qwen3 / LFM3 models when fast_mode is enabled."""
    low_model = (model or "").lower()
    if not fast_mode or ("qwen3" not in low_model and "lfm3" not in low_model) or not messages:
        return messages
    cloned = [dict(m) for m in messages]
    last = cloned[-1]
    content = last.get("content")
    if isinstance(content, str):
        if "/no_think" not in content:
            last["content"] = f"{content}\n/no_think"
    elif isinstance(content, list):
        new_parts = [dict(p) if isinstance(p, dict) else p for p in content]
        for p in new_parts:
            if isinstance(p, dict) and p.get("type") == "text":
                txt = str(p.get("text", ""))
                if "/no_think" not in txt:
                    p["text"] = f"{txt}\n/no_think"
                break
        last["content"] = new_parts
    return cloned


def _build_chat_payload(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    fast_mode: bool,
    stream: bool = False,
) -> dict[str, Any]:
    """Construct an OpenAI chat payload with fast thinking suppression on built-in llama-server."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stream:
        payload["stream"] = True
    if fast_mode and ":8767" in _normalize_base_url(base_url):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


async def chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    fast_mode: bool = True,
) -> str:
    """Call POST /v1/chat/completions and return assistant text."""
    if not model:
        raise LMStudioError("Aucun modèle de chat chargé ou configuré dans LM Studio.")

    url = f"{_normalize_base_url(base_url)}/v1/chat/completions"
    prepared_messages = _apply_fast_thinking_hint(messages, model, fast_mode)

    async def _post_once(req_messages: list[dict[str, Any]], req_max_tokens: int) -> dict[str, Any]:
        body = _build_chat_payload(
            base_url,
            model,
            req_messages,
            temperature=temperature,
            max_tokens=req_max_tokens,
            fast_mode=fast_mode,
        )
        async with _http_client_ctx(timeout) as (client, pooled):
            req_kw = {"timeout": timeout} if pooled else {}
            resp = await client.post(url, json=body, **req_kw)
            if resp.status_code >= 400:
                detail = ""
                try:
                    err_json = resp.json()
                    if isinstance(err_json.get("error"), dict):
                        detail = str(err_json["error"].get("message", ""))
                    elif err_json.get("error"):
                        detail = str(err_json["error"])
                except Exception:
                    detail = resp.text[:250]
                raise LMStudioError(
                    f"HTTP {resp.status_code} de LM Studio : {detail or resp.reason_phrase}"
                )
            return resp.json()

    try:
        data = await _post_once(prepared_messages, max_tokens)
        choices = data.get("choices") or []
        if not choices:
            raise LMStudioError("Réponse vide de LM Studio (/v1/chat/completions).")

        choice0 = choices[0]
        msg = choice0.get("message") or {}
        finish_reason = str(choice0.get("finish_reason") or "")
        strict_content = _extract_message_text(msg, allow_reasoning_fallback=False)

        # If a thinking model hit max_tokens inside <think>/reasoning before emitting content, retry once
        if not strict_content and finish_reason == "length" and max_tokens < 4096:
            retry_msgs = [
                {"role": "system", "content": "Donne directement la réponse finale concise sans long raisonnement."},
                *messages,
            ]
            try:
                data2 = await _post_once(retry_msgs, 4096)
                choices2 = data2.get("choices") or []
                if choices2:
                    choice0 = choices2[0]
                    msg = choice0.get("message") or {}
                    finish_reason = str(choice0.get("finish_reason") or "")
            except LMStudioError:
                pass

        content = _extract_message_text(msg, allow_reasoning_fallback=True)
        if not content:
            content = str(choice0.get("text") or "").strip()
        if not content:
            raise LMStudioError(
                f"Réponse texte vide renvoyée par « {model} » (finish_reason={finish_reason or 'unknown'})."
            )
        return content
    except LMStudioError:
        raise
    except Exception as exc:
        raise LMStudioError(f"Erreur LM Studio (/v1/chat/completions): {exc}") from exc


async def stream_chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 120.0,
    fast_mode: bool = True,
    max_visible_chars: int = 650,
) -> AsyncIterator[str]:
    """Stream text tokens from LM Studio POST /v1/chat/completions (SSE)."""
    if not model:
        raise LMStudioError("Aucun modèle de chat chargé ou configuré dans LM Studio.")

    url = f"{_normalize_base_url(base_url)}/v1/chat/completions"
    prepared_messages = _apply_fast_thinking_hint(messages, model, fast_mode)
    emitted_content = False
    reasoning_buf: list[str] = []
    raw_content_buf = ""

    stream_body = _build_chat_payload(
        base_url,
        model,
        prepared_messages,
        temperature=temperature,
        max_tokens=max_tokens,
        fast_mode=fast_mode,
        stream=True,
    )
    try:
        async with _http_client_ctx(timeout) as (client, pooled):
            req_kw = {"timeout": timeout} if pooled else {}
            async with client.stream("POST", url, json=stream_body, **req_kw) as resp:
                if resp.status_code >= 400:
                    raw_err = (await resp.aread()).decode("utf-8", errors="ignore")
                    raise LMStudioError(
                        f"HTTP {resp.status_code} de LM Studio : {raw_err[:250] or resp.reason_phrase}"
                    )

                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        piece_str = str(piece)
                        emitted_content = True
                        raw_content_buf += piece_str
                        yield piece_str

                        # In fast_mode, stop early on sentence end once visible summary is long enough
                        if fast_mode and max_visible_chars > 0:
                            visible = re.sub(
                                r"<think>[\s\S]*?</think>", "", raw_content_buf
                            )
                            if "<think>" not in visible and len(visible.strip()) >= max_visible_chars:
                                if piece_str.rstrip().endswith((".", "!", "?", "\n")):
                                    break
                    else:
                        r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                        if r_piece:
                            reasoning_buf.append(str(r_piece))

        if not emitted_content and reasoning_buf:
            full_r = "".join(reasoning_buf).strip()
            if len(full_r) > 450:
                tail = full_r[-450:]
                sp = tail.find(" ")
                full_r = ("…" + tail[sp + 1 :]) if sp > 0 else ("…" + tail)
            yield full_r
        elif not emitted_content:
            raise LMStudioError(f"Réponse texte vide renvoyée par « {model} ».")
    except LMStudioError:
        raise
    except Exception as exc:
        raise LMStudioError(f"Erreur streaming LM Studio : {exc}") from exc


def _prepare_vlm_image_data_uri(
    image_b64: str, max_width: int = 640, quality: int = 74
) -> str:
    """Resize large screenshots cleanly for fast, reliable VLM inference."""
    raw_payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
    try:
        raw_bytes = base64.b64decode(raw_payload)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width or rgb.height > max_width:
                rgb.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return (
            image_b64
            if image_b64.startswith("data:")
            else f"data:image/jpeg;base64,{raw_payload}"
        )


async def _describe_image_with_prompt(
    base_url: str,
    image_b64: str,
    prompt: str,
    model: str,
    *,
    fast_mode: bool = True,
    max_image_dim: int | None = None,
    max_tokens: int = 1536,
) -> str | None:
    global _LAST_VLM_ERROR
    if not image_b64 or not model:
        _LAST_VLM_ERROR = "Image ou modèle VLM manquant."
        return None
    target_dim = max_image_dim if max_image_dim is not None else (640 if fast_mode else 896)
    data_uri = _prepare_vlm_image_data_uri(
        image_b64,
        max_width=target_dim,
        quality=72 if fast_mode else 78,
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }
    ]
    try:
        desc = await chat_completion(
            base_url,
            messages,
            model,
            temperature=0.1,
            max_tokens=max_tokens,
            timeout=90.0,
            fast_mode=fast_mode,
        )
        if not desc or not desc.strip():
            _LAST_VLM_ERROR = f"Modèle VLM « {model} » : réponse vide."
            return None
        _LAST_VLM_ERROR = None
        return desc.strip()
    except LMStudioError as exc:
        _LAST_VLM_ERROR = f"Modèle VLM « {model} » : {exc}"
        return None


def _clean_vlm_context_excerpt(context_text: str, max_chars: int = 900) -> str:
    """Extract clean page/video text context without prior VLM/structuring blocks."""
    raw = (context_text or "").strip()
    if not raw:
        return ""
    for marker in ("[Description visuelle]", "[Synthèse structurée]"):
        if raw.startswith(marker):
            return ""
    cut = raw
    for marker in ("\n[Description visuelle]", "\n[Synthèse structurée]"):
        idx = cut.find(marker)
        if idx != -1:
            cut = cut[:idx]
    cleaned = re.sub(r"\s+", " ", cut).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0].strip() or cleaned[:max_chars]


def _sanitize_vlm_output(raw: str) -> str | None:
    """Clean markdown fences and strip any accidentally echoed prompt tail lines."""
    if not raw:
        return None
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw.strip()).strip()
    if not cleaned:
        return None
    # Guard against small VLMs echoing prompt context blocks after Contexte de l'image
    for stop_marker in (
        "\nPage source :",
        "\nTexte / description associée :",
        "\nRègle essentielle :",
        "\nVidéo YouTube :",
    ):
        idx = cleaned.find(stop_marker)
        if idx > 0:
            cleaned = cleaned[:idx].rstrip()
    return cleaned or None


async def describe_frame_vlm(
    base_url: str,
    image_b64: str,
    title: str,
    timestamp_sec: int,
    model: str,
    *,
    fast_mode: bool = True,
) -> str | None:
    """Use an OpenAI-compatible VLM endpoint to describe a YouTube video frame in structured French."""
    mins, secs = divmod(max(0, int(timestamp_sec)), 60)
    prompt = (
        f"Vidéo YouTube : « {title} » à {mins:02d}:{secs:02d}.\n"
        "Règle essentielle : identifie d'abord le domaine principal et la thématique centrale de la vidéo à partir "
        "du titre et de l'image (par exemple « jeu vidéo » si la vidéo porte sur un jeu vidéo), pas uniquement des détails isolés.\n\n"
        "Réponds uniquement en français, sans phrase d'introduction, sans bloc Markdown et sans répéter les lignes ci-dessus, "
        "en respectant EXACTEMENT ce format :\n\n"
        "[Synthèse structurée]\n"
        "• Sujet / Titre : <thématique centrale et sujet principal global de la vidéo, puis l'instant visible>\n"
        "• Contexte global : <1 à 2 phrases précisant le domaine principal, le genre et le thème central de la vidéo "
        "(ex. jeu vidéo FPS compétitif, histoire/lore de jeu vidéo, tutoriel informatique, vulgarisation scientifique, etc.)>\n"
        "• Description : <1 à 2 phrases précises reliant ce qui est affiché à l'écran à la thématique centrale de la vidéo>\n"
        "• Contexte & Mots-clés : <12 à 20 mots-clés et expressions riches, en commençant OBLIGATOIREMENT par le contexte global "
        "et le domaine principal (ex. jeu vidéo, gaming, FPS, esport, lore, tutoriel, etc.), suivis du sujet central, "
        "des thèmes, personnages, objets, interface et texte lisible>\n\n"
        "[Description visuelle] :\n"
        "Contexte de l'image : <2 à 3 phrases détaillant la scène en la replaçant dans le contexte global de la vidéo, "
        "les éléments visuels principaux, les couleurs et tout texte ou schéma lisible>"
    )
    out = await _describe_image_with_prompt(
        base_url, image_b64, prompt, model, fast_mode=fast_mode
    )
    return _sanitize_vlm_output(out or "")


async def extract_text_ocr_vlm(
    base_url: str,
    image_b64: str,
    model: str,
) -> str:
    """Extract verbatim visible text from an image using a compact local VLM/OCR model."""
    prompt = (
        "Transcribe ALL visible text in this image verbatim, preserving line breaks. "
        "Output ONLY the extracted text without any introduction, explanation, or markdown."
    )
    out = await _describe_image_with_prompt(
        base_url, image_b64, prompt, model, fast_mode=True
    )
    return (out or "").strip()


async def extract_image_search_query_vlm(
    base_url: str,
    image_b64: str,
    model: str,
    *,
    fast_mode: bool = True,
) -> dict[str, Any]:
    """Analyze a query image globally to extract its main subject, context, and search keywords."""
    prompt = (
        "Identifie l'objet/scène de l'image pour chercher dans un historique web/vidéo.\n"
        "Réponds UNIQUEMENT en JSON court :\n"
        '{"context": "<sujet court 2-4 mots, ex: Ballon de volleyball>", '
        '"keywords": ["<6 à 8 mots-clés variés en français et anglais, ex: volleyball, match, sport>"]}'
    )
    raw = await _describe_image_with_prompt(
        base_url,
        image_b64,
        prompt,
        model,
        fast_mode=fast_mode,
        max_image_dim=384,
        max_tokens=180,
    )
    if not raw:
        return {}

    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()

    context_str = ""
    keywords: list[str] = []

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                context_str = str(parsed.get("context") or parsed.get("subject") or "").strip()
                raw_kw = parsed.get("keywords") or []
                if isinstance(raw_kw, list):
                    keywords = [str(k).strip() for k in raw_kw if str(k).strip()]
                elif isinstance(raw_kw, str):
                    keywords = [k.strip() for k in raw_kw.split(",") if k.strip()]
        except Exception:
            pass

    if not context_str and not keywords:
        lines = [ln.strip(" •-*") for ln in cleaned.splitlines() if ln.strip()]
        if lines:
            context_str = lines[0][:120]
            if len(lines) > 1:
                for extra in lines[1:]:
                    for part in re.split(r"[,;|]", extra):
                        p = part.strip(" .")
                        if 2 <= len(p) <= 45:
                            keywords.append(p)

    dedup_kw: list[str] = []
    seen_kw: set[str] = set()
    for kw in keywords:
        low = kw.casefold()
        if low not in seen_kw and len(kw) >= 2:
            seen_kw.add(low)
            dedup_kw.append(kw)

    if not context_str and dedup_kw:
        context_str = " ".join(dedup_kw[:3])

    return {
        "context": context_str,
        "keywords": dedup_kw[:12],
    }


async def describe_web_image_vlm(
    base_url: str,
    image_b64: str,
    title: str,
    url: str,
    model: str,
    *,
    fast_mode: bool = True,
    context_text: str = "",
    is_video: bool = False,
) -> str | None:
    """Describe a web image or video capture in French using LM Studio VLM in a structured format."""
    context_excerpt = _clean_vlm_context_excerpt(context_text)
    kind_label = "de la vidéo" if is_video else "de la page ou de l'image"
    context_block = (
        f"Texte / description associée :\n{context_excerpt}\n"
        if context_excerpt
        else ""
    )
    prompt = (
        f"Page source : « {title} » ({url}).\n"
        f"{context_block}"
        "Règle essentielle : identifie d'abord le domaine principal et la thématique centrale à partir de l'image, "
        "du titre et du texte associé (par exemple « jeu vidéo » si le contenu porte sur un jeu vidéo), pas uniquement des détails visuels isolés.\n\n"
        "Réponds uniquement en français, sans phrase d'introduction, sans bloc Markdown et sans répéter le texte source ci-dessus, "
        "en respectant EXACTEMENT ce format :\n\n"
        "[Synthèse structurée]\n"
        f"• Sujet / Titre : <thématique centrale et sujet principal global {kind_label}>\n"
        f"• Contexte global : <1 à 2 phrases précisant le domaine principal, la catégorie générale et le thème central "
        f"{kind_label} (ex. jeu vidéo FPS, cinématique/lore gaming, tutoriel informatique, actualité tech, etc.)>\n"
        f"• Description : <1 à 2 phrases précises reliant ce qui est visible sur l'image au thème central {kind_label}>\n"
        "• Contexte & Mots-clés : <12 à 20 mots-clés et expressions riches, en commençant OBLIGATOIREMENT par le contexte global "
        "et le domaine principal (ex. jeu vidéo, gaming, FPS, esport, lore, tutoriel, etc.), suivis de la thématique centrale, "
        "du titre, des concepts, personnages, objets, couleurs et texte lisible>\n\n"
        "[Description visuelle] :\n"
        f"Contexte de l'image : <2 à 3 phrases détaillant la scène en la replaçant dans le contexte global {kind_label}, "
        "les éléments visuels principaux, les couleurs et tout texte visible>"
    )
    out = await _describe_image_with_prompt(
        base_url, image_b64, prompt, model, fast_mode=fast_mode
    )
    return _sanitize_vlm_output(out or "")


async def extract_text_ocr_vlm(
    base_url: str,
    image_b64: str,
    model: str,
) -> str:
    """Extract verbatim visible text from an image using a compact local VLM/OCR model."""
    prompt = (
        "Transcribe ALL visible text in this image verbatim, preserving line breaks. "
        "Output ONLY the extracted text without any introduction, explanation, or markdown."
    )
    out = await _describe_image_with_prompt(
        base_url, image_b64, prompt, model, fast_mode=True
    )
    return (out or "").strip()


async def extract_image_search_query_vlm(
    base_url: str,
    image_b64: str,
    model: str,
    *,
    fast_mode: bool = True,
) -> dict[str, Any]:
    """Analyze a query image globally to extract its main subject, context, and search keywords."""
    prompt = (
        "Identifie l'objet/scène de l'image pour chercher dans un historique web/vidéo.\n"
        "Réponds UNIQUEMENT en JSON court :\n"
        '{"context": "<sujet court 2-4 mots, ex: Ballon de volleyball>", '
        '"keywords": ["<6 à 8 mots-clés variés en français et anglais, ex: volleyball, match, sport>"]}'
    )
    raw = await _describe_image_with_prompt(
        base_url,
        image_b64,
        prompt,
        model,
        fast_mode=fast_mode,
        max_image_dim=384,
        max_tokens=180,
    )
    if not raw:
        return {}

    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()

    context_str = ""
    keywords: list[str] = []

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                context_str = str(parsed.get("context") or parsed.get("subject") or "").strip()
                raw_kw = parsed.get("keywords") or []
                if isinstance(raw_kw, list):
                    keywords = [str(k).strip() for k in raw_kw if str(k).strip()]
                elif isinstance(raw_kw, str):
                    keywords = [k.strip() for k in raw_kw.split(",") if k.strip()]
        except Exception:
            pass

    if not context_str and not keywords:
        lines = [ln.strip(" •-*") for ln in cleaned.splitlines() if ln.strip()]
        if lines:
            context_str = lines[0][:120]
            if len(lines) > 1:
                for extra in lines[1:]:
                    for part in re.split(r"[,;|]", extra):
                        p = part.strip(" .")
                        if 2 <= len(p) <= 45:
                            keywords.append(p)

    dedup_kw: list[str] = []
    seen_kw: set[str] = set()
    for kw in keywords:
        low = kw.casefold()
        if low not in seen_kw and len(kw) >= 2:
            seen_kw.add(low)
            dedup_kw.append(kw)

    if not context_str and dedup_kw:
        context_str = " ".join(dedup_kw[:3])

    return {
        "context": context_str,
        "keywords": dedup_kw[:12],
    }


async def expand_query_multilingual(
    base_url: str,
    query: str,
    target_languages: list[str],
    model: str,
    *,
    fast_mode: bool = True,
) -> list[str]:
    """Correct typos and translate a search query into target languages via LM Studio.

    Results are cached in memory for identical (query, target_languages, model) tuples.
    """
    clean_q = (query or "").strip()
    if not clean_q or not model:
        return []

    langs = tuple(sorted({lang.strip().lower() for lang in target_languages if lang.strip()}))
    cache_key = (clean_q.lower(), langs, model)
    if cache_key in _EXPANSION_CACHE:
        _EXPANSION_CACHE.move_to_end(cache_key)
        return list(_EXPANSION_CACHE[cache_key])

    langs_desc = ", ".join(langs) if langs else "français, anglais, arabe"
    prompt = (
        f"Requête de recherche utilisateur : « {clean_q} »\n"
        f"Langues cibles présentes dans l'historique : {langs_desc}.\n"
        "Corrige les éventuelles fautes d'orthographe dans la langue d'origine, puis traduis "
        "la requête dans les langues cibles demandées (par ex. français, anglais, arabe).\n"
        "Réponds UNIQUEMENT par un tableau JSON de 2 à 4 chaînes courtes (sans explication ni markdown). "
        'Exemple : ["coucher de soleil", "sunset", "غروب الشمس"]'
    )
    try:
        raw = await chat_completion(
            base_url,
            [{"role": "user", "content": prompt}],
            model,
            temperature=0.0,
            max_tokens=600,
            timeout=18.0,
            fast_mode=fast_mode,
        )
    except LMStudioError:
        return []

    variants: list[str] = []
    # Try JSON array extraction first
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                variants = [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            variants = []

    if not variants:
        for line in raw.splitlines():
            cleaned = re.sub(r"^[\-\*\d\.\)\"\'\s]+|[\"\'\s,]+$", "", line).strip()
            if cleaned and len(cleaned) <= 100:
                variants.append(cleaned)

    seen = {clean_q.lower()}
    deduped: list[str] = []
    for v in variants:
        low = v.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(v)
        if len(deduped) >= 4:
            break

    _EXPANSION_CACHE[cache_key] = deduped
    if len(_EXPANSION_CACHE) > _EXPANSION_CACHE_MAX:
        _EXPANSION_CACHE.popitem(last=False)

    return list(deduped)


async def structure_page_text_llm(
    base_url: str,
    model: str,
    title: str,
    url: str,
    text: str,
    *,
    fast_mode: bool = True,
    include_cleaned_text: bool = True,
) -> str | None:
    """Structure captured page text (and optionally clean superfluous UI noise) using local LLM."""
    raw_text = (text or "").strip()
    if len(raw_text) > 3500:
        excerpt = f"{raw_text[:2700].rstrip()}\n...\n{raw_text[-700:].lstrip()}"
    else:
        excerpt = raw_text
    if not base_url or not model or len(excerpt) < 60:
        return None
    if include_cleaned_text:
        prompt = (
            f"Page : {title or url}\nURL : {url}\n\n"
            f"Texte extrait :\n{excerpt}\n\n"
            "Extrais l'essentiel dans la MÊME LANGUE que le texte source (conserve strictement la langue d'origine, "
            "ne traduis pas ; sans inventer d'information et sans bloc Markdown), au format strict :\n"
            "[Synthèse structurée]\n"
            "• Sujet / Titre : <1 phrase courte dans la langue d'origine sur le sujet principal et la thématique centrale>\n"
            "• Contexte global : <1 à 2 phrases dans la langue d'origine situant le domaine principal et la thématique globale>\n"
            "• Description : <1 à 2 phrases dans la langue d'origine résumant le contenu réel en lien avec le thème central>\n"
            "• Contexte & Mots-clés : <12 à 20 mots-clés et expressions riches dans la langue d'origine, en commençant "
            "OBLIGATOIREMENT par le contexte global et le domaine principal, suivis des thèmes, concepts, noms et outils clés>\n\n"
            "[Texte nettoyé]\n"
            "<restitue uniquement le texte utile et rédactionnel (titres principaux, descriptions, articles, README, explications) "
            "dans sa langue d'origine, en SUPPRIMANT IMPÉRATIVEMENT : likes, vues, compteurs, dates (ex. « Dec 22, 2026 », « il y a 1 j »), "
            "commentaires, listes de fichiers/dossiers de dépôt (.github, .cargo, Cargo.toml, etc.), messages de commits isolés, "
            "boutons (Fork, Star, Add file, Public) et menus d'interface>"
        )
    else:
        prompt = (
            f"Page : {title or url}\nURL : {url}\n\n"
            f"Texte extrait :\n{excerpt}\n\n"
            "Extrais l'essentiel dans la MÊME LANGUE que le texte source (conserve strictement la langue d'origine, "
            "ne traduis pas ; sans inventer d'information et sans bloc Markdown), au format strict :\n"
            "• Sujet / Titre : <1 phrase courte dans la langue d'origine sur le sujet principal et la thématique centrale>\n"
            "• Contexte global : <1 à 2 phrases dans la langue d'origine situant le domaine principal et la thématique globale>\n"
            "• Description : <1 à 2 phrases dans la langue d'origine résumant le contenu réel en lien avec le thème central>\n"
            "• Contexte & Mots-clés : <12 à 20 mots-clés et expressions riches dans la langue d'origine, en commençant "
            "OBLIGATOIREMENT par le contexte global et le domaine principal, suivis des thèmes, concepts, noms et outils clés>"
        )
    try:
        out = await chat_completion(
            base_url,
            [{"role": "user", "content": prompt}],
            model,
            temperature=0.1,
            max_tokens=900,
            timeout=45.0 if include_cleaned_text else 35.0,
            fast_mode=fast_mode,
        )
        clean = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", (out or "").strip()).strip()
        if clean.startswith("[Synthèse structurée]") and not include_cleaned_text:
            clean = clean[len("[Synthèse structurée]") :].lstrip()
        return clean or None
    except LMStudioError:
        return None
