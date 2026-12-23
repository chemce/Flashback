from __future__ import annotations

import html
import json
import logging
import math
import re
from typing import Any

import httpx
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

logger = logging.getLogger("flashback.youtube")

_LAST_TRANSCRIPT_STATUS: str = "unknown"
_LAST_TRANSCRIPT_ERROR: str | None = None


def get_last_transcript_status() -> str:
    """Return status from the most recent fetch_and_chunk_transcript call: ok | no_transcript | error | unknown."""
    return _LAST_TRANSCRIPT_STATUS


def get_last_transcript_error() -> str | None:
    """Return the last error message from fetch_and_chunk_transcript, if any."""
    return _LAST_TRANSCRIPT_ERROR


def reset_last_transcript_state() -> None:
    global _LAST_TRANSCRIPT_STATUS, _LAST_TRANSCRIPT_ERROR
    _LAST_TRANSCRIPT_STATUS = "unknown"
    _LAST_TRANSCRIPT_ERROR = None


def _clean_snippet_text(text: str) -> str:
    unescaped = html.unescape(text or "")
    return re.sub(r"\s+", " ", unescaped).strip()


def chunk_transcript_entries(
    entries: list[Any],
    video_id: str,
    *,
    chunk_seconds: int = 45,
    language: str = "unknown",
    is_generated: bool = False,
) -> dict[str, Any] | None:
    """Chunk transcript entries (objects or dicts with text/start) into timed blocks."""
    if not video_id or not entries:
        return None

    chunks: list[dict[str, Any]] = []
    full_lines: list[str] = []

    block_start: float | None = None
    block_texts: list[str] = []

    def _flush_block() -> None:
        nonlocal block_start, block_texts
        if block_start is None or not block_texts:
            block_start = None
            block_texts = []
            return
        start_sec = max(0, int(math.floor(block_start)))
        joined = " ".join(block_texts).strip()
        if joined:
            mins, secs = divmod(start_sec, 60)
            deep_link = f"https://www.youtube.com/watch?v={video_id}&t={start_sec}s"
            chunks.append(
                {
                    "chunk_text": joined,
                    "start_time": start_sec,
                    "deep_link": deep_link,
                }
            )
            full_lines.append(f"[{mins:02d}:{secs:02d}] {joined}")
        block_start = None
        block_texts = []

    for snip in entries:
        if isinstance(snip, dict):
            raw_text = snip.get("text", "")
            raw_start = snip.get("start", 0.0)
        else:
            raw_text = getattr(snip, "text", "")
            raw_start = getattr(snip, "start", 0.0)

        text = _clean_snippet_text(str(raw_text or ""))
        try:
            start = float(raw_start or 0.0)
        except (TypeError, ValueError):
            start = 0.0

        if not text:
            continue

        if block_start is None:
            block_start = start

        if (start - block_start) >= chunk_seconds and block_texts:
            _flush_block()
            block_start = start

        block_texts.append(text)

    _flush_block()

    if not chunks:
        return None

    return {
        "language": language or "unknown",
        "is_generated": bool(is_generated),
        "full_text": "\n".join(full_lines),
        "chunks": chunks,
    }


def _extract_json_array_after(text: str, marker: str) -> list[Any] | None:
    idx = text.find(marker)
    if idx == -1:
        return None
    start = text.find("[", idx + len(marker))
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, start)
        return obj if isinstance(obj, list) else None
    except Exception:
        return None


def _detect_youtube_original_lang(video_id: str) -> str | None:
    """Detect the video's original spoken language from YouTube audioTracks metadata."""
    try:
        resp = httpx.get(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"Accept-Language": "en-US,en;q=0.9"},
            timeout=6.0,
            follow_redirects=True,
        )
        if resp.status_code >= 400:
            return None
        page_html = resp.text
        cap_tracks = _extract_json_array_after(page_html, '"captionTracks":')
        aud_tracks = _extract_json_array_after(page_html, '"audioTracks":')
        if not cap_tracks or not aud_tracks:
            return None
        for aud in aud_tracks:
            if not isinstance(aud, dict):
                continue
            idxs = aud.get("captionTrackIndices")
            if isinstance(idxs, list) and idxs and isinstance(idxs[0], int):
                if 0 <= idxs[0] < len(cap_tracks):
                    lang = cap_tracks[idxs[0]].get("languageCode")
                    if isinstance(lang, str) and lang.strip():
                        return lang.strip().lower()
    except Exception:
        return None
    return None


def fetch_and_chunk_transcript(
    video_id: str,
    *,
    chunk_seconds: int = 45,
    preferred_languages: tuple[str, ...] = ("en", "fr", "ar"),
) -> dict[str, Any] | None:
    """Fetch YouTube subtitles preferring the video's original spoken language, and chunk into 45s blocks.

    Updates module status so callers can distinguish between genuinely absent subtitles
    ("no_transcript") and transient/blocked network errors ("error").
    """
    global _LAST_TRANSCRIPT_STATUS, _LAST_TRANSCRIPT_ERROR

    if not video_id or not re.match(r"^[A-Za-z0-9_-]{6,20}$", video_id):
        _LAST_TRANSCRIPT_STATUS = "no_transcript"
        _LAST_TRANSCRIPT_ERROR = None
        return None

    try:
        ytt = YouTubeTranscriptApi()
        transcript_list = ytt.list(video_id)
        all_tracks = list(transcript_list)

        selected = None
        generated_tracks = [t for t in all_tracks if getattr(t, "is_generated", False)]
        orig_lang: str | None = None
        if len(generated_tracks) == 1:
            orig_lang = (getattr(generated_tracks[0], "language_code", "") or "").lower().split("-")[0]
        elif len(generated_tracks) > 1:
            # Auto-dubbing creates many generated tracks sorted alphabetically; check audioTracks metadata
            detected = _detect_youtube_original_lang(video_id)
            if detected:
                orig_lang = detected.split("-")[0]

        if orig_lang:
            manual_orig = next(
                (
                    t
                    for t in all_tracks
                    if not getattr(t, "is_generated", False)
                    and (getattr(t, "language_code", "") or "").lower().split("-")[0] == orig_lang
                ),
                None,
            )
            gen_orig = next(
                (
                    t
                    for t in generated_tracks
                    if (getattr(t, "language_code", "") or "").lower().split("-")[0] == orig_lang
                ),
                None,
            )
            selected = manual_orig or gen_orig

        if selected is None:
            try:
                selected = transcript_list.find_transcript(list(preferred_languages))
            except Exception:
                if all_tracks:
                    selected = all_tracks[0]

        if selected is None:
            _LAST_TRANSCRIPT_STATUS = "no_transcript"
            _LAST_TRANSCRIPT_ERROR = None
            logger.info("YouTube %s: no transcript track available", video_id)
            return None

        fetched = selected.fetch()
        snippets = list(fetched)
        if not snippets:
            _LAST_TRANSCRIPT_STATUS = "no_transcript"
            _LAST_TRANSCRIPT_ERROR = None
            logger.info("YouTube %s: transcript track is empty", video_id)
            return None
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as exc:
        _LAST_TRANSCRIPT_STATUS = "no_transcript"
        _LAST_TRANSCRIPT_ERROR = str(exc)
        logger.info("YouTube %s: transcript unavailable (%s)", video_id, type(exc).__name__)
        return None
    except Exception as exc:
        _LAST_TRANSCRIPT_STATUS = "error"
        _LAST_TRANSCRIPT_ERROR = f"{type(exc).__name__}: {exc}"
        logger.warning("YouTube %s: transcript fetch failed: %s", video_id, _LAST_TRANSCRIPT_ERROR)
        return None

    result = chunk_transcript_entries(
        snippets,
        video_id,
        chunk_seconds=chunk_seconds,
        language=getattr(selected, "language_code", "unknown"),
        is_generated=bool(getattr(selected, "is_generated", False)),
    )
    if result is None:
        _LAST_TRANSCRIPT_STATUS = "no_transcript"
        _LAST_TRANSCRIPT_ERROR = None
        return None

    _LAST_TRANSCRIPT_STATUS = "ok"
    _LAST_TRANSCRIPT_ERROR = None
    return result
