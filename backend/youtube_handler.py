from __future__ import annotations

import html
import math
import re
from typing import Any

from youtube_transcript_api import YouTubeTranscriptApi


def _clean_snippet_text(text: str) -> str:
    unescaped = html.unescape(text or "")
    return re.sub(r"\s+", " ", unescaped).strip()


def fetch_and_chunk_transcript(
    video_id: str,
    *,
    chunk_seconds: int = 45,
    preferred_languages: tuple[str, ...] = ("fr", "en"),
) -> dict[str, Any] | None:
    """Fetch YouTube subtitles (fr -> en -> any available) and chunk into 45s blocks.

    Returns None when no transcript is available so the caller can fall back to frame capture.
    """
    if not video_id or not re.match(r"^[A-Za-z0-9_-]{6,20}$", video_id):
        return None

    try:
        ytt = YouTubeTranscriptApi()
        transcript_list = ytt.list(video_id)

        selected = None
        try:
            selected = transcript_list.find_transcript(list(preferred_languages))
        except Exception:
            for item in transcript_list:
                selected = item
                break

        if selected is None:
            return None

        fetched = selected.fetch()
        snippets = list(fetched)
        if not snippets:
            return None
    except Exception:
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

    for snip in snippets:
        text = _clean_snippet_text(getattr(snip, "text", ""))
        start = float(getattr(snip, "start", 0.0))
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
        "language": getattr(selected, "language_code", "unknown"),
        "is_generated": bool(getattr(selected, "is_generated", False)),
        "full_text": "\n".join(full_lines),
        "chunks": chunks,
    }
