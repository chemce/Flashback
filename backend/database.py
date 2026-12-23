from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from visual_search import (
    VISUAL_VEC_DIM,
    compute_visual_vector_from_bytes,
    compute_visual_vector_from_path,
)

import sys

def _default_runtime_dir() -> Path:
    if getattr(sys, "frozen", False):
        local = os.environ.get("LOCALAPPDATA") or str(Path.home())
        base = Path(local) / "Flashback"
        base.mkdir(parents=True, exist_ok=True)
        return base
    return Path(__file__).resolve().parent


BACKEND_DIR = _default_runtime_dir()
STORAGE_POINTER_FILE = BACKEND_DIR / "storage_path.txt"

DEFAULT_EXCLUDED_DOMAINS = [
    "1password.com",
    "bitwarden.com",
    "lastpass.com",
    "dashlane.com",
    "keepass.info",
    "accounts.google.com",
    "login.microsoftonline.com",
    "auth0.com",
    "okta.com",
    "paypal.com",
    "stripe.com",
    "wise.com",
    "revolut.com",
    "boursorama.com",
    "boursobank.com",
    "credit-agricole.fr",
    "bnpparibas.net",
    "societegenerale.fr",
    "labanquepostale.fr",
]


def get_default_storage_dir() -> Path:
    """Resolve default storage directory from env, pointer file, or Windows drive."""
    env_dir = os.environ.get("FLASHBACK_STORAGE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if STORAGE_POINTER_FILE.exists():
        saved = STORAGE_POINTER_FILE.read_text(encoding="utf-8").strip()
        if saved:
            return Path(saved).expanduser().resolve()

    if os.name == "nt" and os.path.exists("D:\\"):
        return Path("D:\\Flashback")

    return (Path.home() / "Flashback").resolve()


def persist_storage_pointer(storage_dir: Path) -> None:
    """Remember the active storage directory across backend restarts."""
    STORAGE_POINTER_FILE.write_text(str(storage_dir), encoding="utf-8")


class FlashbackConfig(BaseModel):
    storage_dir: str = Field(default_factory=lambda: str(get_default_storage_dir()))
    ai_backend: str = "auto"  # "auto" | "builtin" | "lmstudio"
    lmstudio_url: str = "http://localhost:1234"
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    chat_model: str = ""
    vlm_enabled: bool = False
    vlm_model: str = ""
    ocr_enabled: bool = True
    ocr_model: str = "windows-ocr"
    fast_ai_mode: bool = True
    ai_structuring_enabled: bool = False
    excluded_domains: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_DOMAINS))
    youtube_interval_seconds: int = Field(default=60, ge=3, le=300)
    retention_days: int = Field(default=90, ge=0, le=3650)
    capture_paused: bool = False

    @field_validator("ai_backend", mode="before")
    @classmethod
    def _normalize_ai_backend(cls, value: Any) -> str:
        val = str(value or "").strip().lower()
        return val if val in ("auto", "builtin", "lmstudio") else "auto"


def ensure_storage_dirs(storage_dir: Path) -> None:
    """Create storage directory layout: root, images/, text/, models/, engine/."""
    storage_dir.mkdir(parents=True, exist_ok=True)
    (storage_dir / "images").mkdir(parents=True, exist_ok=True)
    (storage_dir / "text").mkdir(parents=True, exist_ok=True)
    (storage_dir / "models").mkdir(parents=True, exist_ok=True)
    (storage_dir / "engine").mkdir(parents=True, exist_ok=True)


def load_config(storage_dir: Path | None = None) -> FlashbackConfig:
    """Load config.json from storage_dir, creating defaults if absent."""
    target_dir = storage_dir or get_default_storage_dir()
    ensure_storage_dirs(target_dir)
    config_file = target_dir / "config.json"

    if config_file.exists():
        try:
            raw = json.loads(config_file.read_text(encoding="utf-8"))
            raw.setdefault("storage_dir", str(target_dir))
            cfg = FlashbackConfig(**raw)
            cfg.storage_dir = str(target_dir)
            return cfg
        except Exception:
            pass

    cfg = FlashbackConfig(storage_dir=str(target_dir))
    save_config(cfg)
    return cfg


def save_config(cfg: FlashbackConfig) -> None:
    """Persist config.json inside the active storage directory."""
    target_dir = Path(cfg.storage_dir).expanduser().resolve()
    ensure_storage_dirs(target_dir)
    cfg.storage_dir = str(target_dir)
    cfg.lmstudio_url = cfg.lmstudio_url.rstrip("/")
    cfg.excluded_domains = sorted(
        {d.strip().lower() for d in cfg.excluded_domains if d and d.strip()}
    )
    config_file = target_dir / "config.json"
    config_file.write_text(
        json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    persist_storage_pointer(target_dir)


def canonicalize_url(url: str) -> str:
    """Normalize URL by stripping fragment while preserving query params."""
    try:
        parsed = urlparse(url)
        return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.params, parsed.query, ""))
    except Exception:
        return url


def extract_domain(url: str) -> str:
    """Extract lowercase hostname without www. prefix."""
    try:
        host = urlparse(url).hostname or ""
        host = host.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def get_social_feed_key(url: str) -> str | None:
    """Return a canonical key if URL is a social media news/home feed (not a specific post/video/profile)."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        for prefix in ("www.", "m.", "web.", "mobile.", "old."):
            if host.startswith(prefix):
                host = host[len(prefix) :]
                break
        path = re.sub(r"/+$", "", parsed.path or "/") or "/"
        query_lower = (parsed.query or "").lower()

        if host == "facebook.com":
            if path == "/watch" and ("v=" in query_lower):
                return None
            if path in {"/", "/home.php", "/watch", "/reels", "/friends", "/bookmarks", "/notifications"}:
                return f"{host}::{path}"
            return None

        if host == "instagram.com":
            if path in {"/", "/explore", "/reels"}:
                return f"{host}::{path}"
            return None

        if host in {"x.com", "twitter.com"}:
            if path in {"/", "/home", "/explore", "/following", "/notifications"}:
                return f"x.com::{path}"
            return None

        if host == "linkedin.com":
            if path in {"/", "/feed"}:
                return f"{host}::{path}"
            return None

        if host == "tiktok.com":
            if path in {"/", "/foryou", "/following", "/explore"}:
                return f"{host}::{path}"
            return None

        if host == "reddit.com":
            if path in {"/", "/best", "/hot", "/new", "/top", "/r/popular", "/r/all"}:
                return f"{host}::{path}"
            return None

        if host in {"threads.net", "threads.com"}:
            if path in {"/", "/for_you", "/following"}:
                return f"threads.net::{path}"
            return None
    except Exception:
        return None
    return None


def compute_content_hash(url: str, text: str) -> str:
    """Compute SHA-256 deduplication hash from canonical URL and text prefix."""
    normalized_text = re.sub(r"\s+", " ", text or "").strip()[:2500]
    payload = f"{canonicalize_url(url)}::{normalized_text}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()


def _split_long_block(block: str, max_chars: int, overlap: int, heading_prefix: str = "") -> list[str]:
    """Split an oversized block along natural sentence/word boundaries."""
    chunks: list[str] = []
    start = 0
    length = len(block)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = block[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind("\n"),
                window.rfind(" "),
            )
            if split_pos > max_chars // 3:
                end = start + split_pos + 1

        piece = block[start:end].strip()
        if piece:
            if heading_prefix and start > 0 and not piece.startswith(heading_prefix):
                piece = f"{heading_prefix}\n{piece}"
            chunks.append(piece)

        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Split text into structure-aware overlapping chunks respecting headings and paragraphs."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    blocks = [b.strip() for b in re.split(r"\n{2,}", cleaned) if b.strip()]
    if len(blocks) <= 1:
        return _split_long_block(cleaned, max_chars, overlap)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    active_heading = ""

    def _flush() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())
            current_parts = []
            current_len = 0

    for blk in blocks:
        is_heading = bool(re.match(r"^#{1,4}\s+\S", blk))
        if is_heading and len(blk) <= 180:
            if current_parts and current_len >= max_chars // 3:
                _flush()
            active_heading = blk

        if len(blk) > max_chars:
            _flush()
            heading_ctx = active_heading if (active_heading and not blk.startswith(active_heading)) else ""
            chunks.extend(_split_long_block(blk, max_chars, overlap, heading_prefix=heading_ctx))
            continue

        added_len = len(blk) + (2 if current_parts else 0)
        if current_parts and (current_len + added_len) > max_chars:
            tail_context = ""
            if overlap > 0:
                last_part = current_parts[-1]
                if len(last_part) <= overlap:
                    tail_context = last_part
            _flush()
            if active_heading and not blk.startswith(active_heading) and not tail_context.startswith(active_heading):
                current_parts.append(active_heading)
                current_len = len(active_heading)
            elif tail_context:
                current_parts.append(tail_context)
                current_len = len(tail_context)

        current_parts.append(blk)
        current_len += len(blk) + (2 if len(current_parts) > 1 else 0)

    _flush()
    return [c for c in chunks if c]


def build_chunk_embed_text(
    *,
    title: str = "",
    domain: str = "",
    created_at: str = "",
    chunk_text_val: str = "",
) -> str:
    """Prefix every chunk with lightweight metadata (title, domain, date) before embedding."""
    meta_parts: list[str] = []
    t = (title or "").strip()
    d = (domain or "").strip()
    dt = (created_at or "").strip()[:10]
    if t:
        meta_parts.append(t)
    if d and d.lower() not in t.lower():
        meta_parts.append(d)
    if dt:
        meta_parts.append(dt)
    header = " · ".join(meta_parts)
    body = (chunk_text_val or "").strip()
    if header and body:
        return f"[{header}]\n{body}"
    return body or header


_UI_NOISE_LINES = frozenset(
    {
        "suivi", "suivi(e)", "suivre", "s'abonner", "abonne", "abonné", "abonnement", "rejoindre",
        "en voir plus", "voir plus", "voir moins", "masquer la traduction", "voir la traduction",
        "voir l’original", "voir l'original", "notez cette traduction",
        "audio d'origine", "son original", "j'aime", "aime", "commenter", "partager",
        "envoyer", "enregistrer", "repondre", "répondre", "plus", "options", "plus pertinent",
        "en ligne", "indicateur de statut en ligne", "active now", "actif maintenant",
        "cette publication vous intéresse-t-elle ?", "elle m’intéresse", "elle m'intéresse",
        "elle ne m’intéresse pas", "elle ne m'intéresse pas",
        "créer une publication", "créer une story", "stories", "publications du fil", "reels",
        "invitations", "voir tout", "confirmer", "supprimer", "anniversaire", "anniversaires",
        "amis", "ami(e)s", "souvenirs", "enregistrements", "groupes", "marketplace", "fils", "meta ai",
        "follow", "following", "subscribe", "subscribed", "join", "see more", "show more", "show less",
        "see translation", "hide translation", "see original", "rate this translation",
        "original audio", "like", "comment", "share", "send", "save", "reply", "more",
        "sponsored", "sponsorise", "sponsorisé", "publicite", "publicité", "suggestions",
        "compte vérifié", "compte verifie", "verified account", "afficher plus",
        "lire la suite", "read more", "shared with public", "shared with: public",
        "laisser un commentaire", "écrire un commentaire", "ecrire un commentaire",
        "écrire un commentaire...", "écrire un commentaire…",
        "write a comment", "write a comment...", "write a comment…",
        "toutes les réactions :", "all reactions:",
        "name", "last commit message", "last commit date", "folders and files", "history",
        "public", "private", "add file", "latest commit", "go to file", "code", "issues",
        "pull requests", "actions", "projects", "security", "insights", "star", "fork", "watch",
    }
)


def clean_noise_text(raw_text: str) -> str:
    """Remove social UI counters and boilerplate labels immediately without AI."""
    if not raw_text:
        return ""
    cleaned_lines: list[str] = []
    prev_low = ""
    for raw_line in str(raw_text).splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        line = re.sub(
            r"(?:Compte vérifié\s*)?Les comptes avec un badge Vérifié[^.\n]*\.(?:\s*Il peut s[’']agir[^.\n]*\.)?",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        if not line:
            continue
        without_heading = re.sub(r"^#{1,4}\s+", "", line).strip()
        if not without_heading:
            continue
        if re.fullmatch(r"[·•….\-|—\s]+", without_heading):
            continue
        if re.fullmatch(r"[+]?\d+(?:[.,]\d+)?\s*[kKmMbB]?", without_heading):
            continue
        if re.fullmatch(
            r"\d+(?:[.,]\d+)?\s*[kKmMbB]?\s*(?:commentaires?|partages?|vues?|réactions?|comments?|shares?|views?|reactions?|likes?|commits?|stars?|forks?)",
            without_heading,
            flags=re.IGNORECASE,
        ):
            continue
        if re.fullmatch(r"(?:fork|star|watch)\s*\(\s*[\d.,]+\s*[kKmMbB]?\s*\)", without_heading, flags=re.IGNORECASE):
            continue
        if re.fullmatch(r"\d+\s+branch(?:es)?\s+\d+\s+tags?", without_heading, flags=re.IGNORECASE):
            continue
        if re.fullmatch(
            r"(?:[0-9a-f]{7,40}\s*[·•]\s*)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}",
            without_heading,
            flags=re.IGNORECASE,
        ):
            continue
        if re.fullmatch(
            r"(?:\d+(?:[.,]\d+)?\s*[kKmMbB]?\s*(?:vues?|views?)?\s*[·•]?\s*)?(?:il y a\s+\d+\s*(?:j|h|m|min|s|sem|mois|an|ans)\.?|\d+\s*(?:days?|hours?|minutes?|seconds?|weeks?|months?|years?)\s+ago)\s*[·•]?",
            without_heading,
            flags=re.IGNORECASE,
        ):
            continue
        if re.fullmatch(r"\d+\s*(?:j|h|m|min|s|sem|d|hr|hrs|w|mo|y)\s*[·•]*", without_heading, flags=re.IGNORECASE):
            continue
        low = without_heading.lower()
        if low in _UI_NOISE_LINES:
            continue
        if re.fullmatch(r"voir \d+ réponses?|view \d+ repl(?:y|ies)", low):
            continue
        if (
            low.startswith("commenter en tant que ")
            or low.startswith("quoi de neuf,")
            or low.startswith("c'est l'anniversaire de ")
            or low.startswith("c’est l’anniversaire de ")
        ):
            continue
        if low in (
            "suggestions partagé avec : public",
            "partagé avec : public",
            "partagé avec : groupe public",
        ):
            continue
        if low.endswith("· audio d'origine") or low.endswith("· original audio"):
            author_only = re.sub(
                r"\s*[·•-]\s*(audio d'origine|original audio)\s*$", "", without_heading, flags=re.IGNORECASE
            ).strip()
            if author_only and author_only.lower() != prev_low:
                prev_low = author_only.lower()
                cleaned_lines.append(author_only)
            continue
        if low == prev_low:
            continue
        prev_low = low
        cleaned_lines.append(line)
    return "\n\n".join(cleaned_lines).strip()


_STOPWORDS = frozenset(
    {
        # French
        "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "en",
        "dans", "sur", "sous", "pour", "par", "avec", "sans", "au", "aux",
        "ce", "cet", "cette", "ces", "qui", "que", "quoi", "dont", "est",
        "sont", "etre", "avoir", "ai", "as", "il", "elle", "ils", "elles",
        "nous", "vous", "je", "tu", "se", "sa", "son", "ses", "mon", "ma",
        "mes", "ton", "ta", "tes", "leur", "leurs", "ne", "pas", "plus",
        # English
        "the", "an", "of", "in", "on", "at", "to", "for", "by", "with",
        "from", "and", "or", "is", "are", "was", "were", "be", "been",
        "this", "that", "these", "those", "it", "its", "as", "not",
        # Arabic (normalized without diacritics/hamza)
        "في", "من", "الي", "على", "عن", "مع", "او", "و", "هذا", "هذه",
        "ذلك", "تلك", "التي", "الذي", "الذين", "ان", "ما", "لا", "لم", "لن",
        "قد", "هو", "هي", "هم", "كان", "كانت", "بين", "عند",
    }
)

_RAG_CONVERSATIONAL_WORDS = frozenset(
    {
        # French conversational / interrogative fillers
        "quel", "quels", "quelle", "quelles", "comment", "pourquoi", "quand",
        "combien", "ou", "moi", "trouve", "trouver", "montre", "montrer",
        "donne", "donner", "cherche", "chercher", "liste", "lister", "cite",
        "citer", "parle", "parlent", "parlait", "visite", "visites", "visitee",
        "visitees", "vu", "vue", "vus", "vues", "ouvert", "ouverts", "ouverte",
        "ouvertes", "regarde", "regardee", "site", "sites", "page", "pages",
        "lien", "liens", "article", "articles", "video", "videos", "image",
        "images", "photo", "photos", "capture", "captures", "historique",
        "memoire", "aujourd", "hui", "hier", "semaine", "mois", "dernier",
        "derniere", "derniers", "dernieres", "recent", "recente", "recents",
        # English
        "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
        "show", "find", "give", "list", "tell", "about", "visited", "opened",
        "watched", "saw", "seen", "site", "sites", "page", "pages", "link",
        "links", "video", "videos", "image", "images", "photo", "photos",
        "today", "yesterday", "week", "month", "last", "recent",
        # Arabic
        "كيف", "اين", "متى", "ماذا", "لماذا", "اي", "هل", "كم", "اريني",
        "ابحث", "اعطني", "موقع", "مواقع", "صفحه", "صفحات", "صوره", "صور",
        "فيديو", "زرت", "فتحت", "شاهدت", "اليوم", "امس",
    }
)


def extract_rag_search_query(question: str) -> str:
    """Extract focused search terms from a natural-language RAG question."""
    tokens = re.findall(r"[\w]{2,}", _fold_accents(question), flags=re.UNICODE)
    if not tokens:
        return (question or "").strip()
    filtered = [
        t
        for t in dict.fromkeys(tokens)
        if t not in _STOPWORDS and t not in _RAG_CONVERSATIONAL_WORDS
    ]
    if filtered:
        return " ".join(filtered[:8])
    non_stop = [t for t in dict.fromkeys(tokens) if t not in _STOPWORDS]
    return " ".join(non_stop[:8]) if non_stop else (question or "").strip()

_ARABIC_CHAR_MAP = {
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ة": "ه",
}


def _fold_accents(text: str) -> str:
    """Fold Latin accents and normalize Arabic letters while skipping combining marks."""
    out: list[str] = []
    for ch in text or "":
        if unicodedata.combining(ch) or ch == "\u0640":
            continue
        mapped = _ARABIC_CHAR_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            continue
        decomposed = unicodedata.normalize("NFKD", ch)
        base = ch
        for c in decomposed:
            if not unicodedata.combining(c):
                base = _ARABIC_CHAR_MAP.get(c, c)
                break
        out.append(base.lower())
    return "".join(out)


def _fold_with_index_map(text: str) -> tuple[str, list[int]]:
    """Return (folded_text, orig_char_indices) so snippets align accurately even with Arabic diacritics."""
    out: list[str] = []
    idx_map: list[int] = []
    for idx, ch in enumerate(text or ""):
        if unicodedata.combining(ch) or ch == "\u0640":
            continue
        mapped = _ARABIC_CHAR_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            idx_map.append(idx)
            continue
        decomposed = unicodedata.normalize("NFKD", ch)
        base = ch
        for c in decomposed:
            if not unicodedata.combining(c):
                base = _ARABIC_CHAR_MAP.get(c, c)
                break
        out.append(base.lower())
        idx_map.append(idx)
    return "".join(out), idx_map


def _extract_query_tokens(raw_query: str) -> list[str]:
    all_tokens = re.findall(r"[\w]{2,}", _fold_accents(raw_query), flags=re.UNICODE)
    if not all_tokens:
        all_tokens = re.findall(r"[\w]+", _fold_accents(raw_query), flags=re.UNICODE)
    unique = list(dict.fromkeys(all_tokens))
    significant = [t for t in unique if t not in _STOPWORDS]
    return (significant or unique)[:8]


def _is_arabic_token(tok: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in tok)


def _arabic_al_stem(tok: str) -> str:
    """Strip leading Arabic definite article 'ال' when at least 2 chars remain."""
    if len(tok) >= 4 and tok.startswith("ال"):
        return tok[2:]
    return tok


def _token_variants(tok: str) -> list[str]:
    """Return morphological variants (French -s/-x and Arabic 'ال' definite article)."""
    variants = [tok]
    if _is_arabic_token(tok):
        stem = _arabic_al_stem(tok)
        if stem != tok:
            variants.append(stem)
        elif len(tok) >= 2:
            variants.append(f"ال{tok}")
    elif len(tok) >= 4 and tok.endswith(("s", "x")):
        stem = tok[:-1]
        if len(stem) >= 3:
            variants.append(stem)
    return list(dict.fromkeys(variants))


def _token_inflection_pattern(tok: str) -> str:
    """Build a regex matching exact token, French -s/-x, or Arabic 'ال' inflections."""
    if _is_arabic_token(tok):
        stem = _arabic_al_stem(tok)
        return rf"(?<!\w)(?:ال)?{re.escape(stem)}(?!\w)"
    if len(tok) >= 4:
        stem = tok[:-1] if tok.endswith(("s", "x")) else tok
        if len(stem) >= 3:
            return rf"(?<!\w){re.escape(stem)}[sx]?(?!\w)"
    return rf"(?<!\w){re.escape(tok)}(?!\w)"


def _build_fts_queries(raw_query: str) -> tuple[str, str]:
    """Return (AND query, OR query) for SQLite FTS5."""
    unique_tokens = _extract_query_tokens(raw_query)
    if not unique_tokens:
        return "", ""
    and_parts: list[str] = []
    or_parts: list[str] = []
    for tok in unique_tokens:
        variants = _token_variants(tok)
        if len(variants) > 1:
            joined = " OR ".join(f'"{v}"*' for v in variants)
            and_parts.append(f"({joined})")
            or_parts.extend(f'"{v}"*' for v in variants)
        else:
            and_parts.append(f'"{tok}"*')
            or_parts.append(f'"{tok}"*')
    return " AND ".join(and_parts), " OR ".join(dict.fromkeys(or_parts))


def _build_flexible_phrase_pattern(folded_q: str) -> str:
    """Match folded phrase while allowing Arabic 'ال' prefix variation on each word."""
    words = [w for w in folded_q.split() if w]
    if not words:
        return ""
    if not any(_is_arabic_token(w) for w in words):
        return rf"(?<!\w){re.escape(folded_q)}(?!\w)"
    parts = [
        rf"(?:ال)?{re.escape(_arabic_al_stem(w))}" if _is_arabic_token(w) else re.escape(w)
        for w in words
    ]
    return rf"(?<!\w){r'\s+'.join(parts)}(?!\w)"


def _compute_lexical_match(
    query: str, title: str, domain: str, chunk_text: str
) -> tuple[bool, bool, float]:
    """Return (has_word_match, title_match, lexical_boost in [0, 0.30])."""
    folded_q = re.sub(r"\s+", " ", _fold_accents(query)).strip()
    tokens = _extract_query_tokens(query)
    if not folded_q or not tokens:
        return False, False, 0.0

    folded_title = _fold_accents(title)
    folded_domain = _fold_accents(domain)
    folded_body = _fold_accents(chunk_text)
    combined_meta = f"{folded_title} {folded_domain}"

    phrase_pat = _build_flexible_phrase_pattern(folded_q)
    phrase_in_title = bool(phrase_pat and re.search(phrase_pat, combined_meta))
    phrase_in_body = bool(phrase_pat and re.search(phrase_pat, folded_body))

    title_hits = 0
    total_hits = 0
    exact_hits = 0
    for tok in tokens:
        exact_pat = rf"(?<!\w){re.escape(tok)}(?!\w)"
        inflect_pat = _token_inflection_pattern(tok)
        exact_title = bool(re.search(exact_pat, combined_meta))
        exact_body = bool(re.search(exact_pat, folded_body))
        in_title = exact_title or bool(re.search(inflect_pat, combined_meta))
        in_body = exact_body or bool(re.search(inflect_pat, folded_body))
        if in_title:
            title_hits += 1
        if in_title or in_body:
            total_hits += 1
        if exact_title or exact_body:
            exact_hits += 1

    hit_ratio = total_hits / len(tokens)
    has_word_match = total_hits > 0
    title_match = phrase_in_title or title_hits > 0

    boost = 0.0
    if phrase_in_title:
        boost += 0.28
    elif phrase_in_body:
        boost += 0.18
    elif hit_ratio == 1.0:
        exact_bonus = 0.04 if exact_hits == len(tokens) else 0.0
        boost += 0.12 + exact_bonus + (0.10 if title_hits == len(tokens) else 0.0)
    elif hit_ratio > 0.0:
        boost += 0.08 * hit_ratio

    return has_word_match, title_match, min(0.30, boost)


def _fuzzy_match_tokens(
    query_tokens: list[str], title: str, domain: str, chunk_text: str
) -> tuple[float, list[str]]:
    """Compute fuzzy/typo match score in [0, 1] and list of matched document words."""
    if not query_tokens:
        return 0.0, []

    doc_folded = f"{_fold_accents(title)} {_fold_accents(domain)} {_fold_accents(chunk_text)}"
    doc_words = list(dict.fromkeys(re.findall(r"[\w]{2,}", doc_folded, flags=re.UNICODE)))
    if not doc_words:
        return 0.0, []

    doc_word_set = set(doc_words)
    scores: list[float] = []
    matched_words: list[str] = []

    for q_tok in query_tokens:
        if q_tok in doc_word_set:
            scores.append(1.0)
            matched_words.append(q_tok)
            continue

        if _is_arabic_token(q_tok):
            al_alt = next((v for v in _token_variants(q_tok) if v != q_tok and v in doc_word_set), None)
            if al_alt:
                scores.append(0.96)
                matched_words.append(al_alt)
                continue

        best_tok_score = 0.0
        best_word = ""
        q_len = len(q_tok)

        if q_len >= 4:
            for w in doc_words:
                w_len = len(w)
                if abs(w_len - q_len) > 2:
                    continue
                if w.startswith(q_tok) or q_tok.startswith(w):
                    cand_score = 0.88
                else:
                    ratio = SequenceMatcher(None, q_tok, w).ratio()
                    # Guard short words slightly tighter unless first letter matches
                    threshold = 0.78 if w[0] == q_tok[0] else 0.82
                    cand_score = (0.85 * ratio) if ratio >= threshold else 0.0

                if cand_score > best_tok_score:
                    best_tok_score = cand_score
                    best_word = w

        scores.append(best_tok_score)
        if best_tok_score > 0.0 and best_word:
            matched_words.append(best_word)

    hits = sum(1 for s in scores if s > 0.0)
    if hits == 0:
        return 0.0, []
    avg_score = sum(scores) / len(query_tokens)
    coverage = hits / len(query_tokens)
    return min(1.0, 0.55 * avg_score + 0.45 * coverage), list(dict.fromkeys(matched_words))


def _calibrate_cosine(sim: float) -> float:
    """Map typical dense-embedding cosine range [0.35, 0.85] onto [0.0, 1.0]."""
    if sim <= 0.35:
        return 0.0
    return min(1.0, (sim - 0.35) / 0.50)


def _build_centered_snippet(
    text: str, query: str, extra_terms: list[str] | None = None, max_len: int = 320
) -> str:
    """Center snippet around the first matched query or fuzzy/translated term."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if len(clean) <= max_len:
        return clean

    tokens = _extract_query_tokens(query)
    if extra_terms:
        tokens = list(dict.fromkeys([*tokens, *extra_terms]))

    match_pos = -1
    if tokens:
        folded_clean, idx_map = _fold_with_index_map(clean)
        folded_q = re.sub(r"\s+", " ", _fold_accents(query)).strip()
        folded_pos = -1
        if folded_q:
            m = re.search(rf"(?<!\w){re.escape(folded_q)}(?!\w)", folded_clean)
            if m:
                folded_pos = m.start()
        if folded_pos < 0:
            for tok in tokens:
                m = re.search(_token_inflection_pattern(tok), folded_clean)
                if m:
                    folded_pos = m.start()
                    break
        if folded_pos < 0:
            for tok in tokens:
                idx = folded_clean.find(tok)
                if idx >= 0:
                    folded_pos = idx
                    break
        if folded_pos >= 0 and folded_pos < len(idx_map):
            match_pos = idx_map[folded_pos]

    if match_pos < 0:
        return clean[:max_len].rstrip() + "…"

    start = max(0, match_pos - (max_len // 3))
    if start > 0:
        space_after = clean.find(" ", start)
        if 0 < space_after < match_pos:
            start = space_after + 1

    end = min(len(clean), start + max_len)
    if end < len(clean):
        space_before = clean.rfind(" ", start + max_len // 2, end)
        if space_before > start:
            end = space_before

    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


def _date_cutoff_epoch(date_filter: str) -> float | None:
    now = datetime.now(timezone.utc)
    if date_filter == "today":
        local_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return local_midnight.timestamp()
    if date_filter == "7d":
        return (now - timedelta(days=7)).timestamp()
    if date_filter == "30d":
        return (now - timedelta(days=30)).timestamp()
    return None


def _parse_date_bounds(date_from: str | None, date_to: str | None) -> tuple[float | None, float | None]:
    """Convert YYYY-MM-DD local dates into inclusive Unix epoch [start, end] bounds."""
    start_epoch: float | None = None
    end_epoch: float | None = None
    if date_from and date_from.strip():
        try:
            dt = datetime.strptime(date_from.strip()[:10], "%Y-%m-%d")
            start_epoch = dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        except ValueError:
            pass
    if date_to and date_to.strip():
        try:
            dt = datetime.strptime(date_to.strip()[:10], "%Y-%m-%d")
            end_epoch = dt.replace(hour=23, minute=59, second=59, microsecond=999999).timestamp()
        except ValueError:
            pass
    return start_epoch, end_epoch


def extract_site_filter_from_query(query: str) -> tuple[str, str]:
    """Extract `site:domain` directive from a search query, returning (clean_query, site_domain)."""
    site_domain = ""

    def _repl(match: re.Match[str]) -> str:
        nonlocal site_domain
        raw = match.group(1).strip().lower()
        if raw.startswith("www."):
            raw = raw[4:]
        if raw:
            site_domain = raw
        return " "

    cleaned = re.sub(r"\bsite:([^\s]+)", _repl, query or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, site_domain


def is_video_url(url: str) -> bool:
    """Detect video pages across YouTube, Facebook, Instagram, TikTok, Twitch, Vimeo, etc."""
    raw = (url or "").strip().lower()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
        dom = parsed.netloc.lower()
        clean_path = parsed.path.lower().split(";", 1)[0]
    except Exception:
        return False

    if "youtu.be" in dom and len(clean_path) > 1:
        return True
    if "youtube.com" in dom and ("/watch" in clean_path or "/shorts/" in clean_path or "/live/" in clean_path):
        return True
    if any(d in dom for d in ("vimeo.com", "twitch.tv", "dailymotion.com", "kick.com", "rumble.com")):
        return len(clean_path) > 1
    if "fb.watch" in dom:
        return True
    if "facebook.com" in dom:
        if any(seg in clean_path for seg in ("/reel/", "/reels/", "/watch", "/videos/", "/video.php")):
            return True
    if "instagram.com" in dom:
        if any(seg in clean_path for seg in ("/reel/", "/reels/", "/tv/")):
            return True
    if "vm.tiktok.com" in dom or "vt.tiktok.com" in dom:
        return True
    if "tiktok.com" in dom:
        if "/photo/" not in clean_path and (
            "/video/" in clean_path
            or "/live" in clean_path
            or clean_path in ("", "/", "/following", "/foryou", "/explore")
        ):
            return True
    if re.search(r"\.(mp4|webm|mov|m3u8)(\?|$)", raw):
        return True
    return False


def auto_classify_tags(
    source_type: str,
    url: str,
    domain: str,
    title: str,
    full_text: str,
    *,
    is_image_page: bool = False,
    is_video_page: bool = False,
) -> list[str]:
    """Assign lightweight semantic category tags without requiring an LLM call."""
    tags: list[str] = []
    low_url = (url or "").lower()
    low_dom = (domain or "").lower()
    low_meta = _fold_accents(f"{title} {domain} {full_text[:3500]}")

    is_video = (
        is_video_page
        or source_type in ("youtube_transcript", "youtube_frame", "video")
        or is_video_url(url)
    )
    if is_video:
        tags.append("Vidéo")

    if source_type == "pdf" or low_url.split("?")[0].endswith(".pdf"):
        tags.append("PDF")

    if not is_video and (
        is_image_page
        or ("[description visuelle]" in low_meta and source_type == "web")
        or any(d in low_dom for d in ("unsplash.com", "pexels.com", "pixabay.com", "pinterest.", "flickr.com"))
        or re.search(r"\.(jpe?g|png|webp|gif|avif)(\?|$)", low_url)
    ):
        tags.append("Image")

    if any(
        kw in low_meta
        for kw in (
            "github", "gitlab", "stackoverflow", "python", "fastapi", "javascript",
            "typescript", "docker", "kubernetes", "react", "sql", "uvicorn", "code ",
        )
    ):
        tags.append("Code & Dev")

    if any(
        kw in low_meta
        for kw in (
            "lm studio", "lmstudio", "llm", "embedding", "nomic", "qwen", "gemini",
            "openai", "huggingface", "ollama", "machine learning", "deep learning",
            "intelligence artificielle", "vlm", "rag ",
        )
    ):
        tags.append("IA & Data")

    if any(
        kw in low_meta
        for kw in (
            "amazon.", "fnac.com", "aliexpress", "ebay.", "cdiscount", "leboncoin",
            "ajouter au panier", "add to cart",
        )
    ):
        tags.append("Shopping")

    if any(
        kw in low_meta
        for kw in (
            "wikipedia", "actualite", "journal", "lemonde", "bbc", "reuters", "article", "substack",
        )
    ):
        tags.append("Lecture")

    if not tags:
        tags.append("Web")

    return list(dict.fromkeys(tags))[:4]


def _split_tags_str(tags_str: str | None) -> list[str]:
    if not tags_str:
        return []
    return [t.strip() for t in tags_str.split(",") if t.strip()]


class FlashbackDB:
    """Thread-safe SQLite + NumPy vector store for Flashback."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = Path(storage_dir).resolve()
        ensure_storage_dirs(self.storage_dir)
        self.db_path = self.storage_dir / "flashback.db"
        self.images_dir = self.storage_dir / "images"
        self.text_dir = self.storage_dir / "text"
        self._lock = threading.RLock()
        self._fts_enabled = False
        self._vec_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]] = {}
        self._conn = self._connect()
        self._init_schema()

    def _invalidate_vec_cache(self) -> None:
        self._vec_cache.clear()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except Exception:
                    pass
                self._conn.close()
                self._conn = None

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL,
                    url TEXT NOT NULL,
                    canonical_url TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    video_id TEXT,
                    timestamp_sec INTEGER,
                    content_hash TEXT NOT NULL,
                    text_path TEXT,
                    image_path TEXT,
                    full_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_epoch REAL NOT NULL,
                    vlm_status INTEGER NOT NULL DEFAULT 0,
                    ocr_status INTEGER NOT NULL DEFAULT 0,
                    visual_vec BLOB,
                    tags TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_captures_epoch ON captures(created_epoch DESC);
                CREATE INDEX IF NOT EXISTS idx_captures_hash ON captures(content_hash);
                CREATE INDEX IF NOT EXISTS idx_captures_video ON captures(video_id);
                CREATE INDEX IF NOT EXISTS idx_captures_type ON captures(source_type);

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    capture_id INTEGER NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    start_time INTEGER,
                    deep_link TEXT NOT NULL,
                    embedding BLOB,
                    embedding_model TEXT,
                    embedding_dim INTEGER,
                    pending_embedding INTEGER NOT NULL DEFAULT 1
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_capture ON chunks(capture_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_pending ON chunks(pending_embedding);
                CREATE INDEX IF NOT EXISTS idx_chunks_model_dim ON chunks(embedding_model, embedding_dim);
                """
            )
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        capture_id UNINDEXED,
                        title,
                        domain,
                        chunk_text,
                        tokenize='unicode61 remove_diacritics 2'
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            cols = {
                r["name"]
                for r in cur.execute("PRAGMA table_info(captures)").fetchall()
            }
            if "vlm_status" not in cols:
                cur.execute(
                    "ALTER TABLE captures ADD COLUMN vlm_status INTEGER NOT NULL DEFAULT 0"
                )
            if "ocr_status" not in cols:
                cur.execute(
                    "ALTER TABLE captures ADD COLUMN ocr_status INTEGER NOT NULL DEFAULT 0"
                )
            if "visual_vec" not in cols:
                cur.execute(
                    "ALTER TABLE captures ADD COLUMN visual_vec BLOB"
                )
            if "tags" not in cols:
                cur.execute(
                    "ALTER TABLE captures ADD COLUMN tags TEXT NOT NULL DEFAULT ''"
                )
            cur.execute(
                "UPDATE captures SET vlm_status = 1 WHERE vlm_status = 0 AND full_text LIKE '%[Description visuelle]%'"
            )
            cur.execute(
                "UPDATE captures SET ocr_status = 1 WHERE ocr_status = 0 AND full_text LIKE '%[Texte image (OCR)]%'"
            )
            untagged = cur.execute(
                "SELECT id, source_type, url, domain, title, full_text FROM captures WHERE tags = ''"
            ).fetchall()
            for r in untagged:
                inferred = auto_classify_tags(
                    r["source_type"], r["url"], r["domain"], r["title"], r["full_text"]
                )
                cur.execute(
                    "UPDATE captures SET tags = ? WHERE id = ?",
                    (",".join(inferred), int(r["id"])),
                )

            # Upgrade existing social/web video URLs & ensure videos are not mislabeled as Image
            existing_rows = cur.execute(
                "SELECT id, source_type, url, domain, title, full_text, tags FROM captures"
            ).fetchall()
            for r in existing_rows:
                row_id = int(r["id"])
                st = r["source_type"]
                row_tags = _split_tags_str(r["tags"])
                if st == "web" and is_video_url(r["url"]):
                    new_tags = [t for t in row_tags if t != "Image"]
                    if "Vidéo" not in new_tags:
                        new_tags.insert(0, "Vidéo")
                    cur.execute(
                        "UPDATE captures SET source_type = 'video', tags = ? WHERE id = ?",
                        (",".join(new_tags[:4]), row_id),
                    )
                elif st in ("youtube_transcript", "youtube_frame", "video") and (
                    "Image" in row_tags or "Vidéo" not in row_tags
                ):
                    new_tags = [t for t in row_tags if t != "Image"]
                    if "Vidéo" not in new_tags:
                        new_tags.insert(0, "Vidéo")
                    cur.execute(
                        "UPDATE captures SET tags = ? WHERE id = ?",
                        (",".join(new_tags[:4]), row_id),
                    )
            self._conn.commit()
        self.merge_youtube_frame_duplicates()
        self.merge_social_feed_duplicates()

    def save_thumbnail(self, capture_id: int, image_b64: str | None) -> str | None:
        """Decode base64 image, resize <=640px wide, save compressed JPEG and visual vector."""
        if not image_b64:
            return None
        try:
            payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
            raw_bytes = base64.b64decode(payload)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                max_width = 640
                if rgb.width > max_width:
                    new_height = max(1, int(rgb.height * (max_width / rgb.width)))
                    rgb = rgb.resize((max_width, new_height), Image.Resampling.LANCZOS)
                filename = f"cap_{capture_id}.jpg"
                out_path = self.images_dir / filename
                rgb.save(out_path, format="JPEG", quality=38, optimize=True)
            vis_vec = compute_visual_vector_from_bytes(raw_bytes)
            if vis_vec is not None:
                self._conn.execute(
                    "UPDATE captures SET visual_vec = ? WHERE id = ?",
                    (vis_vec.astype(np.float32).tobytes(), capture_id),
                )
            return filename
        except Exception:
            return None

    def save_text_file(self, filename: str, content: str) -> str:
        """Write extracted text content to text/<filename>."""
        out_path = self.text_dir / filename
        out_path.write_text(content or "", encoding="utf-8")
        return filename

    def find_recent_duplicate(
        self,
        content_hash: str,
        within_seconds: int = 1800,
        *,
        require_vlm_done: bool = False,
    ) -> int | None:
        cutoff = time.time() - within_seconds
        vlm_filter = "AND full_text LIKE '%[Description visuelle]%'" if require_vlm_done else ""
        with self._lock:
            row = self._conn.execute(
                f"SELECT id FROM captures WHERE content_hash = ? AND created_epoch >= ? {vlm_filter} ORDER BY id DESC LIMIT 1",
                (content_hash, cutoff),
            ).fetchone()
            return int(row["id"]) if row else None

    def get_captures_needing_structuring(self, limit: int = 500) -> list[dict[str, Any]]:
        """Return captures (>= 60 chars) that do not yet start with [Synthèse structurée]."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, source_type, url, domain, title, text_path, full_text, created_at
                FROM captures
                WHERE LENGTH(TRIM(full_text)) >= 60
                  AND LTRIM(full_text) NOT LIKE '[Synthèse structurée]%'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_structured_summary_to_capture(
        self,
        capture_id: int,
        structured_block: str,
        vec: np.ndarray | None,
        embedding_model: str | None,
        *,
        replace_with_cleaned: bool = False,
        cleaned_chunks: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Apply [Synthèse structurée] (and optional cleaned text) to an existing capture."""
        clean_block = (structured_block or "").strip()
        if not clean_block:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT url, domain, title, text_path, full_text FROM captures WHERE id = ?",
                (capture_id,),
            ).fetchone()
            if not row:
                return False

            existing_full = (row["full_text"] or "").strip()
            if existing_full.lstrip().startswith("[Synthèse structurée]"):
                return False

            if replace_with_cleaned:
                new_full_text = clean_block
            else:
                new_full_text = f"{clean_block}\n\n{existing_full}".strip() if existing_full else clean_block

            self._conn.execute(
                "UPDATE captures SET full_text = ? WHERE id = ?",
                (new_full_text, capture_id),
            )
            if row["text_path"]:
                self.save_text_file(row["text_path"], new_full_text)

            cur = self._conn.cursor()
            if replace_with_cleaned and cleaned_chunks:
                if self._fts_enabled:
                    cur.execute("DELETE FROM chunks_fts WHERE capture_id = ?", (capture_id,))
                cur.execute("DELETE FROM chunks WHERE capture_id = ?", (capture_id,))
                for idx, ch in enumerate(cleaned_chunks):
                    ch_vec = ch.get("embedding")
                    emb_blob = ch_vec.astype(np.float32).tobytes() if ch_vec is not None else None
                    emb_dim = int(ch_vec.shape[0]) if ch_vec is not None else None
                    emb_model_used = embedding_model if ch_vec is not None else None
                    pending = 0 if ch_vec is not None else 1
                    ch_text = str(ch.get("chunk_text") or "").strip()
                    if not ch_text:
                        continue
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            capture_id, chunk_index, chunk_text, start_time, deep_link,
                            embedding, embedding_model, embedding_dim, pending_embedding
                        ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                        """,
                        (
                            capture_id,
                            idx,
                            ch_text,
                            row["url"],
                            emb_blob,
                            emb_model_used,
                            emb_dim,
                            pending,
                        ),
                    )
                    chunk_id = int(cur.lastrowid)
                    if self._fts_enabled:
                        cur.execute(
                            "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                            (chunk_id, capture_id, row["title"] or "", row["domain"] or "", ch_text),
                        )
            else:
                self._conn.execute(
                    "UPDATE chunks SET chunk_index = chunk_index + 1 WHERE capture_id = ?",
                    (capture_id,),
                )
                emb_blob = vec.astype(np.float32).tobytes() if vec is not None else None
                emb_dim = int(vec.shape[0]) if vec is not None else None
                emb_model_used = embedding_model if vec is not None else None
                pending = 0 if vec is not None else 1
                cur.execute(
                    """
                    INSERT INTO chunks (
                        capture_id, chunk_index, chunk_text, start_time, deep_link,
                        embedding, embedding_model, embedding_dim, pending_embedding
                    ) VALUES (?, 0, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        capture_id,
                        clean_block,
                        row["url"],
                        emb_blob,
                        emb_model_used,
                        emb_dim,
                        pending,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                if self._fts_enabled:
                    cur.execute(
                        "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                        (chunk_id, capture_id, row["title"] or "", row["domain"] or "", clean_block),
                    )
            self._conn.commit()
            self._invalidate_vec_cache()
            return True

    def get_captures_needing_vlm(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, source_type, url, domain, title, image_path, text_path, full_text
                FROM captures
                WHERE source_type IN ('web', 'video')
                  AND image_path IS NOT NULL
                  AND vlm_status = 0
                  AND full_text NOT LIKE '%[Description visuelle]%'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_vlm_status(self, capture_id: int, status: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE captures SET vlm_status = ? WHERE id = ?",
                (status, capture_id),
            )
            self._conn.commit()

    def get_captures_needing_ocr(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, source_type, url, domain, title, image_path, text_path, full_text, created_at
                FROM captures
                WHERE image_path IS NOT NULL
                  AND ocr_status = 0
                  AND full_text NOT LIKE '%[Texte image (OCR)]%'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_ocr_status(self, capture_id: int, status: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE captures SET ocr_status = ? WHERE id = ?",
                (status, capture_id),
            )
            self._conn.commit()

    def add_ocr_text_to_capture(
        self,
        capture_id: int,
        ocr_text: str,
        vec: np.ndarray | None,
        embedding_model: str | None,
    ) -> bool:
        """Append extracted [Texte image (OCR)] to an existing capture and index it."""
        clean_ocr = (ocr_text or "").strip()
        if not clean_ocr:
            self.mark_ocr_status(capture_id, 1)
            return False
        ocr_block = (
            clean_ocr
            if "[Texte image (OCR)]" in clean_ocr
            else f"[Texte image (OCR)]\n{clean_ocr}"
        )
        with self._lock:
            row = self._conn.execute(
                "SELECT url, domain, title, text_path, full_text FROM captures WHERE id = ?",
                (capture_id,),
            ).fetchone()
            if not row:
                return False

            existing_full = (row["full_text"] or "").strip()
            if "[Texte image (OCR)]" in existing_full:
                self._conn.execute(
                    "UPDATE captures SET ocr_status = 1 WHERE id = ?",
                    (capture_id,),
                )
                self._conn.commit()
                return False

            new_full_text = f"{existing_full}\n\n{ocr_block}".strip() if existing_full else ocr_block
            self._conn.execute(
                "UPDATE captures SET full_text = ?, ocr_status = 1 WHERE id = ?",
                (new_full_text, capture_id),
            )
            if row["text_path"]:
                self.save_text_file(row["text_path"], new_full_text)

            max_idx_row = self._conn.execute(
                "SELECT COALESCE(MAX(chunk_index), -1) AS max_idx FROM chunks WHERE capture_id = ?",
                (capture_id,),
            ).fetchone()
            next_idx = int(max_idx_row["max_idx"]) + 1

            emb_blob = vec.astype(np.float32).tobytes() if vec is not None else None
            emb_dim = int(vec.shape[0]) if vec is not None else None
            emb_model_used = embedding_model if vec is not None else None
            pending = 0 if vec is not None else 1

            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO chunks (
                    capture_id, chunk_index, chunk_text, start_time, deep_link,
                    embedding, embedding_model, embedding_dim, pending_embedding
                ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    capture_id,
                    next_idx,
                    ocr_block,
                    row["url"],
                    emb_blob,
                    emb_model_used,
                    emb_dim,
                    pending,
                ),
            )
            chunk_id = int(cur.lastrowid)
            if self._fts_enabled:
                cur.execute(
                    "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                    (chunk_id, capture_id, row["title"] or "", row["domain"] or "", ocr_block),
                )
            self._conn.commit()
            self._invalidate_vec_cache()
            return True

    def ensure_visual_vectors(self, limit: int = 500) -> int:
        """Compute visual descriptors for existing thumbnails lacking visual_vec."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, image_path
                FROM captures
                WHERE image_path IS NOT NULL
                  AND visual_vec IS NULL
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            if not rows:
                return 0
            updated = 0
            cur = self._conn.cursor()
            for r in rows:
                img_path = self.images_dir / str(r["image_path"])
                vec = compute_visual_vector_from_path(img_path)
                if vec is not None:
                    cur.execute(
                        "UPDATE captures SET visual_vec = ? WHERE id = ?",
                        (vec.astype(np.float32).tobytes(), int(r["id"])),
                    )
                    updated += 1
            if updated:
                self._conn.commit()
            return updated

    def search_by_image(
        self,
        *,
        query_vec: np.ndarray | None,
        ocr_text: str = "",
        ocr_embedding: np.ndarray | None = None,
        embedding_model: str = "",
        date_filter: str = "all",
        type_filter: str = "all",
        domain_filter: str = "",
        tag_filter: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 30,
        min_visual_score: float = 0.22,
    ) -> dict[str, Any]:
        """Rank captures by visual thumbnail similarity fused with optional OCR text matching."""
        self.ensure_visual_vectors()

        where_clauses, filter_params = self._build_filter_sql(
            date_filter,
            type_filter,
            domain_filter=domain_filter,
            tag_filter=tag_filter,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql = ("AND " + " AND ".join(where_clauses)) if where_clauses else ""

        ocr_scores_by_cap: dict[int, float] = {}
        clean_ocr = (ocr_text or "").strip()
        if clean_ocr:
            txt_res = self.search_hybrid(
                query=clean_ocr[:220],
                query_vec=ocr_embedding,
                embedding_model=embedding_model,
                date_filter=date_filter,
                type_filter=type_filter,
                domain_filter=domain_filter,
                tag_filter=tag_filter,
                date_from=date_from,
                date_to=date_to,
                limit=max(30, limit * 2),
            )
            for item in txt_res.get("results") or []:
                cid = int(item["capture_id"])
                ocr_scores_by_cap[cid] = max(ocr_scores_by_cap.get(cid, 0.0), float(item.get("score") or 0.0))

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    cap.id AS capture_id,
                    cap.source_type,
                    cap.url,
                    cap.domain,
                    cap.title,
                    cap.video_id,
                    cap.timestamp_sec,
                    cap.text_path,
                    cap.image_path,
                    cap.full_text,
                    cap.created_at,
                    cap.created_epoch,
                    cap.vlm_status,
                    cap.tags,
                    cap.visual_vec
                FROM captures cap
                WHERE cap.visual_vec IS NOT NULL
                  {where_sql}
                ORDER BY cap.created_epoch DESC
                """,
                (*filter_params,),
            ).fetchall()

        q_norm = None
        if query_vec is not None:
            qn = query_vec.astype(np.float32)
            norm = float(np.linalg.norm(qn))
            if norm > 1e-8:
                q_norm = qn / norm

        scored: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            cap_id = int(r["capture_id"])
            vis_score = 0.0
            blob = r["visual_vec"]
            if q_norm is not None and blob:
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.shape[0] == q_norm.shape[0]:
                    raw_sim = float(np.dot(q_norm, vec))
                    vis_score = max(0.0, min(1.0, (raw_sim - 0.15) / 0.85))

            txt_score = ocr_scores_by_cap.get(cap_id, 0.0)
            if txt_score > 0.0:
                combined = min(1.0, 0.58 * vis_score + 0.42 * txt_score + (0.12 if vis_score > 0.65 else 0.0))
                match_type = "visual+ocr"
            else:
                combined = vis_score
                match_type = "visual"

            if combined < min_visual_score and txt_score == 0.0:
                continue

            snippet = re.sub(r"\s+", " ", r["full_text"] or "").strip()[:260]
            deep_link = r["url"]
            if r["source_type"] == "youtube_transcript" and r["video_id"]:
                deep_link = f"https://www.youtube.com/watch?v={r['video_id']}"
            scored.append(
                (
                    combined,
                    {
                        "capture_id": cap_id,
                        "source_type": r["source_type"],
                        "url": r["url"],
                        "deep_link": deep_link,
                        "domain": r["domain"],
                        "title": r["title"],
                        "video_id": r["video_id"],
                        "timestamp_sec": r["timestamp_sec"],
                        "text_path": r["text_path"],
                        "image_path": r["image_path"],
                        "snippet": snippet,
                        "created_at": r["created_at"],
                        "vlm_done": int(r["vlm_status"] or 0) == 1,
                        "tags": _split_tags_str(r["tags"]),
                        "score": round(float(combined), 4),
                        "match_type": match_type,
                    },
                )
            )

        scored.sort(key=lambda tup: tup[0], reverse=True)
        return {
            "results": [item for _, item in scored[:limit]],
            "semantic_used": q_norm is not None,
            "keyword_used": bool(ocr_scores_by_cap),
        }

    def dismiss_pending_vlm(self) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE captures SET vlm_status = 2 WHERE source_type IN ('web', 'video') AND vlm_status = 0"
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def add_visual_description_to_capture(
        self,
        capture_id: int,
        vlm_desc: str,
        vec: np.ndarray | None,
        embedding_model: str | None,
    ) -> None:
        clean_desc = (vlm_desc or "").strip()
        tag_text = (
            clean_desc
            if "[Description visuelle]" in clean_desc
            else f"[Description visuelle] {clean_desc}"
        )
        with self._lock:
            row = self._conn.execute(
                "SELECT source_type, url, domain, title, text_path, full_text, tags FROM captures WHERE id = ?",
                (capture_id,),
            ).fetchone()
            if not row:
                return

            new_full_text = (
                f"{row['full_text']}\n\n{tag_text}".strip()
                if (row["full_text"] or "").strip()
                else tag_text
            )
            existing_tags = _split_tags_str(row["tags"])
            is_video = (
                row["source_type"] in ("youtube_transcript", "youtube_frame", "video")
                or is_video_url(row["url"])
                or "Vidéo" in existing_tags
            )
            if is_video:
                existing_tags = [t for t in existing_tags if t != "Image"]
                if "Vidéo" not in existing_tags:
                    existing_tags.insert(0, "Vidéo")
                existing_tags = existing_tags[:4]
            elif "Image" not in existing_tags:
                existing_tags = list(dict.fromkeys([*existing_tags, "Image"]))[:4]
            self._conn.execute(
                "UPDATE captures SET full_text = ?, vlm_status = 1, tags = ? WHERE id = ?",
                (new_full_text, ",".join(existing_tags), capture_id),
            )
            if row["text_path"]:
                self.save_text_file(row["text_path"], new_full_text)

            max_idx_row = self._conn.execute(
                "SELECT COALESCE(MAX(chunk_index), -1) AS max_idx FROM chunks WHERE capture_id = ?",
                (capture_id,),
            ).fetchone()
            next_idx = int(max_idx_row["max_idx"]) + 1

            emb_blob = vec.astype(np.float32).tobytes() if vec is not None else None
            emb_dim = int(vec.shape[0]) if vec is not None else None
            emb_model_used = embedding_model if vec is not None else None
            pending = 0 if vec is not None else 1

            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO chunks (
                    capture_id, chunk_index, chunk_text, start_time, deep_link,
                    embedding, embedding_model, embedding_dim, pending_embedding
                ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    capture_id,
                    next_idx,
                    tag_text,
                    row["url"],
                    emb_blob,
                    emb_model_used,
                    emb_dim,
                    pending,
                ),
            )
            chunk_id = int(cur.lastrowid)
            if self._fts_enabled:
                cur.execute(
                    "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                    (chunk_id, capture_id, row["title"] or "", row["domain"] or "", tag_text),
                )
            self._conn.commit()
            self._invalidate_vec_cache()

    def append_youtube_chunk(
        self,
        *,
        video_id: str,
        title: str,
        chunk_text: str,
        start_time: int,
        deep_link: str,
        embedding: np.ndarray | None,
        embedding_model: str | None,
        image_b64: str | None = None,
        vlm_used: bool = False,
        source_type: str = "youtube_frame",
    ) -> dict[str, Any]:
        """Store a YouTube frame or live-caption segment inside a single card per video_id."""
        ts = max(0, int(start_time or 0))
        mins, secs = divmod(ts, 60)
        clean_chunk = (chunk_text or "").strip()
        if not clean_chunk:
            clean_chunk = f"Capture vidéo YouTube « {title} » à {mins:02d}:{secs:02d}."
        formatted_block = f"[{mins:02d}:{secs:02d}] {clean_chunk}"
        canonical_yt_url = f"https://www.youtube.com/watch?v={video_id}"

        with self._lock:
            existing = self._conn.execute(
                """
                SELECT id, source_type, url, domain, title, full_text, text_path, image_path, vlm_status
                FROM captures
                WHERE video_id = ? AND source_type IN ('youtube_frame', 'youtube_transcript')
                ORDER BY CASE WHEN source_type = 'youtube_transcript' THEN 0 ELSE 1 END, id ASC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()

            if existing is not None:
                cap_id = int(existing["id"])
                dup_chunk = self._conn.execute(
                    "SELECT id FROM chunks WHERE capture_id = ? AND chunk_text = ? LIMIT 1",
                    (cap_id, clean_chunk),
                ).fetchone()
                if dup_chunk is not None:
                    return {"capture_id": cap_id, "deduped": True, "chunk_ids": []}

                next_row = self._conn.execute(
                    "SELECT COALESCE(MAX(chunk_index), -1) + 1 AS next_idx FROM chunks WHERE capture_id = ?",
                    (cap_id,),
                ).fetchone()
                next_idx = int(next_row["next_idx"]) if next_row else 0

                emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
                emb_dim = int(embedding.shape[0]) if embedding is not None else None
                emb_model_used = embedding_model if embedding is not None else None
                pending = 0 if embedding is not None else 1

                cur = self._conn.cursor()
                cur.execute(
                    """
                    INSERT INTO chunks (
                        capture_id, chunk_index, chunk_text, start_time, deep_link,
                        embedding, embedding_model, embedding_dim, pending_embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cap_id,
                        next_idx,
                        clean_chunk,
                        ts,
                        deep_link,
                        emb_blob,
                        emb_model_used,
                        emb_dim,
                        pending,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                if self._fts_enabled:
                    cur.execute(
                        "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                        (
                            chunk_id,
                            cap_id,
                            existing["title"] or title or video_id,
                            existing["domain"] or "youtube.com",
                            clean_chunk,
                        ),
                    )

                prev_full = (existing["full_text"] or "").strip()
                new_full = f"{prev_full}\n\n{formatted_block}".strip() if prev_full else formatted_block
                text_filename = existing["text_path"] or f"cap_{cap_id}.txt"
                self.save_text_file(text_filename, new_full)

                image_filename = existing["image_path"]
                if not image_filename and image_b64:
                    image_filename = self.save_thumbnail(cap_id, image_b64)

                now_dt = datetime.now(timezone.utc)
                new_vlm_status = 1 if (vlm_used or int(existing["vlm_status"] or 0) == 1) else int(existing["vlm_status"] or 0)
                cur.execute(
                    """
                    UPDATE captures
                    SET full_text = ?, text_path = ?, image_path = ?,
                        created_at = ?, created_epoch = ?, vlm_status = ?
                    WHERE id = ?
                    """,
                    (
                        new_full,
                        text_filename,
                        image_filename,
                        now_dt.isoformat(),
                        now_dt.timestamp(),
                        new_vlm_status,
                        cap_id,
                    ),
                )
                self._conn.commit()
                self._invalidate_vec_cache()
                return {"capture_id": cap_id, "deduped": False, "chunk_ids": [chunk_id]}

        return self.insert_capture_with_chunks(
            source_type=source_type,
            url=canonical_yt_url,
            title=title or f"YouTube ({video_id})",
            full_text=formatted_block,
            chunks_data=[
                {
                    "chunk_text": clean_chunk,
                    "start_time": ts,
                    "deep_link": deep_link,
                    "embedding": embedding,
                }
            ],
            video_id=video_id,
            timestamp_sec=ts,
            content_hash=hashlib.sha256(f"yt_single::{video_id}".encode()).hexdigest(),
            image_b64=image_b64,
            embedding_model=embedding_model,
            vlm_status=1 if vlm_used else 0,
        )

    def merge_youtube_frame_duplicates(self) -> dict[str, int]:
        """Merge multiple YouTube captures sharing the same video_id into one card."""
        merged_videos = 0
        removed_captures = 0
        with self._lock:
            dup_vids = self._conn.execute(
                """
                SELECT video_id
                FROM captures
                WHERE video_id IS NOT NULL AND video_id != ''
                  AND source_type IN ('youtube_frame', 'youtube_transcript')
                GROUP BY video_id
                HAVING COUNT(*) > 1
                """
            ).fetchall()

            if not dup_vids:
                return {"merged_videos": 0, "removed_captures": 0}

            cur = self._conn.cursor()
            for vrow in dup_vids:
                vid = str(vrow["video_id"])
                rows = cur.execute(
                    """
                    SELECT id, source_type, url, domain, title, full_text, text_path, image_path,
                           created_at, created_epoch, vlm_status
                    FROM captures
                    WHERE video_id = ? AND source_type IN ('youtube_frame', 'youtube_transcript')
                    ORDER BY CASE WHEN source_type = 'youtube_transcript' THEN 0 ELSE 1 END, id ASC
                    """,
                    (vid,),
                ).fetchall()
                if len(rows) < 2:
                    continue

                primary = rows[0]
                primary_id = int(primary["id"])
                others = rows[1:]

                newest = max(rows, key=lambda r: float(r["created_epoch"] or 0.0))
                kept_image = primary["image_path"]
                if not kept_image:
                    for r in others:
                        if r["image_path"] and (self.images_dir / str(r["image_path"])).is_file():
                            kept_image = r["image_path"]
                            break

                existing_chunks = cur.execute(
                    "SELECT chunk_text, chunk_index FROM chunks WHERE capture_id = ?",
                    (primary_id,),
                ).fetchall()
                seen_texts = {str(c["chunk_text"]).strip() for c in existing_chunks}
                next_idx = max((int(c["chunk_index"]) for c in existing_chunks), default=-1) + 1

                extra_lines: list[str] = []
                any_vlm = int(primary["vlm_status"] or 0) == 1

                for r in others:
                    other_id = int(r["id"])
                    if int(r["vlm_status"] or 0) == 1:
                        any_vlm = True
                    other_chunks = cur.execute(
                        "SELECT id, chunk_text, start_time FROM chunks WHERE capture_id = ? ORDER BY start_time ASC, id ASC",
                        (other_id,),
                    ).fetchall()
                    for ch in other_chunks:
                        ch_id = int(ch["id"])
                        ch_text = str(ch["chunk_text"] or "").strip()
                        if ch_text and ch_text not in seen_texts:
                            seen_texts.add(ch_text)
                            cur.execute(
                                "UPDATE chunks SET capture_id = ?, chunk_index = ? WHERE id = ?",
                                (primary_id, next_idx, ch_id),
                            )
                            if self._fts_enabled:
                                cur.execute(
                                    "UPDATE chunks_fts SET capture_id = ? WHERE chunk_id = ?",
                                    (primary_id, ch_id),
                                )
                            next_idx += 1
                            st = int(ch["start_time"] or 0)
                            mins, secs = divmod(max(0, st), 60)
                            extra_lines.append(f"[{mins:02d}:{secs:02d}] {ch_text}")
                        else:
                            cur.execute("DELETE FROM chunks WHERE id = ?", (ch_id,))
                            if self._fts_enabled:
                                cur.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (ch_id,))

                    if r["text_path"] and r["text_path"] != primary["text_path"]:
                        tp = self.text_dir / str(r["text_path"])
                        if tp.is_file():
                            try:
                                tp.unlink()
                            except OSError:
                                pass
                    if r["image_path"] and r["image_path"] != kept_image:
                        ip = self.images_dir / str(r["image_path"])
                        if ip.is_file():
                            try:
                                ip.unlink()
                            except OSError:
                                pass
                    cur.execute("DELETE FROM captures WHERE id = ?", (other_id,))
                    removed_captures += 1

                base_full = (primary["full_text"] or "").strip()
                if extra_lines:
                    merged_full = f"{base_full}\n\n" + "\n\n".join(extra_lines) if base_full else "\n\n".join(extra_lines)
                else:
                    merged_full = base_full

                text_filename = primary["text_path"] or f"cap_{primary_id}.txt"
                self.save_text_file(text_filename, merged_full)
                canonical_yt_url = (
                    f"https://www.youtube.com/watch?v={vid}"
                    if primary["source_type"] == "youtube_frame"
                    else primary["url"]
                )
                cur.execute(
                    """
                    UPDATE captures
                    SET url = ?, canonical_url = ?, full_text = ?, text_path = ?, image_path = ?,
                        created_at = ?, created_epoch = ?, vlm_status = ?
                    WHERE id = ?
                    """,
                    (
                        canonical_yt_url,
                        canonicalize_url(canonical_yt_url),
                        merged_full,
                        text_filename,
                        kept_image,
                        newest["created_at"],
                        float(newest["created_epoch"] or 0.0),
                        1 if any_vlm else 0,
                        primary_id,
                    ),
                )
                merged_videos += 1

            self._conn.commit()
            if merged_videos > 0:
                self._invalidate_vec_cache()
        return {"merged_videos": merged_videos, "removed_captures": removed_captures}

    def merge_social_feed_duplicates(self) -> dict[str, int]:
        """Keep only the newest capture per social media feed URL while preserving clicked posts/videos."""
        removed_captures = 0
        merged_feeds = 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, url, text_path, image_path, created_epoch
                FROM captures
                WHERE source_type = 'web'
                ORDER BY created_epoch DESC, id DESC
                """
            ).fetchall()

            groups: dict[str, list[Any]] = {}
            for r in rows:
                fk = get_social_feed_key(str(r["url"] or ""))
                if fk:
                    groups.setdefault(fk, []).append(r)

            cur = self._conn.cursor()
            for fk, items in groups.items():
                if len(items) < 2:
                    continue
                kept = items[0]
                merged_feeds += 1
                for dup in items[1:]:
                    dup_id = int(dup["id"])
                    if self._fts_enabled:
                        cur.execute("DELETE FROM chunks_fts WHERE capture_id = ?", (dup_id,))
                    if dup["text_path"] and dup["text_path"] != kept["text_path"]:
                        (self.text_dir / str(dup["text_path"])).unlink(missing_ok=True)
                    if dup["image_path"] and dup["image_path"] != kept["image_path"]:
                        (self.images_dir / str(dup["image_path"])).unlink(missing_ok=True)
                    cur.execute("DELETE FROM captures WHERE id = ?", (dup_id,))
                    removed_captures += 1

            if removed_captures > 0:
                self._conn.commit()
                self._invalidate_vec_cache()

        return {"merged_feeds": merged_feeds, "removed_feed_captures": removed_captures}

    def merge_web_and_content_duplicates(self) -> dict[str, int]:
        """Deduplicate identical web/video/pdf captures by canonical_url and content_hash."""
        merged_groups = 0
        removed_captures = 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, source_type, url, canonical_url, content_hash, full_text,
                       text_path, image_path, created_at, created_epoch, vlm_status
                FROM captures
                WHERE source_type NOT IN ('youtube_frame', 'youtube_transcript')
                ORDER BY created_epoch DESC, id DESC
                """
            ).fetchall()

            groups_by_url: dict[str, list[Any]] = {}
            for r in rows:
                c_url = str(r["canonical_url"] or "").strip()
                if c_url:
                    groups_by_url.setdefault(c_url, []).append(r)

            cur = self._conn.cursor()
            deleted_ids: set[int] = set()

            def _dedup_group(items: list[Any]) -> None:
                nonlocal merged_groups, removed_captures
                active = [x for x in items if int(x["id"]) not in deleted_ids]
                if len(active) < 2:
                    return

                newest = max(active, key=lambda x: (float(x["created_epoch"] or 0.0), int(x["id"])))
                kept = max(
                    active,
                    key=lambda x: (
                        1 if (int(x["vlm_status"] or 0) == 1 or "[Description visuelle]" in (x["full_text"] or "")) else 0,
                        1 if (x["image_path"] and (self.images_dir / str(x["image_path"])).is_file()) else 0,
                        len(x["full_text"] or ""),
                        float(x["created_epoch"] or 0.0),
                        int(x["id"]),
                    ),
                )
                kept_id = int(kept["id"])
                kept_image = kept["image_path"]
                if not kept_image or not (self.images_dir / str(kept_image)).is_file():
                    for cand in active:
                        ip = cand["image_path"]
                        if ip and (self.images_dir / str(ip)).is_file():
                            kept_image = ip
                            break

                merged_groups += 1
                for dup in active:
                    dup_id = int(dup["id"])
                    if dup_id == kept_id:
                        continue
                    if self._fts_enabled:
                        cur.execute("DELETE FROM chunks_fts WHERE capture_id = ?", (dup_id,))
                    if dup["text_path"] and dup["text_path"] != kept["text_path"]:
                        (self.text_dir / str(dup["text_path"])).unlink(missing_ok=True)
                    if dup["image_path"] and dup["image_path"] != kept_image:
                        (self.images_dir / str(dup["image_path"])).unlink(missing_ok=True)
                    cur.execute("DELETE FROM captures WHERE id = ?", (dup_id,))
                    deleted_ids.add(dup_id)
                    removed_captures += 1

                cur.execute(
                    "UPDATE captures SET image_path = ?, created_at = ?, created_epoch = ? WHERE id = ?",
                    (
                        kept_image,
                        newest["created_at"],
                        float(newest["created_epoch"] or 0.0),
                        kept_id,
                    ),
                )

            for items in groups_by_url.values():
                if len(items) >= 2:
                    _dedup_group(items)

            # Second pass: exact content_hash duplicates across all remaining captures
            groups_by_hash: dict[str, list[Any]] = {}
            for r in rows:
                if int(r["id"]) in deleted_ids:
                    continue
                ch = str(r["content_hash"] or "").strip()
                if ch:
                    groups_by_hash.setdefault(ch, []).append(r)

            for items in groups_by_hash.values():
                if len(items) >= 2:
                    _dedup_group(items)

            if removed_captures > 0:
                self._conn.commit()
                self._invalidate_vec_cache()

        return {
            "merged_web_groups": merged_groups,
            "removed_web_captures": removed_captures,
        }

    def merge_all_duplicates(self) -> dict[str, int]:
        """Merge duplicates across YouTube videos, social feeds, and identical web/content captures."""
        yt_res = self.merge_youtube_frame_duplicates()
        feed_res = self.merge_social_feed_duplicates()
        web_res = self.merge_web_and_content_duplicates()
        total_removed = (
            yt_res["removed_captures"]
            + feed_res["removed_feed_captures"]
            + web_res["removed_web_captures"]
        )
        return {
            **yt_res,
            **feed_res,
            **web_res,
            "total_removed": total_removed,
        }

    def has_youtube_transcript(self, video_id: str) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM captures WHERE video_id = ? AND source_type = 'youtube_transcript' ORDER BY id DESC LIMIT 1",
                (video_id,),
            ).fetchone()
            return int(row["id"]) if row else None

    def insert_capture_with_chunks(
        self,
        *,
        source_type: str,
        url: str,
        title: str,
        full_text: str,
        chunks_data: list[dict[str, Any]],
        video_id: str | None = None,
        timestamp_sec: int | None = None,
        content_hash: str | None = None,
        image_b64: str | None = None,
        embedding_model: str | None = None,
        vlm_status: int = 0,
        ocr_status: int = 0,
        tags: list[str] | None = None,
        is_image_page: bool = False,
        is_video_page: bool = False,
    ) -> dict[str, Any]:
        """Insert a capture, write disk files, and store its chunks/embeddings."""
        now_dt = datetime.now(timezone.utc)
        created_at = now_dt.isoformat()
        created_epoch = now_dt.timestamp()
        c_url = canonicalize_url(url)
        domain = extract_domain(url)
        c_hash = content_hash or compute_content_hash(url, full_text)
        computed_tags = (
            tags
            if tags is not None
            else auto_classify_tags(
                source_type,
                url,
                domain,
                title or url,
                full_text,
                is_image_page=is_image_page,
                is_video_page=is_video_page,
            )
        )
        tags_csv = ",".join(computed_tags)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO captures (
                    source_type, url, canonical_url, domain, title,
                    video_id, timestamp_sec, content_hash, text_path, image_path,
                    full_text, created_at, created_epoch, vlm_status, ocr_status, tags
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_type,
                    url,
                    c_url,
                    domain,
                    title or url,
                    video_id,
                    timestamp_sec,
                    c_hash,
                    None,
                    None,
                    full_text,
                    created_at,
                    created_epoch,
                    vlm_status,
                    ocr_status,
                    tags_csv,
                ),
            )
            capture_id = int(cur.lastrowid)

            text_filename = self.save_text_file(f"cap_{capture_id}.txt", full_text)
            image_filename = self.save_thumbnail(capture_id, image_b64)

            cur.execute(
                "UPDATE captures SET text_path = ?, image_path = ? WHERE id = ?",
                (text_filename, image_filename, capture_id),
            )

            chunk_ids: list[int] = []
            for idx, item in enumerate(chunks_data):
                vec: np.ndarray | None = item.get("embedding")
                emb_blob = vec.astype(np.float32).tobytes() if vec is not None else None
                emb_dim = int(vec.shape[0]) if vec is not None else None
                emb_model_used = embedding_model if vec is not None else None
                pending = 0 if vec is not None else 1
                chunk_str = item["chunk_text"]
                start_t = item.get("start_time")
                deep_link = item.get("deep_link") or url

                cur.execute(
                    """
                    INSERT INTO chunks (
                        capture_id, chunk_index, chunk_text, start_time, deep_link,
                        embedding, embedding_model, embedding_dim, pending_embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        capture_id,
                        idx,
                        chunk_str,
                        start_t,
                        deep_link,
                        emb_blob,
                        emb_model_used,
                        emb_dim,
                        pending,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                chunk_ids.append(chunk_id)

                if self._fts_enabled:
                    cur.execute(
                        "INSERT INTO chunks_fts (chunk_id, capture_id, title, domain, chunk_text) VALUES (?, ?, ?, ?, ?)",
                        (chunk_id, capture_id, title or "", domain, chunk_str),
                    )

            self._conn.commit()
            self._invalidate_vec_cache()

        return {
            "capture_id": capture_id,
            "chunk_ids": chunk_ids,
            "text_path": text_filename,
            "image_path": image_filename,
        }

    def attach_thumbnail_if_missing(self, capture_id: int, image_b64: str | None) -> str | None:
        if not image_b64:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT image_path FROM captures WHERE id = ?", (capture_id,)
            ).fetchone()
            if not row or row["image_path"]:
                return row["image_path"] if row else None
            filename = self.save_thumbnail(capture_id, image_b64)
            if filename:
                self._conn.execute(
                    "UPDATE captures SET image_path = ? WHERE id = ?",
                    (filename, capture_id),
                )
                self._conn.commit()
            return filename

    def get_chunks_for_embedding(self, only_pending: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            where = "WHERE ch.pending_embedding = 1" if only_pending else ""
            rows = self._conn.execute(
                f"""
                SELECT
                    ch.id,
                    ch.capture_id,
                    ch.chunk_text,
                    cap.title,
                    cap.domain,
                    cap.created_at
                FROM chunks ch
                JOIN captures cap ON cap.id = ch.capture_id
                {where}
                ORDER BY ch.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_chunk_embeddings(
        self, updates: list[tuple[int, np.ndarray]], embedding_model: str
    ) -> None:
        if not updates:
            return
        with self._lock:
            cur = self._conn.cursor()
            for chunk_id, vec in updates:
                arr = vec.astype(np.float32)
                cur.execute(
                    """
                    UPDATE chunks
                    SET embedding = ?, embedding_model = ?, embedding_dim = ?, pending_embedding = 0
                    WHERE id = ?
                    """,
                    (arr.tobytes(), embedding_model, int(arr.shape[0]), chunk_id),
                )
            self._conn.commit()
            self._invalidate_vec_cache()

    def get_timeline(
        self,
        *,
        date_filter: str = "all",
        type_filter: str = "all",
        domain_filter: str = "",
        tag_filter: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        offset: int = 0,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        where_clauses, params = self._build_filter_sql(
            date_filter,
            type_filter,
            domain_filter=domain_filter,
            tag_filter=tag_filter,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    cap.id AS capture_id,
                    cap.source_type,
                    cap.url,
                    cap.domain,
                    cap.title,
                    cap.video_id,
                    cap.timestamp_sec,
                    cap.text_path,
                    cap.image_path,
                    cap.full_text,
                    cap.created_at,
                    cap.created_epoch,
                    cap.vlm_status,
                    cap.tags,
                    (SELECT COUNT(*) FROM chunks ch WHERE ch.capture_id = cap.id) AS chunk_count,
                    (SELECT COUNT(*) FROM chunks ch WHERE ch.capture_id = cap.id AND ch.pending_embedding = 1) AS pending_chunks
                FROM captures cap
                {where_sql}
                ORDER BY cap.created_epoch DESC, cap.id DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()

        results = []
        for r in rows:
            snippet = re.sub(r"\s+", " ", r["full_text"]).strip()[:260]
            deep_link = r["url"]
            if r["source_type"] == "youtube_transcript" and r["video_id"]:
                deep_link = f"https://www.youtube.com/watch?v={r['video_id']}"
            results.append(
                {
                    "capture_id": r["capture_id"],
                    "source_type": r["source_type"],
                    "url": r["url"],
                    "deep_link": deep_link,
                    "domain": r["domain"],
                    "title": r["title"],
                    "video_id": r["video_id"],
                    "timestamp_sec": r["timestamp_sec"],
                    "text_path": r["text_path"],
                    "image_path": r["image_path"],
                    "snippet": snippet,
                    "created_at": r["created_at"],
                    "chunk_count": r["chunk_count"],
                    "pending_chunks": r["pending_chunks"],
                    "vlm_done": r["vlm_status"] == 1 or "[Description visuelle]" in (r["full_text"] or ""),
                    "tags": _split_tags_str(r["tags"]),
                    "score": None,
                }
            )
        return results

    def _build_filter_sql(
        self,
        date_filter: str,
        type_filter: str,
        *,
        domain_filter: str = "",
        tag_filter: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> tuple[list[str], list[Any]]:
        where_clauses: list[str] = []
        params: list[Any] = []

        start_ep, end_ep = _parse_date_bounds(date_from, date_to)
        if start_ep is not None or end_ep is not None:
            if start_ep is not None:
                where_clauses.append("cap.created_epoch >= ?")
                params.append(start_ep)
            if end_ep is not None:
                where_clauses.append("cap.created_epoch <= ?")
                params.append(end_ep)
        else:
            cutoff = _date_cutoff_epoch(date_filter)
            if cutoff is not None:
                where_clauses.append("cap.created_epoch >= ?")
                params.append(cutoff)

        if type_filter == "web":
            where_clauses.append("cap.source_type = 'web'")
        elif type_filter == "video":
            where_clauses.append(
                "(cap.source_type IN ('youtube_transcript', 'youtube_frame', 'video') OR (',' || cap.tags || ',') LIKE '%,Vidéo,%')"
            )
        elif type_filter == "youtube":
            where_clauses.append("cap.source_type IN ('youtube_transcript', 'youtube_frame')")
        elif type_filter == "pdf":
            where_clauses.append("cap.source_type = 'pdf'")

        dom = (domain_filter or "").strip().lower()
        if dom.startswith("www."):
            dom = dom[4:]
        if dom and dom != "all":
            where_clauses.append("(LOWER(cap.domain) = ? OR LOWER(cap.domain) LIKE ?)")
            params.extend([dom, f"%.{dom}"])

        tag = (tag_filter or "").strip()
        if tag and tag != "all":
            where_clauses.append("(',' || cap.tags || ',') LIKE ?")
            params.append(f"%,{tag},%")

        return where_clauses, params

    def get_timeline_histogram(
        self,
        *,
        days: int = 30,
        type_filter: str = "all",
        domain_filter: str = "",
        tag_filter: str = "all",
    ) -> dict[str, Any]:
        """Return per-day capture counts for the interactive Timebar scrubber."""
        where_clauses, params = self._build_filter_sql(
            "all",
            type_filter,
            domain_filter=domain_filter,
            tag_filter=tag_filter,
        )
        today_dt = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start_dt = today_dt - timedelta(days=max(1, days - 1))
        where_clauses.append("cap.created_epoch >= ?")
        params.append(start_dt.timestamp())
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        with self._lock:
            rows = self._conn.execute(
                f"SELECT cap.created_epoch FROM captures cap {where_sql}",
                (*params,),
            ).fetchall()

        counts_by_day: dict[str, int] = {}
        for i in range(days):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            counts_by_day[d] = 0

        for r in rows:
            day_str = datetime.fromtimestamp(float(r["created_epoch"])).strftime("%Y-%m-%d")
            if day_str in counts_by_day:
                counts_by_day[day_str] += 1

        days_list = [
            {
                "date": d,
                "label": f"{d[8:10]}/{d[5:7]}",
                "count": c,
            }
            for d, c in counts_by_day.items()
        ]
        return {
            "days": days_list,
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": today_dt.strftime("%Y-%m-%d"),
            "total_in_range": sum(counts_by_day.values()),
        }

    def detect_db_languages(self) -> list[str]:
        """Detect major script-based languages present in stored captures."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT title, SUBSTR(full_text, 1, 400) AS sample FROM captures ORDER BY id DESC LIMIT 250"
            ).fetchall()
        combined = " ".join(f"{r['title']} {r['sample']}" for r in rows)
        langs: list[str] = []
        if re.search(r"[\u0600-\u06FF]", combined):
            langs.append("arabe")
        if re.search(r"[a-zA-ZÀ-ÿ]", combined):
            langs.extend(["français", "anglais"])
        if re.search(r"[\u0400-\u04FF]", combined):
            langs.append("russe")
        if re.search(r"[\u4E00-\u9FFF]", combined):
            langs.append("chinois")
        return list(dict.fromkeys(langs))

    def _get_normalized_vectors(
        self, embedding_model: str, q_dim: int
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]] | None:
        """Return cached (chunk_ids, mat_unit, meta_rows) for (embedding_model, q_dim)."""
        cache_key = (embedding_model, q_dim)
        cached = self._vec_cache.get(cache_key)
        if cached is not None:
            return cached

        rows = self._conn.execute(
            """
            SELECT
                ch.id AS chunk_id,
                ch.capture_id,
                ch.chunk_text,
                ch.start_time,
                ch.deep_link,
                ch.embedding,
                cap.source_type,
                cap.url,
                cap.domain,
                cap.title,
                cap.video_id,
                cap.timestamp_sec,
                cap.text_path,
                cap.image_path,
                cap.created_at,
                cap.created_epoch,
                cap.vlm_status,
                cap.tags
            FROM chunks ch
            JOIN captures cap ON cap.id = ch.capture_id
            WHERE ch.embedding IS NOT NULL
              AND ch.embedding_model = ?
              AND ch.embedding_dim = ?
            ORDER BY ch.id ASC
            """,
            (embedding_model, q_dim),
        ).fetchall()
        if not rows:
            return None

        cids = np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        mat_unit = mat / norms
        meta_rows = []
        for r in rows:
            d = dict(r)
            d.pop("embedding", None)
            meta_rows.append(d)

        entry = (cids, mat_unit, meta_rows)
        self._vec_cache[cache_key] = entry
        return entry

    def _score_single_query(
        self,
        *,
        query: str,
        query_vec: np.ndarray | None,
        embedding_model: str,
        where_sql: str,
        filter_params: list[Any],
        weight_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Score matching chunks for a single query variant (semantic + FTS5 + fuzzy)."""
        semantic_scores: dict[int, float] = {}
        chunk_rows_cache: dict[int, dict[str, Any]] = {}
        semantic_used = False

        with self._lock:
            if query_vec is not None and query_vec.size > 0:
                q = query_vec.astype(np.float32)
                q_norm_val = float(np.linalg.norm(q))
                if q_norm_val > 0.0:
                    q_unit = q / q_norm_val
                    q_dim = int(q_unit.shape[0])
                    cached_vecs = self._get_normalized_vectors(embedding_model, q_dim)

                    if cached_vecs is not None:
                        cids_all, mat_unit_all, meta_all = cached_vecs
                        if where_sql:
                            allowed_rows = self._conn.execute(
                                f"""
                                SELECT ch.id
                                FROM chunks ch
                                JOIN captures cap ON cap.id = ch.capture_id
                                WHERE ch.embedding IS NOT NULL
                                  AND ch.embedding_model = ?
                                  AND ch.embedding_dim = ?
                                  {where_sql}
                                """,
                                (embedding_model, q_dim, *filter_params),
                            ).fetchall()
                            allowed_set = {int(r[0]) for r in allowed_rows}
                            active_indices = [
                                i for i, cid in enumerate(cids_all.tolist()) if cid in allowed_set
                            ]
                            if active_indices:
                                semantic_used = True
                                sims = mat_unit_all[active_indices] @ q_unit
                                for idx, sim in zip(active_indices, sims):
                                    row_meta = meta_all[idx]
                                    cid = int(row_meta["chunk_id"])
                                    semantic_scores[cid] = float(max(0.0, sim))
                                    chunk_rows_cache[cid] = row_meta
                        else:
                            semantic_used = True
                            sims = mat_unit_all @ q_unit
                            for row_meta, sim in zip(meta_all, sims):
                                cid = int(row_meta["chunk_id"])
                                semantic_scores[cid] = float(max(0.0, sim))
                                chunk_rows_cache[cid] = row_meta

            keyword_scores: dict[int, float] = {}
            keyword_used = False
            fts_and_hits = 0
            fts_and, fts_or = _build_fts_queries(query)

            if self._fts_enabled and fts_and:
                kw_rows = []
                for idx_pass, fts_expr in enumerate((fts_and, fts_or)):
                    if not fts_expr:
                        continue
                    try:
                        kw_rows = self._conn.execute(
                            f"""
                            SELECT
                                ch.id AS chunk_id,
                                ch.capture_id,
                                ch.chunk_text,
                                ch.start_time,
                                ch.deep_link,
                                cap.source_type,
                                cap.url,
                                cap.domain,
                                cap.title,
                                cap.video_id,
                                cap.timestamp_sec,
                                cap.text_path,
                                cap.image_path,
                                cap.created_at,
                                cap.created_epoch,
                                cap.vlm_status,
                                cap.tags,
                                bm25(chunks_fts, 0.0, 0.0, 8.0, 3.0, 1.0) AS rank_score
                            FROM chunks_fts
                            JOIN chunks ch ON ch.id = chunks_fts.chunk_id
                            JOIN captures cap ON cap.id = ch.capture_id
                            WHERE chunks_fts MATCH ?
                            {where_sql}
                            ORDER BY rank_score ASC
                            LIMIT 120
                            """,
                            (fts_expr, *filter_params),
                        ).fetchall()
                        if kw_rows:
                            if idx_pass == 0:
                                fts_and_hits = len(kw_rows)
                            break
                    except sqlite3.OperationalError:
                        kw_rows = []
                        break

                if kw_rows:
                    keyword_used = True
                    max_bm25 = max(abs(float(r["rank_score"])) for r in kw_rows) or 1.0
                    for idx, r in enumerate(kw_rows):
                        cid = int(r["chunk_id"])
                        bm25_rel = abs(float(r["rank_score"])) / max_bm25
                        rank_decay = 1.0 - (idx / max(1, len(kw_rows))) * 0.45
                        keyword_scores[cid] = min(
                            1.0, max(0.35, 0.55 * bm25_rel + 0.45 * rank_decay)
                        )
                        chunk_rows_cache.setdefault(cid, dict(r))

            # Fuzzy & accent/Arabic-normalized scan when exact AND did not find strong hits
            query_tokens = _extract_query_tokens(query)
            fuzzy_scores: dict[int, float] = {}
            fuzzy_terms_by_cid: dict[int, list[str]] = {}

            if query_tokens and fts_and_hits < 3:
                scan_rows = self._conn.execute(
                    f"""
                    SELECT
                        ch.id AS chunk_id,
                        ch.capture_id,
                        ch.chunk_text,
                        ch.start_time,
                        ch.deep_link,
                        cap.source_type,
                        cap.url,
                        cap.domain,
                        cap.title,
                        cap.video_id,
                        cap.timestamp_sec,
                        cap.text_path,
                        cap.image_path,
                        cap.created_at,
                        cap.created_epoch,
                        cap.vlm_status,
                        cap.tags
                    FROM chunks ch
                    JOIN captures cap ON cap.id = ch.capture_id
                    WHERE 1=1
                    {where_sql}
                    ORDER BY cap.created_epoch DESC, ch.id DESC
                    LIMIT 2000
                    """,
                    (*filter_params,),
                ).fetchall()

                for r in scan_rows:
                    cid = int(r["chunk_id"])
                    f_score, m_words = _fuzzy_match_tokens(
                        query_tokens, r["title"] or "", r["domain"] or "", r["chunk_text"] or ""
                    )
                    if f_score >= 0.45 and m_words:
                        fuzzy_scores[cid] = f_score
                        fuzzy_terms_by_cid[cid] = m_words
                        chunk_rows_cache.setdefault(cid, dict(r))
                        keyword_used = True
            elif query_tokens and chunk_rows_cache:
                for cid, r in chunk_rows_cache.items():
                    f_score, m_words = _fuzzy_match_tokens(
                        query_tokens, r.get("title") or "", r.get("domain") or "", r.get("chunk_text") or ""
                    )
                    if f_score >= 0.45 and m_words:
                        fuzzy_scores[cid] = f_score
                        fuzzy_terms_by_cid[cid] = m_words

        all_chunk_ids = (
            set(semantic_scores.keys()) | set(keyword_scores.keys()) | set(fuzzy_scores.keys())
        )
        is_short_keyword_query = len(query_tokens) <= 2
        max_raw_sem = max(semantic_scores.values(), default=0.0)
        now_epoch = time.time()
        scored_map: dict[int, dict[str, Any]] = {}

        for cid in all_chunk_ids:
            row = chunk_rows_cache[cid]
            raw_sem = semantic_scores.get(cid, 0.0)
            sem_cal = _calibrate_cosine(raw_sem)
            kw = keyword_scores.get(cid, 0.0)
            fuz = fuzzy_scores.get(cid, 0.0)

            has_word_match, _title_match, exact_boost = _compute_lexical_match(
                query, row["title"] or "", row["domain"] or "", row["chunk_text"] or ""
            )

            effective_kw = max(kw, fuz * 0.92)
            has_lexical_hit = effective_kw > 0.0 or has_word_match
            if has_word_match and effective_kw == 0.0:
                effective_kw = 0.72

            is_fuzzy_only = fuz > 0.0 and not has_word_match and kw == 0.0

            if semantic_used and not has_lexical_hit:
                if keyword_used:
                    if raw_sem < 0.50 or raw_sem < (max_raw_sem - 0.15):
                        continue
                else:
                    if raw_sem < 0.46 or raw_sem < (max_raw_sem - 0.18):
                        continue

            if semantic_used:
                if has_lexical_hit:
                    kw_weight = 0.50 if is_short_keyword_query else 0.30
                    sem_weight = 1.0 - kw_weight
                    boost = exact_boost if not is_fuzzy_only else (0.12 * fuz)
                    combined = min(1.0, (sem_weight * sem_cal) + (kw_weight * effective_kw) + boost)
                    match_type = "fuzzy" if is_fuzzy_only else "hybrid"
                else:
                    scale = 0.72 if keyword_used else 1.0
                    combined = min(1.0, sem_cal * scale)
                    match_type = "semantic"
            else:
                if not has_lexical_hit:
                    continue
                boost = exact_boost if not is_fuzzy_only else (0.15 * fuz)
                combined = min(1.0, (0.74 * effective_kw) + boost)
                match_type = "fuzzy" if is_fuzzy_only else "keyword"

            age_days = max(0.0, (now_epoch - float(row.get("created_epoch") or now_epoch)) / 86400.0)
            recency_bonus = 0.04 * math.exp(-age_days / 21.0)
            combined_with_recency = min(1.0, combined + recency_bonus) if combined > 0.0 else 0.0
            final_score = round(float(combined_with_recency * weight_factor), 4)
            highlight_terms = list(
                dict.fromkeys([*query_tokens, *fuzzy_terms_by_cid.get(cid, [])])
            )
            scored_map[cid] = {
                "score": final_score,
                "match_type": match_type,
                "matched_query": query,
                "highlight_terms": highlight_terms,
                "row": row,
            }

        return {
            "scored_map": scored_map,
            "semantic_used": semantic_used,
            "keyword_used": keyword_used,
        }

    def search_hybrid(
        self,
        *,
        query: str,
        query_vec: np.ndarray | None,
        embedding_model: str,
        date_filter: str = "all",
        type_filter: str = "all",
        domain_filter: str = "",
        tag_filter: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 30,
        extra_queries: list[tuple[str, np.ndarray | None]] | None = None,
    ) -> dict[str, Any]:
        """Hybrid vector cosine + SQLite FTS5 + fuzzy typo & cross-lingual search."""
        clean_query, inline_site = extract_site_filter_from_query(query)
        effective_domain = domain_filter or inline_site
        if not clean_query:
            return {
                "results": self.get_timeline(
                    date_filter=date_filter,
                    type_filter=type_filter,
                    domain_filter=effective_domain,
                    tag_filter=tag_filter,
                    date_from=date_from,
                    date_to=date_to,
                    limit=limit,
                ),
                "semantic_used": False,
                "keyword_used": False,
            }

        where_clauses, filter_params = self._build_filter_sql(
            date_filter,
            type_filter,
            domain_filter=effective_domain,
            tag_filter=tag_filter,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql = ("AND " + " AND ".join(where_clauses)) if where_clauses else ""

        primary = self._score_single_query(
            query=clean_query,
            query_vec=query_vec,
            embedding_model=embedding_model,
            where_sql=where_sql,
            filter_params=filter_params,
            weight_factor=1.0,
        )

        merged: dict[int, dict[str, Any]] = dict(primary["scored_map"])
        semantic_used = primary["semantic_used"]
        keyword_used = primary["keyword_used"]

        for alt_query, alt_vec in extra_queries or []:
            alt_clean = (alt_query or "").strip()
            if not alt_clean or alt_clean.lower() == query.lower():
                continue
            alt_res = self._score_single_query(
                query=alt_clean,
                query_vec=alt_vec,
                embedding_model=embedding_model,
                where_sql=where_sql,
                filter_params=filter_params,
                weight_factor=0.95,
            )
            semantic_used = semantic_used or alt_res["semantic_used"]
            keyword_used = keyword_used or alt_res["keyword_used"]
            for cid, entry in alt_res["scored_map"].items():
                existing = merged.get(cid)
                if existing is None or entry["score"] > existing["score"]:
                    merged[cid] = entry
                    if entry["match_type"] in ("hybrid", "keyword", "fuzzy"):
                        entry["match_type"] = "cross_lingual" if entry["matched_query"] != query else entry["match_type"]

        ordered = sorted(
            merged.values(),
            key=lambda e: (e["score"], float(e["row"].get("created_epoch") or 0.0)),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        seen_captures: dict[int, int] = {}
        seen_moments: set[tuple[int, int | None]] = set()

        for entry in ordered:
            row = entry["row"]
            cap_id = int(row["capture_id"])
            src_type = row["source_type"]
            start_time = row["start_time"] if src_type == "youtube_transcript" else row["timestamp_sec"]

            if src_type == "youtube_transcript":
                moment_key = (cap_id, start_time)
                if moment_key in seen_moments or seen_captures.get(cap_id, 0) >= 3:
                    continue
                seen_moments.add(moment_key)
                seen_captures[cap_id] = seen_captures.get(cap_id, 0) + 1
            else:
                if seen_captures.get(cap_id, 0) >= 1:
                    continue
                seen_captures[cap_id] = 1

            snippet = _build_centered_snippet(
                row["chunk_text"],
                entry["matched_query"],
                extra_terms=entry["highlight_terms"],
                max_len=320,
            )
            results.append(
                {
                    "capture_id": cap_id,
                    "chunk_id": row["chunk_id"],
                    "source_type": src_type,
                    "url": row["url"],
                    "deep_link": row["deep_link"],
                    "domain": row["domain"],
                    "title": row["title"],
                    "video_id": row["video_id"],
                    "timestamp_sec": start_time,
                    "text_path": row["text_path"],
                    "image_path": row["image_path"],
                    "snippet": snippet,
                    "chunk_text": row["chunk_text"],
                    "created_at": row["created_at"],
                    "vlm_done": row["vlm_status"] == 1,
                    "tags": _split_tags_str(row["tags"]),
                    "score": entry["score"],
                    "match_type": entry["match_type"],
                    "highlight_terms": entry["highlight_terms"],
                }
            )
            if len(results) >= limit:
                break

        return {
            "results": results,
            "semantic_used": semantic_used,
            "keyword_used": keyword_used,
        }

    def get_capture_text(self, capture_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, url, domain, source_type, created_at, full_text, image_path, vlm_status, tags FROM captures WHERE id = ?",
                (capture_id,),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["tags"] = _split_tags_str(data.get("tags"))
            return data

    def get_export_items(
        self,
        *,
        date_filter: str = "all",
        type_filter: str = "all",
        domain_filter: str = "",
        tag_filter: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        where_clauses, params = self._build_filter_sql(
            date_filter,
            type_filter,
            domain_filter=domain_filter,
            tag_filter=tag_filter,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, source_type, url, domain, title, tags, created_at, full_text
                FROM captures cap
                {where_sql}
                ORDER BY created_epoch DESC, id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
        return [
            {
                "capture_id": r["id"],
                "source_type": r["source_type"],
                "url": r["url"],
                "domain": r["domain"],
                "title": r["title"],
                "tags": _split_tags_str(r["tags"]),
                "created_at": r["created_at"],
                "full_text": r["full_text"],
            }
            for r in rows
        ]

    def get_capture_context_for_rag(
        self,
        capture_id: int,
        primary_chunk_text: str,
        *,
        query: str = "",
        max_chars: int = 500,
    ) -> str:
        """Return topic-focused primary excerpt plus any VLM visual description for concise RAG."""
        pieces: list[str] = []
        seen: set[str] = set()

        def _add_piece(txt: str) -> None:
            clean = (txt or "").strip()
            if not clean or clean in seen:
                return
            seen.add(clean)
            pieces.append(clean)

        focused_primary = (
            _build_centered_snippet(primary_chunk_text, query, max_len=max_chars)
            if query
            else (primary_chunk_text or "").strip()
        )
        _add_piece(focused_primary)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chunk_text FROM chunks
                WHERE capture_id = ?
                  AND chunk_text LIKE '%[Description visuelle]%'
                ORDER BY chunk_index ASC
                LIMIT 1
                """,
                (capture_id,),
            ).fetchall()
        for r in rows:
            _add_piece(r["chunk_text"])

        combined = "\n".join(pieces)
        if len(combined) > max_chars:
            return combined[:max_chars].rstrip() + "…"
        return combined

    def reset_all(self) -> dict[str, int]:
        """Erase all captures, chunks, FTS entries, thumbnails, and text files while preserving config.json."""
        with self._lock:
            deleted_captures = int(
                self._conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
            )
            if self._fts_enabled:
                self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM captures")
            try:
                self._conn.execute(
                    "DELETE FROM sqlite_sequence WHERE name IN ('captures', 'chunks')"
                )
            except sqlite3.OperationalError:
                pass
            self._conn.commit()
            self._invalidate_vec_cache()
            try:
                self._conn.execute("VACUUM")
            except sqlite3.OperationalError:
                pass

        removed_files = 0
        for folder in (self.images_dir, self.text_dir):
            if folder.exists():
                for item in folder.iterdir():
                    if item.is_file():
                        item.unlink(missing_ok=True)
                        removed_files += 1

        return {"deleted_captures": deleted_captures, "removed_files": removed_files}

    def delete_capture(self, capture_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT text_path, image_path FROM captures WHERE id = ?",
                (capture_id,),
            ).fetchone()
            if not row:
                return False

            if self._fts_enabled:
                self._conn.execute(
                    "DELETE FROM chunks_fts WHERE capture_id = ?", (capture_id,)
                )
            self._conn.execute("DELETE FROM captures WHERE id = ?", (capture_id,))
            self._conn.commit()
            self._invalidate_vec_cache()

        if row["text_path"]:
            (self.text_dir / row["text_path"]).unlink(missing_ok=True)
        if row["image_path"]:
            (self.images_dir / row["image_path"]).unlink(missing_ok=True)
        return True

    def purge_expired(self, retention_days: int) -> int:
        if retention_days <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).timestamp()
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text_path, image_path FROM captures WHERE created_epoch < ?",
                (cutoff,),
            ).fetchall()
            if not rows:
                return 0
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            if self._fts_enabled:
                self._conn.execute(
                    f"DELETE FROM chunks_fts WHERE capture_id IN ({placeholders})", ids
                )
            self._conn.execute(
                f"DELETE FROM captures WHERE id IN ({placeholders})", ids
            )
            self._conn.commit()
            self._invalidate_vec_cache()

        for r in rows:
            if r["text_path"]:
                (self.text_dir / r["text_path"]).unlink(missing_ok=True)
            if r["image_path"]:
                (self.images_dir / r["image_path"]).unlink(missing_ok=True)
        return len(rows)

    def get_stats(self, active_embedding_model: str) -> dict[str, Any]:
        with self._lock:
            total_captures = int(
                self._conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
            )
            total_chunks = int(
                self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            pending_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE pending_embedding = 1"
                ).fetchone()[0]
            )
            model_rows = self._conn.execute(
                """
                SELECT embedding_model, COUNT(*) AS cnt
                FROM chunks
                WHERE embedding IS NOT NULL AND embedding_model IS NOT NULL
                GROUP BY embedding_model
                """
            ).fetchall()
            stored_models = {r["embedding_model"]: int(r["cnt"]) for r in model_rows}
            mismatched_count = sum(
                cnt for m, cnt in stored_models.items() if m != active_embedding_model
            )
            vlm_pending_count = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) FROM captures
                    WHERE source_type IN ('web', 'video')
                      AND image_path IS NOT NULL
                      AND vlm_status = 0
                      AND full_text NOT LIKE '%[Description visuelle]%'
                    """
                ).fetchone()[0]
            )
            ocr_pending_count = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) FROM captures
                    WHERE image_path IS NOT NULL
                      AND ocr_status = 0
                      AND full_text NOT LIKE '%[Texte image (OCR)]%'
                    """
                ).fetchone()[0]
            )
            src_rows = self._conn.execute(
                "SELECT source_type, COUNT(*) AS cnt FROM captures GROUP BY source_type"
            ).fetchall()
            raw_src = {r["source_type"]: int(r["cnt"]) for r in src_rows}
            source_counts = {
                "web": raw_src.get("web", 0),
                "youtube": raw_src.get("youtube_transcript", 0) + raw_src.get("youtube_frame", 0),
                "video": raw_src.get("video", 0),
                "pdf": raw_src.get("pdf", 0),
            }
            dom_rows = self._conn.execute(
                """
                SELECT domain, COUNT(*) AS cnt
                FROM captures
                WHERE domain != ''
                GROUP BY domain
                ORDER BY cnt DESC, domain ASC
                LIMIT 15
                """
            ).fetchall()
            top_domains = [{"domain": r["domain"], "count": int(r["cnt"])} for r in dom_rows]

            tag_rows = self._conn.execute(
                "SELECT tags FROM captures WHERE tags != ''"
            ).fetchall()
            tag_counts: dict[str, int] = {}
            for tr in tag_rows:
                for t in _split_tags_str(tr["tags"]):
                    tag_counts[t] = tag_counts.get(t, 0) + 1
            sorted_tags = dict(
                sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)
            )

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        img_bytes = sum(f.stat().st_size for f in self.images_dir.glob("*") if f.is_file())
        txt_bytes = sum(f.stat().st_size for f in self.text_dir.glob("*") if f.is_file())

        return {
            "total_captures": total_captures,
            "total_chunks": total_chunks,
            "pending_count": pending_count,
            "mismatched_count": mismatched_count,
            "vlm_pending_count": vlm_pending_count,
            "ocr_pending_count": ocr_pending_count,
            "stored_models": stored_models,
            "source_counts": source_counts,
            "top_domains": top_domains,
            "tag_counts": sorted_tags,
            "db_size_bytes": db_size,
            "images_bytes": img_bytes,
            "text_bytes": txt_bytes,
            "storage_bytes": db_size + img_bytes + txt_bytes,
        }


def migrate_storage_directory(old_dir: Path, new_dir: Path) -> None:
    """Copy flashback.db, images/, and text/ from old_dir to new_dir when changing STORAGE_DIR."""
    old_dir = old_dir.resolve()
    new_dir = new_dir.resolve()
    if old_dir == new_dir:
        return

    ensure_storage_dirs(new_dir)
    old_db = old_dir / "flashback.db"
    new_db = new_dir / "flashback.db"

    if old_db.exists() and not new_db.exists():
        src_conn = sqlite3.connect(str(old_db))
        dst_conn = sqlite3.connect(str(new_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

    for sub in ("images", "text", "models", "engine"):
        src_sub = old_dir / sub
        dst_sub = new_dir / sub
        if src_sub.exists():
            shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)


def rerank_and_deduplicate_rag_sources(
    candidates: list[dict[str, Any]],
    query: str,
    *,
    max_sources: int = 4,
) -> list[dict[str, Any]]:
    """Rerank hybrid candidates by passage-level evidence and deduplicate near-identical sources."""
    if not candidates:
        return []

    q_tokens = _extract_query_tokens(query)
    q_norm = _fold_accents(query)

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for item in candidates:
        base_score = float(item.get("score") or 0.0)
        title = item.get("title") or ""
        chunk = item.get("chunk_text") or item.get("snippet") or ""
        hay_norm = _fold_accents(f"{title} {chunk}")

        if q_tokens:
            hits = sum(1 for tok in q_tokens if tok in hay_norm)
            coverage = hits / len(q_tokens)
            if q_norm and len(q_norm) >= 4 and q_norm in hay_norm:
                phrase_bonus = 1.0
            elif len(q_tokens) >= 2 and hits >= 2:
                phrase_bonus = 0.55
            else:
                phrase_bonus = 0.0
            vlm_bonus = (
                1.0
                if ("[Description visuelle]" in chunk or item.get("vlm_done")) and hits > 0
                else 0.0
            )
            rerank_score = (
                (0.60 * base_score)
                + (0.25 * coverage)
                + (0.10 * phrase_bonus)
                + (0.05 * vlm_bonus)
            )
        else:
            rerank_score = base_score

        enriched = dict(item)
        enriched["rerank_score"] = round(float(rerank_score), 4)
        scored.append((rerank_score, str(item.get("created_at") or ""), enriched))

    scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)

    selected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_token_sets: list[set[str]] = []

    for _score, _created, item in scored:
        canon = canonicalize_url(item.get("deep_link") or item.get("url") or "")
        if canon and canon in seen_urls:
            continue

        txt_norm = _fold_accents(item.get("chunk_text") or item.get("snippet") or "")
        tok_set = {w for w in txt_norm.split() if len(w) >= 3}
        is_near_dup = False
        if tok_set:
            for prev_set in seen_token_sets:
                union_len = len(tok_set | prev_set)
                if union_len > 0 and (len(tok_set & prev_set) / union_len) >= 0.80:
                    is_near_dup = True
                    break
        if is_near_dup:
            continue

        if canon:
            seen_urls.add(canon)
        if tok_set:
            seen_token_sets.append(tok_set)
        selected.append(item)
        if len(selected) >= max_sources:
            break

    return selected
