from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import database
import main
from lmstudio_client import LMStudioError


def _make_sample_jpeg_b64(width: int = 1280, height: int = 720, color: tuple[int, int, int] = (37, 99, 235)) -> str:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage = tmp_path / "flashback_data"
    monkeypatch.setattr(database, "STORAGE_POINTER_FILE", tmp_path / "storage_path.txt")
    monkeypatch.setenv("FLASHBACK_STORAGE_DIR", str(storage))
    with TestClient(main.app) as test_client:
        yield test_client, storage
    if main._state is not None:
        main._state.db.close()
        main._state = None


def test_capture_resilience_offline_and_dedup(client):
    test_client, storage = client
    img_b64 = _make_sample_jpeg_b64(1280, 720)

    with (
        patch("main.get_embeddings", side_effect=LMStudioError("LM Studio offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/article-ia",
                "title": "Architecture RAG locale",
                "text": "Un guide complet sur les bases vectorielles SQLite et NumPy en local.",
                "image_base64": img_b64,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "stored_pending"
        assert data["pending_embedding"] is True
        cap_id = data["capture_id"]

        # Verify files on disk and JPEG resize <= 640px
        jpg_path = storage / "images" / f"cap_{cap_id}.jpg"
        txt_path = storage / "text" / f"cap_{cap_id}.txt"
        assert jpg_path.is_file()
        assert txt_path.is_file()
        with Image.open(jpg_path) as saved_img:
            assert saved_img.width == 640

        # Duplicate within window should not create a new row
        dup_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/article-ia",
                "title": "Architecture RAG locale",
                "text": "Un guide complet sur les bases vectorielles SQLite et NumPy en local.",
                "image_base64": img_b64,
            },
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["status"] == "duplicate"

        # Keyword search fallback works even while LM Studio is offline
        search_resp = test_client.post(
            "/api/search",
            json={"query": "vectorielles SQLite", "date_filter": "all", "type_filter": "all"},
        )
        assert search_resp.status_code == 200
        s_data = search_resp.json()
        assert s_data["semantic_used"] is False
        assert s_data["keyword_used"] is True
        assert len(s_data["results"]) == 1
        assert s_data["results"][0]["capture_id"] == cap_id


def test_dimension_agnostic_search_and_reindex(client):
    test_client, _storage = client

    async def fake_embed_v1(_url, texts, _model, batch_size=16):
        return [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

    async def fake_embed_v2(_url, texts, _model, batch_size=16):
        return [np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

    # Capture with 4-dim model
    with patch("main.get_embeddings", side_effect=fake_embed_v1):
        r1 = test_client.post(
            "/api/capture",
            json={
                "url": "https://docs.python.org/3/",
                "title": "Python Documentation",
                "text": "Python 3.14 documentation officielle et tutoriels asyncio.",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "stored"

    # Switch active embedding model to an 8-dim model
    s_resp = test_client.post(
        "/api/settings",
        json={"embedding_model": "Qwen3-Embedding-0.6B"},
    )
    assert s_resp.status_code == 200
    assert s_resp.json()["stats"]["mismatched_count"] >= 1

    # Capture new page with 8-dim model and search with 8-dim query vector
    with (
        patch("main.get_embeddings", side_effect=fake_embed_v2),
        patch("main.get_single_embedding", return_value=np.array([0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)),
    ):
        r2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://fastapi.tiangolo.com/",
                "title": "FastAPI Docs",
                "text": "FastAPI framework moderne et rapide pour construire des APIs Python.",
            },
        )
        assert r2.status_code == 200

        # Search must NOT crash despite mixed 4-dim and 8-dim vectors in SQLite
        search_resp = test_client.post("/api/search", json={"query": "API Python"})
        assert search_resp.status_code == 200
        assert search_resp.json()["semantic_used"] is True
        assert any(r["title"] == "FastAPI Docs" for r in search_resp.json()["results"])

    # Trigger reindex to migrate old 4-dim chunks to 8-dim Qwen3-Embedding-0.6B
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["Qwen3-Embedding-0.6B"], "error": None}),
        patch("main.get_embeddings", side_effect=fake_embed_v2),
    ):
        re_resp = test_client.post("/api/reindex")
        assert re_resp.status_code == 200
        # Wait briefly for background task
        for _ in range(20):
            st = test_client.get("/api/reindex/status").json()
            if not st["running"]:
                break
            time.sleep(0.05)
        assert st["errors"] == 0
        assert st["done"] == st["total"]

        health = test_client.get("/api/health").json()
        assert health["stats"]["mismatched_count"] == 0


def test_youtube_transcript_and_frames_fallback(client):
    test_client, storage = client
    img_b64 = _make_sample_jpeg_b64()

    fake_transcript = {
        "language": "fr",
        "is_generated": False,
        "full_text": "[00:00] Bienvenue dans Flashback\n[00:45] Recherche sémantique locale",
        "chunks": [
            {
                "chunk_text": "Bienvenue dans Flashback",
                "start_time": 0,
                "deep_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=0s",
            },
            {
                "chunk_text": "Recherche sémantique locale",
                "start_time": 45,
                "deep_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=45s",
            },
        ],
    }

    with (
        patch("main.fetch_and_chunk_transcript", return_value=fake_transcript),
        patch("main.get_embeddings", return_value=[np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)]),
    ):
        resp = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "dQw4w9WgXcQ",
                "title": "Demo Flashback",
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "image_base64": img_b64,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "transcript"
        assert body["status"] == "indexed"
        assert body["chunks_count"] == 2

    # Video without transcript -> frames fallback
    with patch("main.fetch_and_chunk_transcript", return_value=None):
        resp2 = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "noSubs12345",
                "title": "Silent Video",
                "url": "https://www.youtube.com/watch?v=noSubs12345",
            },
        )
        assert resp2.status_code == 200
        assert resp2.json()["mode"] == "frames"
        assert resp2.json()["interval_seconds"] == 60

    # Frame capture with VLM enabled
    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "qwen2-vl"})
    with (
        patch("main.describe_frame_vlm", new=AsyncMock(return_value="Un terminal PowerShell exécutant uv run.")),
        patch("main.get_single_embedding", return_value=np.ones(4, dtype=np.float32)),
    ):
        f_resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "youtube_frame",
                "video_id": "noSubs12345",
                "title": "Silent Video",
                "url": "https://www.youtube.com/watch?v=noSubs12345&t=30s",
                "timestamp_sec": 30,
                "image_base64": img_b64,
            },
        )
        assert f_resp.status_code == 200
        f_data = f_resp.json()
        assert f_data["vlm_used"] is True
        cap_id = f_data["capture_id"]

    # Delete capture removes DB + files
    del_resp = test_client.delete(f"/api/captures/{cap_id}")
    assert del_resp.status_code == 200
    assert not (storage / "images" / f"cap_{cap_id}.jpg").exists()
    assert not (storage / "text" / f"cap_{cap_id}.txt").exists()


def test_ask_rag_and_storage_migration(client, tmp_path: Path):
    test_client, _storage = client

    with patch("main.get_embeddings", return_value=[np.array([1.0, 0.0], dtype=np.float32)]):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://notes.local/rag",
                "title": "Notes RAG",
                "text": "Flashback utilise nomic-embed-text-v1.5 sur le port 1234.",
            },
        )

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["text-embedding-nomic-embed-text-v1.5", "llama-3.2-3b"], "error": None}),
        patch("main.get_single_embedding", return_value=np.array([1.0, 0.0], dtype=np.float32)),
        patch("main.chat_completion", new=AsyncMock(return_value="Flashback utilise nomic-embed-text-v1.5 [1].")),
    ):
        ask_resp = test_client.post("/api/ask", json={"question": "Quel modèle utilise Flashback ?"})
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert "nomic-embed-text-v1.5" in ask_data["answer"]
        assert ask_data["model_used"] == "llama-3.2-3b"
        assert len(ask_data["sources"]) == 1

    # Migrate storage_dir
    new_storage = tmp_path / "moved_flashback"
    mig_resp = test_client.post("/api/settings", json={"storage_dir": str(new_storage)})
    assert mig_resp.status_code == 200
    assert (new_storage / "flashback.db").is_file()
    assert (new_storage / "config.json").is_file()
    assert mig_resp.json()["stats"]["total_captures"] == 1


def test_search_precision_filters_noise_and_centers_snippet(client):
    test_client, _storage = client

    # Unit vectors where query is [1, 0]:
    # - Page 1 (exact keyword near end of long chunk) has cos = 0.75
    # - Page 2 (unrelated) has baseline cos = 0.44
    # - Page 3 (unrelated) has baseline cos = 0.40
    vec_match = np.array([0.75, 0.6614], dtype=np.float32)
    vec_noise_1 = np.array([0.44, 0.8980], dtype=np.float32)
    vec_noise_2 = np.array([0.40, 0.9165], dtype=np.float32)
    vec_query = np.array([1.0, 0.0], dtype=np.float32)

    long_prefix = ("Introduction générale sur le développement web moderne et la performance. " * 7).strip()
    target_text = f"{long_prefix} La mémoire locale Flashback utilise Kubernetes pour orchestrer les conteneurs."

    with patch("main.get_embeddings", return_value=[vec_match]):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://infra.example/k8s",
                "title": "Déploiement Kubernetes",
                "text": target_text,
            },
        )

    with patch("main.get_embeddings", return_value=[vec_noise_1]):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://cooking.example/tarte",
                "title": "Recette de tarte aux pommes",
                "text": "Préchauffez le four à 180 degrés et coupez les pommes en lamelles.",
            },
        )

    with patch("main.get_embeddings", return_value=[vec_noise_2]):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://sport.example/velo",
                "title": "Tour de France étape 4",
                "text": "Le peloton aborde le col à vive allure sous le soleil.",
            },
        )

    with patch("main.get_single_embedding", return_value=vec_query):
        resp = test_client.post("/api/search", json={"query": "kubernetes"})
        assert resp.status_code == 200
        data = resp.json()
        # Noise pages at cos 0.44 and 0.40 must be filtered out; only the matching page remains
        assert len(data["results"]) == 1
        hit = data["results"][0]
        assert hit["title"] == "Déploiement Kubernetes"
        assert hit["match_type"] == "hybrid"
        assert hit["score"] >= 0.85
        assert "Kubernetes" in hit["snippet"]

        # Accent-insensitive query ("memoire") still finds "mémoire" and centers snippet on it
        resp_acc = test_client.post("/api/search", json={"query": "memoire"})
        assert resp_acc.status_code == 200
        acc_results = resp_acc.json()["results"]
        assert len(acc_results) == 1
        assert "mémoire" in acc_results[0]["snippet"].lower()


def test_web_image_vlm_typo_tolerance_and_cross_lingual_arabic(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64()

    # 1. Enable VLM and capture a web image page with empty text
    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "qwen2.5-vl"})
    with (
        patch(
            "main.describe_web_image_vlm",
            new=AsyncMock(return_value="Un coucher de soleil rougeoyant au-dessus de l'océan."),
        ),
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
    ):
        cap_resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "web",
                "url": "https://photos.example/img_4920.jpg",
                "title": "img_4920.jpg (1920x1080)",
                "text": "",
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
        assert cap_resp.status_code == 200
        assert cap_resp.json()["vlm_used"] is True

    # Typo search ("coucher de soleille") finds the VLM-described image even offline (fuzzy matching)
    with patch("main.get_single_embedding", return_value=None):
        fuzzy_resp = test_client.post(
            "/api/search",
            json={"query": "coucher de soleille", "multilingual": False},
        )
        assert fuzzy_resp.status_code == 200
        f_results = fuzzy_resp.json()["results"]
        assert len(f_results) == 1
        assert "soleil" in f_results[0]["snippet"].lower()
        assert f_results[0]["match_type"] in ("fuzzy", "keyword")

    # 2. Cross-lingual French -> Arabic test (even when unrelated French page has stopword "de")
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://cuisine.example/gateau",
                "title": "Recette de gâteau",
                "text": "Mélangez de la farine et du sucre pendant deux minutes.",
            },
        )
        test_client.post(
            "/api/capture",
            json={
                "url": "https://ar.example/sunset",
                "title": "غروب الشمس على البحر",
                "text": "صور طبيعية رائعة لمنظر غروب الشمس وقت الغسق.",
            },
        )

    # Search in French with typo ("coucher de soleille") -> finds BOTH French VLM image AND Arabic page
    with (
        patch("main.get_single_embedding", return_value=None),
        patch(
            "main.list_models",
            return_value={"connected": True, "models": ["llama-3.2-3b"], "error": None},
        ),
        patch(
            "main.expand_query_multilingual",
            new=AsyncMock(return_value=["coucher de soleil", "غروب الشمس"]),
        ),
    ):
        ar_resp = test_client.post(
            "/api/search",
            json={"query": "coucher de soleille", "multilingual": True},
        )
        assert ar_resp.status_code == 200
        ar_data = ar_resp.json()
        urls = [r["url"] for r in ar_data["results"]]
        assert "https://ar.example/sunset" in urls
        assert "https://photos.example/img_4920.jpg" in urls
        # Unrelated French cooking page containing stopword "de" must NOT appear
        assert "https://cuisine.example/gateau" not in urls
        assert "غروب الشمس" in ar_data["expanded_queries"]


def test_vlm_model_autodetect_duplicate_enrich_and_retroactive_enrich(client):
    test_client, _storage = client
    from lmstudio_client import pick_vlm_model

    # Auto-detect must skip embedding & text-only chat models and select the vision model
    models = [
        "text-embedding-nomic-embed-text-v1.5",
        "llama-3.2-3b-instruct",
        "qwen2.5-vl-7b-instruct",
    ]
    assert pick_vlm_model(models, "") == "qwen2.5-vl-7b-instruct"

    img_b64 = _make_sample_jpeg_b64()

    # Visit a landscape gallery site BEFORE enabling VLM
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        r_init = test_client.post(
            "/api/capture",
            json={
                "url": "https://unsplash.example/nature-gallery",
                "title": "Unsplash Nature Gallery",
                "text": "Explorer la galerie photo gratuite haute définition. " * 10,
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
        assert r_init.status_code == 200
        cap_id = r_init.json()["capture_id"]

    # Enable VLM (with empty vlm_model -> auto-select)
    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": ""})
    health = test_client.get("/api/health").json()
    assert health["stats"]["vlm_pending_count"] == 1

    # Revisiting the same page within 30min enriches it with VLM instead of skipping as duplicate
    with (
        patch("main.list_models", return_value={"connected": True, "models": models, "error": None}),
        patch(
            "main.describe_web_image_vlm",
            new=AsyncMock(return_value="Un paysage alpin avec des montagnes enneigées et un lac bleu."),
        ) as mock_vlm,
        patch("main.get_single_embedding", return_value=np.ones(4, dtype=np.float32)),
    ):
        r_revisit = test_client.post(
            "/api/capture",
            json={
                "url": "https://unsplash.example/nature-gallery",
                "title": "Unsplash Nature Gallery",
                "text": "Explorer la galerie photo gratuite haute définition. " * 10,
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
        assert r_revisit.status_code == 200
        assert r_revisit.json()["status"] == "enriched_existing"
        assert r_revisit.json()["vlm_used"] is True
        assert mock_vlm.call_args.args[4] == "qwen2.5-vl-7b-instruct"

    # Now add a second landscape page without VLM and enrich retroactively via POST /api/vlm-enrich
    test_client.post("/api/settings", json={"vlm_enabled": False})
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        r_second = test_client.post(
            "/api/capture",
            json={
                "url": "https://pexels.example/forest",
                "title": "Photo gratuite #9812",
                "text": "Télécharger gratuitement cette photographie.",
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
        assert r_second.status_code == 200

    test_client.post("/api/settings", json={"vlm_enabled": True})
    with (
        patch("main.list_models", return_value={"connected": True, "models": models, "error": None}),
        patch(
            "main.describe_web_image_vlm",
            new=AsyncMock(return_value="Paysage de forêt verte brumeuse au lever du jour."),
        ),
        patch("main.get_single_embedding", return_value=np.ones(4, dtype=np.float32)),
    ):
        enr = test_client.post("/api/vlm-enrich")
        assert enr.status_code == 200
        # Must synchronously report running=True & total=1 to avoid polling race
        assert enr.json()["reindex"]["running"] is True
        assert enr.json()["reindex"]["total"] == 1
        for _ in range(25):
            st = test_client.get("/api/reindex/status").json()
            if not st["running"]:
                break
            time.sleep(0.05)
        assert st["errors"] == 0
        assert st["done"] == 1

    # vlm_pending_count must now be 0!
    health_after = test_client.get("/api/health").json()
    assert health_after["stats"]["vlm_pending_count"] == 0

    # Searching "paysage" now finds BOTH landscape sites!
    with patch("main.get_single_embedding", return_value=np.ones(4, dtype=np.float32)):
        s_resp = test_client.post("/api/search", json={"query": "paysage", "multilingual": False})
        assert s_resp.status_code == 200
        urls = [r["url"] for r in s_resp.json()["results"]]
        assert "https://unsplash.example/nature-gallery" in urls
        assert "https://pexels.example/forest" in urls
        assert cap_id > 0

    # Test <think> stripping & vlm-dismiss
    from lmstudio_client import _extract_message_text

    assert (
        _extract_message_text({"content": "<think>analyse interne...</think>\nUn beau paysage de montagne."})
        == "Un beau paysage de montagne."
    )

    test_client.post("/api/settings", json={"vlm_enabled": False})
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://example.org/other-photo",
                "title": "Photo 3",
                "text": "Court texte.",
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
    assert test_client.get("/api/health").json()["stats"]["vlm_pending_count"] == 1
    dis = test_client.post("/api/vlm-dismiss")
    assert dis.status_code == 200
    assert dis.json()["stats"]["vlm_pending_count"] == 0


def test_rag_conversational_query_and_database_reset(client):
    test_client, storage = client
    from lmstudio_client import pick_chat_model

    # pick_chat_model prefers pure text chat model over VLM when both are loaded
    models = [
        "text-embedding-nomic-embed-text-v1.5",
        "qwen2.5-vl-7b-instruct",
        "llama-3.2-3b-instruct",
    ]
    assert pick_chat_model(models, "") == "llama-3.2-3b-instruct"

    img_b64 = _make_sample_jpeg_b64()

    # Add 6 filler pages containing conversational words like "sites" or "aujourd'hui"
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        for i in range(6):
            test_client.post(
                "/api/capture",
                json={
                    "url": f"https://news.example/post-{i}",
                    "title": f"Actualités des sites web #{i}",
                    "text": "Les meilleurs sites visités aujourd'hui dans la presse technique.",
                    "image_base64": img_b64,
                },
            )

        # Add a landscape page whose primary chunk is generic text + VLM visual description chunk
        test_client.post("/api/settings", json={"vlm_enabled": True})
        with (
            patch("main.list_models", return_value={"connected": True, "models": models, "error": None}),
            patch(
                "main.describe_web_image_vlm",
                new=AsyncMock(return_value="Un superbe paysage de vallée verdoyante avec rivière."),
            ),
        ):
            r_land = test_client.post(
                "/api/capture",
                json={
                    "url": "https://photos.example/alpes",
                    "title": "Galerie Alpes",
                    "text": "Photographies haute résolution disponibles.",
                    "image_base64": img_b64,
                    "is_image_page": True,
                },
            )
            assert r_land.status_code == 200

    # Conversational RAG question ("quels sites de paysage j'ai visités aujourd'hui ?")
    captured_messages = []

    async def fake_chat(_url, messages, model, **_kwargs):
        captured_messages.extend(messages)
        return "Vous avez visité Galerie Alpes [1] montrant un paysage de vallée."

    with (
        patch("main.list_models", return_value={"connected": True, "models": models, "error": None}),
        patch("main.get_single_embedding", return_value=None),
        patch("main.chat_completion", side_effect=fake_chat),
    ):
        ask_resp = test_client.post(
            "/api/ask",
            json={"question": "quels sites de paysage j'ai visités aujourd'hui ?"},
        )
        assert ask_resp.status_code == 200
        ask_data = ask_resp.json()
        assert ask_data["model_used"] == "llama-3.2-3b-instruct"
        assert any(s["url"] == "https://photos.example/alpes" for s in ask_data["sources"])
        # Verify VLM visual description was passed in the prompt context
        user_msg = next(m["content"] for m in captured_messages if m["role"] == "user")
        assert "vallée verdoyante" in user_msg

    # Test full Reset endpoint
    assert len(list((storage / "images").glob("*.jpg"))) > 0
    assert len(list((storage / "text").glob("*.txt"))) > 0

    reset_resp = test_client.post("/api/reset")
    assert reset_resp.status_code == 200
    r_data = reset_resp.json()
    assert r_data["status"] == "reset"
    assert r_data["deleted_captures"] == 7
    assert r_data["stats"]["total_captures"] == 0
    assert r_data["stats"]["total_chunks"] == 0
    assert list((storage / "images").glob("*")) == []
    assert list((storage / "text").glob("*")) == []
    assert (storage / "config.json").is_file()


def test_thinking_model_empty_content_retry_and_rag_source_fallback(client):
    test_client, _storage = client
    import lmstudio_client

    # Verify _extract_message_text handles reasoning_content & unclosed <think>
    assert (
        lmstudio_client._extract_message_text(
            {"content": "", "reasoning_content": "La page parle de paysages alpins."}
        )
        == "La page parle de paysages alpins."
    )
    assert (
        lmstudio_client._extract_message_text({"content": "<think>Raisonnement coupé"})
        == "Raisonnement coupé"
    )

    # Verify chat_completion retries with higher max_tokens when finish_reason == "length"
    class FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.reason_phrase = "OK"
            self.text = ""

        def json(self):
            return self._payload

    calls = []

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, json=None):
            calls.append(json["max_tokens"])
            if len(calls) == 1:
                return FakeResp(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "", "reasoning_content": "thinking..."},
                            }
                        ]
                    }
                )
            return FakeResp(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "Réponse finale claire."},
                        }
                    ]
                }
            )

    with patch("lmstudio_client.httpx.AsyncClient", FakeAsyncClient):
        out = asyncio.run(
            lmstudio_client.chat_completion(
                "http://localhost:1234",
                [{"role": "user", "content": "Test"}],
                "qwen3-8b",
                max_tokens=600,
            )
        )
        assert out == "Réponse finale claire."
        assert calls == [600, 4096]

    # Verify /api/ask still returns matching sources even if chat_completion fails
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://nature.example/paysage",
                "title": "Beaux paysages",
                "text": "Collection de photographies de paysage.",
            },
        )

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_single_embedding", return_value=None),
        patch("main.chat_completion", side_effect=LMStudioError("Réponse vide")),
    ):
        ask_resp = test_client.post("/api/ask", json={"question": "paysage"})
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert len(body["sources"]) == 1
        assert body["sources"][0]["url"] == "https://nature.example/paysage"
        assert "Synthèse IA impossible" in body["answer"]


def test_fast_mode_no_think_skip_expansion_and_streaming_rag(client):
    test_client, _storage = client
    import lmstudio_client

    # 1. /no_think is appended only for qwen3 models when fast_mode=True
    msgs = [{"role": "user", "content": "Résume ceci"}]
    hinted = lmstudio_client._apply_fast_thinking_hint(msgs, "qwen3-8b-instruct", True)
    assert hinted[0]["content"].endswith("/no_think")
    untouched = lmstudio_client._apply_fast_thinking_hint(msgs, "llama-3.2-3b", True)
    assert untouched[0]["content"] == "Résume ceci"

    # 2. Same-script query with strong score skips expensive LLM query expansion
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://docs.example/fastapi",
                "title": "FastAPI Streaming Guide",
                "text": "FastAPI StreamingResponse permet d'envoyer des événements SSE en temps réel.",
            },
        )

    async def fake_stream(*_args, **_kwargs):
        yield "FastAPI utilise "
        yield "StreamingResponse [1]."

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_single_embedding", return_value=None),
        patch("main.expand_query_multilingual", new=AsyncMock()) as mock_expand,
        patch("main.stream_chat_completion", side_effect=fake_stream),
    ):
        resp = test_client.post("/api/ask/stream", json={"question": "FastAPI StreamingResponse"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body_text = resp.text
        assert '"type": "sources"' in body_text
        assert '"type": "token"' in body_text
        assert "StreamingResponse [1]." in body_text
        assert '"type": "done"' in body_text
        # Expansion LLM must NOT be called when exact match already scored well
        mock_expand.assert_not_called()

    # 3. Verify _rag_max_tokens caps standard models cleanly and fast_mode stream cuts at sentence end
    assert main._rag_max_tokens(main.get_state(), "llama-3.2-3b") == 280
    assert main._rag_max_tokens(main.get_state(), "qwen3-8b") == 900

    class FakeStreamResp:
        status_code = 200
        reason_phrase = "OK"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            lines = [
                'data: {"choices": [{"delta": {"content": "Première phrase très concise sur le sujet. "}}]}',
                'data: {"choices": [{"delta": {"content": "Deuxième phrase supplémentaire. "}}]}',
                'data: {"choices": [{"delta": {"content": "Troisième phrase qui devrait arrêter ici."}}]}',
                'data: {"choices": [{"delta": {"content": "Quatrième phrase ignorée car trop longue."}}]}',
                "data: [DONE]",
            ]
            for ln in lines:
                yield ln

    class FakeStreamClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def stream(self, *_a, **_kw):
            return FakeStreamResp()

    async def _collect():
        out = []
        async for tok in lmstudio_client.stream_chat_completion(
            "http://localhost:1234",
            [{"role": "user", "content": "Test"}],
            "llama-3.2-3b",
            fast_mode=True,
            max_visible_chars=90,
        ):
            out.append(tok)
        return "".join(out)

    with patch("lmstudio_client.httpx.AsyncClient", FakeStreamClient):
        result_txt = asyncio.run(_collect())
        assert "Troisième phrase" in result_txt
        assert "Quatrième phrase" not in result_txt



def test_domain_site_tag_and_date_range_filters(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(800, 450)
    today_iso = time.strftime("%Y-%m-%d", time.gmtime())

    with (
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        r1 = test_client.post(
            "/api/capture",
            json={
                "url": "https://github.com/fastapi/fastapi",
                "title": "FastAPI Python Framework",
                "text": "Documentation officielle Python FastAPI API asynchrone code repo github.",
                "image_base64": img_b64,
            },
        )
        r2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.amazon.fr/dp/B0999",
                "title": "Clavier mécanique sans fil",
                "text": "Acheter en ligne livraison rapide panier commande prix.",
                "image_base64": img_b64,
            },
        )
        assert r1.status_code == 200 and r2.status_code == 200

        # Auto-tags + stats breakdown in health
        health = test_client.get("/api/health").json()
        stats = health["stats"]
        assert stats["total_captures"] == 2
        assert stats["source_counts"]["web"] == 2
        assert any(d["domain"] == "github.com" for d in stats["top_domains"])
        assert stats["tag_counts"].get("Code & Dev", 0) >= 1
        assert stats["images_bytes"] > 0

        # Search with site:github.com operator
        s_site = test_client.post(
            "/api/search",
            json={"query": "site:github.com", "date_filter": "all", "type_filter": "all"},
        )
        assert s_site.status_code == 200
        s_data = s_site.json()
        assert s_data["active_domain"] == "github.com"
        assert len(s_data["results"]) == 1
        assert s_data["results"][0]["domain"] == "github.com"

        # Tag filter + explicit date range via timeline
        tl_tag = test_client.get(
            "/api/timeline",
            params={
                "tag_filter": "Shopping",
                "date_from": today_iso,
                "date_to": today_iso,
            },
        )
        assert tl_tag.status_code == 200
        tl_items = tl_tag.json()["results"]
        assert len(tl_items) == 1
        assert "amazon.fr" in tl_items[0]["domain"]

        # Future date range returns empty
        tl_empty = test_client.get(
            "/api/timeline",
            params={"date_from": "2099-01-01", "date_to": "2099-01-02"},
        )
        assert tl_empty.status_code == 200
        assert tl_empty.json()["results"] == []


def test_timeline_histogram_and_export(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(640, 360)

    with (
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://docs.python.org/3/library/sqlite3.html",
                "title": "Documentation sqlite3 Python",
                "text": "Module sqlite3 pour bases SQL locales dans Python standard library.",
                "image_base64": img_b64,
            },
        )

    hist_resp = test_client.get("/api/timeline/histogram", params={"days": 30})
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    buckets = hist.get("days") or hist.get("buckets") or []
    assert len(buckets) == 30
    assert sum(int(b["count"]) for b in buckets) == 1

    md_resp = test_client.get("/api/export", params={"format": "markdown"})
    assert md_resp.status_code == 200
    assert "text/markdown" in md_resp.headers["content-type"]
    assert "Documentation sqlite3 Python" in md_resp.text

    json_resp = test_client.get(
        "/api/export",
        params={"format": "json", "domain_filter": "docs.python.org"},
    )
    assert json_resp.status_code == 200
    exp = json_resp.json()
    assert exp["count"] == 1
    assert exp["items"][0]["title"] == "Documentation sqlite3 Python"


def test_per_card_vlm_endpoint(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(800, 450)

    with (
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        cap = test_client.post(
            "/api/capture",
            json={
                "url": "https://unsplash.com/photos/sunset-1",
                "title": "Photo coucher de soleil",
                "text": "",
                "image_base64": img_b64,
                "is_image_page": True,
            },
        ).json()
    cap_id = cap["capture_id"]

    fake_vec = np.ones(8, dtype=np.float32)
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen2.5-vl-7b"], "error": None}),
        patch("main.describe_web_image_vlm", new=AsyncMock(return_value="Coucher de soleil orangé sur l'océan.")),
        patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
    ):
        vlm_resp = test_client.post(f"/api/captures/{cap_id}/vlm")
        assert vlm_resp.status_code == 200
        body = vlm_resp.json()
        assert body["vlm_done"] is True
        assert "océan" in body["description"]

    detail = test_client.get(f"/api/captures/{cap_id}").json()
    assert "[Description visuelle]" in detail["full_text"]
    assert isinstance(detail["tags"], list)
    assert "Image" in detail["tags"]


def test_pdf_capture_and_force_duplicate_bypass(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(640, 360)

    class FakePdfResp:
        status_code = 200
        headers = {"content-type": "application/pdf"}
        content = b"%PDF-1.4 fake pdf bytes"

    class FakeHttpClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, _url):
            return FakePdfResp()

    class FakePage:
        def extract_text(self):
            return "Rapport annuel sur les systèmes RAG locaux et la recherche hybride PDF."

    class FakeReader:
        metadata = type("Meta", (), {"title": "Rapport RAG Local 2026"})()
        pages = [FakePage()]

    with (
        patch("main.httpx.AsyncClient", FakeHttpClient),
        patch("main.PdfReader", return_value=FakeReader()),
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        r1 = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.org/docs/rapport.pdf",
                "title": "rapport.pdf",
                "text": "",
                "image_base64": img_b64,
                "is_pdf": True,
            },
        )
        assert r1.status_code == 200
        cap1 = r1.json()
        detail = test_client.get(f"/api/captures/{cap1['capture_id']}").json()
        assert detail["source_type"] == "pdf"
        assert detail["title"] == "Rapport RAG Local 2026"
        assert "systèmes RAG locaux" in detail["full_text"]
        assert "PDF" in detail["tags"]

        # With force=True, captures even if recent hash matches
        r2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.org/docs/rapport.pdf",
                "title": "rapport.pdf",
                "text": "",
                "image_base64": img_b64,
                "is_pdf": True,
                "force": True,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["status"] != "duplicate"

    # Stats verify pdf count
    health = test_client.get("/api/health").json()
    assert health["stats"]["source_counts"]["pdf"] == 2


def test_multiturn_rag_history(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(640, 360)

    with (
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
    ):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/flashback-doc",
                "title": "Architecture Flashback SQLite NumPy",
                "text": "Flashback stocke les vecteurs float32 en BLOB dans SQLite et calcule la similarité cosinus avec NumPy.",
                "image_base64": img_b64,
            },
        )

    captured_messages = []

    async def fake_chat(_url, messages, _model, **_kw):
        captured_messages.extend(messages)
        return "Les vecteurs float32 sont stockés dans SQLite [1]."

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_single_embedding", return_value=None),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=[])),
        patch("main.chat_completion", side_effect=fake_chat),
    ):
        resp = test_client.post(
            "/api/ask",
            json={
                "question": "Et sa base vectorielle ?",
                "history": [
                    {"role": "user", "content": "Parle-moi de Flashback SQLite"},
                    {"role": "assistant", "content": "Flashback fonctionne en local."},
                ],
            },
        )
        assert resp.status_code == 200
        assert "SQLite" in resp.json()["answer"]
        roles = [m["role"] for m in captured_messages]
        assert roles == ["system", "user", "assistant", "user"]
        assert "Parle-moi de Flashback SQLite" in captured_messages[1]["content"]


def test_tray_startup_toggle(tmp_path: Path):
    import tray_app

    startup_dir = tmp_path / "Startup"
    assert tray_app._is_startup_enabled(startup_dir) is False

    created = tray_app._set_startup_enabled(
        True, startup_dir=startup_dir, backend_dir=Path(tray_app.BACKEND_DIR)
    )
    assert created is not None and created.is_file()
    assert tray_app._is_startup_enabled(startup_dir) is True
    content = created.read_text(encoding="utf-8")
    assert "tray_app.py" in content

    tray_app._set_startup_enabled(False, startup_dir=startup_dir)
    assert tray_app._is_startup_enabled(startup_dir) is False



def test_social_videos_classified_as_video_not_image(client):
    test_client, storage = client
    img_b64 = _make_sample_jpeg_b64(800, 450)

    # 1. Facebook Reel with VLM enabled should stay source_type='video' & tag='Vidéo' (never 'Image')
    fake_vec = np.ones(8, dtype=np.float32)
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen2.5-vl-7b"], "error": None}),
        patch("main.describe_web_image_vlm", new=AsyncMock(return_value="Homme en sweat capuche marron face caméra.")),
        patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
        patch("main.get_embeddings", new=AsyncMock(return_value=[fake_vec])),
    ):
        fb_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/reel/1234567890",
                "title": "Facebook",
                "text": "POV: Tu viens d'avoir 27 ans Zequoia",
                "image_base64": img_b64,
                "is_image_page": True,  # Even if old client sent is_image_page, URL detects video
                "is_video_page": True,
            },
        )
        ig_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.instagram.com/reel/Cxyz123/",
                "title": "Match de volleyball",
                "text": "",
                "image_base64": img_b64,
                "is_video_page": True,
            },
        )
        tt_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.tiktok.com/@creator/video/777888999",
                "title": "TikTok clip",
                "text": "Vidéo courte drôle",
                "image_base64": img_b64,
                "is_video_page": True,
            },
        )

    assert fb_resp.status_code == 200
    assert ig_resp.status_code == 200
    assert tt_resp.status_code == 200

    for cap_id in (
        fb_resp.json()["capture_id"],
        ig_resp.json()["capture_id"],
        tt_resp.json()["capture_id"],
    ):
        det = test_client.get(f"/api/captures/{cap_id}").json()
        assert det["source_type"] == "video"
        assert "Vidéo" in det["tags"]
        assert "Image" not in det["tags"]

        # Running per-card VLM later must NOT overwrite Vidéo with Image
        with (
            patch("main.list_models", return_value={"connected": True, "models": ["qwen2.5-vl-7b"], "error": None}),
            patch("main.describe_web_image_vlm", new=AsyncMock(return_value="Action sportive.")),
            patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
        ):
            v_res = test_client.post(f"/api/captures/{cap_id}/vlm")
            assert v_res.status_code == 200
        det2 = test_client.get(f"/api/captures/{cap_id}").json()
        assert "Vidéo" in det2["tags"]
        assert "Image" not in det2["tags"]

    # Filtering by type=video returns all 3; filtering by tag=Image returns 0
    vid_tl = test_client.get("/api/timeline", params={"type_filter": "video"}).json()["results"]
    assert len(vid_tl) == 3

    img_tl = test_client.get("/api/timeline", params={"tag_filter": "Image"}).json()["results"]
    assert len(img_tl) == 0

    health = test_client.get("/api/health").json()
    assert health["stats"]["source_counts"]["video"] == 3

    # 2. Verify schema migration cleans up legacy mislabeled rows in DB
    state = main.get_state()
    with state.db._lock:
        state.db._conn.execute(
            "UPDATE captures SET source_type = 'web', tags = 'Image' WHERE url LIKE '%facebook.com/reel%'"
        )
        state.db._conn.commit()
    state.db._init_schema()
    migrated = test_client.get(f"/api/captures/{fb_resp.json()['capture_id']}").json()
    assert migrated["source_type"] == "video"
    assert "Vidéo" in migrated["tags"]
    assert "Image" not in migrated["tags"]



def test_streaming_search_and_ask_stages(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(640, 360)
    fake_vec = np.ones(8, dtype=np.float32)

    with (
        patch("main.get_embeddings", new=AsyncMock(return_value=[fake_vec])),
        patch("main.list_models", return_value={"connected": True, "models": ["nomic-embed"], "error": None}),
    ):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/stages",
                "title": "Pipeline SSE Flashback",
                "text": "Détail des étapes en streaming pour recherche hybride et synthèse RAG.",
                "image_base64": img_b64,
            },
        )

    # 1. Verify /api/search/stream emits stage events and final results
    with (
        patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=[])),
    ):
        s_resp = test_client.post("/api/search/stream", json={"query": "Pipeline SSE"})
        assert s_resp.status_code == 200
        assert "text/event-stream" in s_resp.headers["content-type"]
        txt = s_resp.text
        assert '"step": "embedding"' in txt
        assert '"step": "matching"' in txt
        assert '"step": "done"' in txt
        assert '"type": "results"' in txt
        assert "Pipeline SSE Flashback" in txt

    # 2. Verify /api/ask/stream emits stage events (searching, thinking, generating, done)
    async def fake_stream(*_a, **_kw):
        yield "Résumé "
        yield "concis [1]."

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=[])),
        patch("main.stream_chat_completion", side_effect=fake_stream),
    ):
        a_resp = test_client.post("/api/ask/stream", json={"question": "Pipeline SSE"})
        assert a_resp.status_code == 200
        a_txt = a_resp.text
        assert '"step": "searching"' in a_txt
        assert '"step": "thinking"' in a_txt
        assert '"step": "generating"' in a_txt
        assert '"step": "done"' in a_txt
        assert "Résumé " in a_txt



def test_builtin_engine_catalog_routing_and_lifecycle(client, tmp_path: Path):
    test_client, storage = client
    import zipfile
    import local_engine

    # 1. Initially with no local models and LM Studio offline, needs_setup is True
    with patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}):
        h = test_client.get("/api/health").json()
        assert h["ai_status"]["needs_setup"] is True
        assert h["ai_status"]["active_backend"] == "none"

        lm_list = test_client.get("/api/models/local").json()
        cats = {m["category"] for m in lm_list["models"]}
        assert cats == {"embedding", "omni", "chat", "vlm", "ocr"}
        assert lm_list["engine_installed"] is False
        rec_ids = {m["id"] for m in lm_list["models"] if m["recommended"]}
        assert rec_ids == {"bge-m3", "LFM3-VL-2B"}

    # 2. Simulate installed llama-server binary + zip extraction helper
    sample_zip = tmp_path / "sample_llama.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("build/llama-server.exe", b"MZ" + b"\x00" * 1024)
        zf.writestr("build/ggml.dll", b"MZ" + b"\x00" * 512)

    state = main.get_state()
    state.engine._extract_engine_zip(sample_zip)
    assert state.engine.get_engine_binary() is not None

    # 3. Create simulated downloaded embedding, chat, and VLM GGUF files (>1MB)
    for mid in ("text-embedding-nomic-embed-text-v1.5", "Qwen2.5-3B-Instruct", "LFM3-VL-2B"):
        spec = local_engine.MODEL_BY_ID[mid]
        mfile = state.engine.model_file_path(spec)
        mfile.parent.mkdir(parents=True, exist_ok=True)
        mfile.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024 + 16))
        mmfile = state.engine.mmproj_file_path(spec)
        if mmfile is not None:
            mmfile.write_bytes(b"MMPROJ" + b"\x00" * (1024 * 1024 + 16))

    # 4. Verify activation & health switches to builtin automatically even when LM Studio offline
    act_resp = test_client.post(
        "/api/models/local/activate",
        json={"model_id": "Qwen2.5-3B-Instruct"},
    )
    assert act_resp.status_code == 200
    assert state.config.chat_model == "Qwen2.5-3B-Instruct"

    act_vlm = test_client.post(
        "/api/models/local/activate",
        json={"model_id": "LFM3-VL-2B"},
    )
    assert act_vlm.status_code == 200
    assert state.config.vlm_enabled is True
    assert state.config.vlm_model == "LFM3-VL-2B"

    with patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}):
        h2 = test_client.get("/api/health").json()
        assert h2["ai_status"]["active_backend"] == "builtin"
        assert h2["ai_status"]["connected"] is True
        assert h2["ai_status"]["needs_setup"] is False

        models_ep = test_client.get("/api/lmstudio/models").json()
        assert models_ep["active_backend"] == "builtin"
        assert "Qwen2.5-3B-Instruct" in models_ep["local_models"]

    # 5. Verify inference routing picks built-in ports instead of LM Studio URL
    async def _check_routing():
        with patch.object(
            state.engine,
            "ensure_model_running",
            new=AsyncMock(side_effect=lambda slot, mid: f"http://127.0.0.1:{8766 if slot == 'embed' else 8767}"),
        ):
            e_url, e_mod = await main._resolve_embed_endpoint(state)
            assert e_url == "http://127.0.0.1:8766"
            assert e_mod == "text-embedding-nomic-embed-text-v1.5"

            c_url, c_mod, is_bi = await main._resolve_chat_endpoint(state)
            assert is_bi is True and c_url == "http://127.0.0.1:8767"
            assert c_mod == "Qwen2.5-3B-Instruct"

            v_url, v_mod, v_bi = await main._resolve_vlm_endpoint(state)
            assert v_bi is True and v_url == "http://127.0.0.1:8767"
            assert v_mod == "LFM3-VL-2B"

    asyncio.run(_check_routing())

    # 6. Verify deleting a downloaded model removes it cleanly from disk
    del_resp = test_client.delete("/api/models/local/SmolVLM-500M-Instruct")
    assert del_resp.status_code == 200
    assert state.engine.is_model_installed("SmolVLM-500M-Instruct") is False



def test_lfm3_omni_and_vl_dual_capability(client, tmp_path: Path):
    test_client, _storage = client
    import local_engine
    import zipfile

    lm_list = test_client.get("/api/models/local").json()
    by_id = {m["id"]: m for m in lm_list["models"]}
    assert "LFM3-VL-2B" in by_id
    assert "LFM3-Omni-2B" in by_id
    assert by_id["LFM3-VL-2B"]["capabilities"] == ["vlm"]
    assert by_id["LFM3-Omni-2B"]["capabilities"] == ["chat", "vlm"]

    state = main.get_state()
    sample_zip = tmp_path / "llama_lfm.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ" + b"\x00" * 1024)
    state.engine._extract_engine_zip(sample_zip)

    # Simulate LFM3-Omni-2B installed
    spec_omni = local_engine.MODEL_BY_ID["LFM3-Omni-2B"]
    mfile = state.engine.model_file_path(spec_omni)
    mfile.parent.mkdir(parents=True, exist_ok=True)
    mfile.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024 + 16))
    mmfile = state.engine.mmproj_file_path(spec_omni)
    assert mmfile is not None
    mmfile.write_bytes(b"MMPROJ" + b"\x00" * (1024 * 1024 + 16))

    act = test_client.post("/api/models/local/activate", json={"model_id": "LFM3-Omni-2B"})
    assert act.status_code == 200
    assert state.config.chat_model == "LFM3-Omni-2B"
    assert state.config.vlm_model == "LFM3-Omni-2B"
    assert state.config.vlm_enabled is True

    st = state.engine.get_status()
    assert st["unique_installed"] == 1
    assert "LFM3-Omni-2B" in state.engine.list_installed_ids("chat")
    assert "LFM3-Omni-2B" in state.engine.list_installed_ids("vlm")

    async def _check_dual():
        with patch.object(
            state.engine,
            "ensure_model_running",
            new=AsyncMock(return_value="http://127.0.0.1:8767"),
        ):
            cu, cm, cbi = await main._resolve_chat_endpoint(state)
            vu, vm, vbi = await main._resolve_vlm_endpoint(state)
            assert cbi and vbi
            assert cu == vu == "http://127.0.0.1:8767"
            assert cm == vm == "LFM3-Omni-2B"

    asyncio.run(_check_dual())



def test_model_download_pause_resume_and_cancel(client, tmp_path: Path):
    test_client, _storage = client
    import local_engine

    state = main.get_state()
    spec = local_engine.MODEL_BY_ID["text-embedding-nomic-embed-text-v1.5"]
    dest = state.engine.model_file_path(spec)
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"HEADER_")

    dl_state = local_engine.DownloadState(
        target_id=spec.id,
        status="downloading",
        total_bytes=12,
    )

    seen_headers = []

    class FakePartialResp:
        status_code = 206
        headers = {"content-length": "5"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_bytes(self, chunk_size=262144):
            yield b"BODY!"

    class FakeAsyncClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def stream(self, _method, _url, headers=None):
            seen_headers.append(headers or {})
            return FakePartialResp()

    async def _run_resume():
        with patch("local_engine.httpx.AsyncClient", FakeAsyncClient):
            await state.engine._stream_download_file(spec.url, dest, dl_state)

    asyncio.run(_run_resume())
    assert seen_headers[0].get("Range") == "bytes=7-"
    assert dest.is_file()
    assert dest.read_bytes() == b"HEADER_BODY!"
    assert not part.exists()

    # Verify pause endpoint sets paused without deleting .part
    part.write_bytes(b"PARTIAL")
    state.engine._downloads[spec.id] = local_engine.DownloadState(
        target_id=spec.id,
        status="downloading",
        downloaded_bytes=7,
        total_bytes=20,
    )
    p_resp = test_client.post("/api/models/local/pause", json={"model_id": spec.id})
    assert p_resp.status_code == 200
    assert p_resp.json()["status"] == "paused"
    assert part.is_file()

    # Cancel cleans up the .part file
    c_resp = test_client.post("/api/models/local/cancel", json={"model_id": spec.id})
    assert c_resp.status_code == 200
    assert not part.exists()


def test_builtin_rag_with_vlm_fallback_and_lfm3_reasoning(client, tmp_path: Path):
    test_client, _storage = client
    import local_engine
    import lmstudio_client
    import zipfile

    assert lmstudio_client.is_reasoning_model("LFM3-VL-2B") is True
    assert lmstudio_client.is_reasoning_model("LFM3-Omni-2B") is True

    state = main.get_state()
    sample_zip = tmp_path / "llama_rag.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ" + b"\x00" * 1024)
    state.engine._extract_engine_zip(sample_zip)

    # Install only bge-m3 (embedding) + LFM3-VL-2B (vlm, no dedicated chat model)
    for mid in ("bge-m3", "LFM3-VL-2B"):
        spec = local_engine.MODEL_BY_ID[mid]
        mf = state.engine.model_file_path(spec)
        mf.parent.mkdir(parents=True, exist_ok=True)
        mf.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024 + 16))
        mm = state.engine.mmproj_file_path(spec)
        if mm is not None:
            mm.write_bytes(b"MMPROJ" + b"\x00" * (1024 * 1024 + 16))

    state.config.embedding_model = "bge-m3"
    state.config.chat_model = "LFM3-VL-2B"
    state.config.vlm_model = "LFM3-VL-2B"
    state.config.ai_backend = "auto"

    fake_vec = np.ones(8, dtype=np.float32)

    async def fake_embed_batch(_url, texts, _model, batch_size=16):
        return [fake_vec for _ in texts]

    async def fake_stream(*_a, **_kw):
        yield "Un homme barbu apparaît sur Facebook [1]."

    with (
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
        patch.object(
            state.engine,
            "ensure_model_running",
            new=AsyncMock(side_effect=lambda slot, mid: f"http://127.0.0.1:{8766 if slot == 'embed' else 8767}"),
        ),
        patch("main.get_embeddings", side_effect=fake_embed_batch),
        patch("main.get_single_embedding", new=AsyncMock(return_value=fake_vec)),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=[])),
        patch("main.stream_chat_completion", side_effect=fake_stream),
    ):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://facebook.com/reel/999",
                "title": "Facebook",
                "text": "Un homme barbu porte un sweat à capuche.",
            },
        )
        ask_resp = test_client.post("/api/ask/stream", json={"question": "un homme"})
        assert ask_resp.status_code == 200
        assert "LFM3-VL-2B" in ask_resp.text
        assert "Un homme barbu apparaît sur Facebook [1]." in ask_resp.text

    # Invalid/empty ai_backend normalizes to 'auto', and /api/reset restores 'auto'
    assert database.FlashbackConfig(ai_backend="").ai_backend == "auto"
    assert database.FlashbackConfig(ai_backend="invalid").ai_backend == "auto"
    state.config.ai_backend = "lmstudio"
    rst = test_client.post("/api/reset")
    assert rst.status_code == 200
    assert main.get_state().config.ai_backend == "auto"


def test_rag_optimization_chunking_metadata_rerank_and_dedup(client):
    test_client, _storage = client

    # 1. Structure-aware chunking preserves heading context and metadata prefixing
    structured_doc = (
        "# Architecture RAG\n\n"
        "Introduction courte sur l'indexation.\n\n"
        "## Reranking\n\n"
        + ("Le reranking classe les passages candidats selon leur pertinence exacte. " * 20)
    )
    chunks = database.chunk_text(structured_doc, max_chars=420, overlap=80)
    assert len(chunks) >= 3
    assert any(c.startswith("## Reranking") for c in chunks[1:])

    meta_txt = database.build_chunk_embed_text(
        title="Guide RAG",
        domain="docs.example",
        created_at="2026-12-20T10:00:00+00:00",
        chunk_text_val="Passage test",
    )
    assert meta_txt == "[Guide RAG · docs.example · 2026-12-20]\nPassage test"

    # 2. Reranker promotes high-evidence passage and deduplicates same-URL/near-identical entries
    candidates = [
        {
            "capture_id": 1,
            "url": "https://example.com/post",
            "deep_link": "https://example.com/post",
            "title": "Post ancien",
            "chunk_text": "Note rapide sur python.",
            "created_at": "2026-12-01T10:00:00+00:00",
            "score": 0.78,
        },
        {
            "capture_id": 2,
            "url": "https://example.com/post",
            "deep_link": "https://example.com/post",
            "title": "Post mis à jour",
            "chunk_text": "Note rapide sur python et RAG.",
            "created_at": "2026-12-20T10:00:00+00:00",
            "score": 0.77,
        },
        {
            "capture_id": 3,
            "url": "https://docs.example/rag",
            "deep_link": "https://docs.example/rag",
            "title": "Guide complet optimisation reranking RAG",
            "chunk_text": "Guide détaillé sur l'optimisation reranking RAG et recherche hybride.",
            "created_at": "2026-12-19T10:00:00+00:00",
            "score": 0.76,
        },
    ]
    ranked = database.rerank_and_deduplicate_rag_sources(
        candidates, "optimisation reranking RAG", max_sources=4
    )
    assert len(ranked) == 2
    assert ranked[0]["capture_id"] == 3
    assert ranked[1]["capture_id"] == 2

    # 3. Recency boost ranks newer capture slightly higher at equal lexical relevance
    state = main.get_state()
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        r_old = test_client.post(
            "/api/capture",
            json={
                "url": "https://news.example/old",
                "title": "Optimisation Flashback",
                "text": "Optimisation Flashback moteur local.",
                "force": True,
            },
        )
        r_new = test_client.post(
            "/api/capture",
            json={
                "url": "https://news.example/new",
                "title": "Optimisation Flashback",
                "text": "Optimisation Flashback moteur local.",
                "force": True,
            },
        )
    old_id = r_old.json()["capture_id"]
    new_id = r_new.json()["capture_id"]
    with state.db._lock:
        state.db._conn.execute(
            "UPDATE captures SET created_epoch = created_epoch - 2592000 WHERE id = ?",
            (old_id,),
        )
        state.db._conn.commit()

    res = state.db.search_hybrid(
        query="Optimisation Flashback",
        query_vec=None,
        embedding_model=state.config.embedding_model,
    )
    ids = [r["capture_id"] for r in res["results"]]
    assert ids.index(new_id) < ids.index(old_id)

    # 4. /api/ask/stream emits the 'reranking' stage
    async def fake_stream(*_a, **_kw):
        yield "Synthèse [1]."

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_single_embedding", return_value=None),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=[])),
        patch("main.stream_chat_completion", side_effect=fake_stream),
    ):
        ask_resp = test_client.post("/api/ask/stream", json={"question": "Optimisation Flashback"})
        assert ask_resp.status_code == 200
        assert '"step": "reranking"' in ask_resp.text


def test_tray_loaded_models_formatting():
    import tray_app

    menu_line, tip_line = tray_app._format_loaded_models_lines(
        {
            "online": True,
            "active_backend": "builtin",
            "embed_model": "bge-m3",
            "gen_model": "LFM3-VL-2B",
            "lmstudio_models": [],
        }
    )
    assert menu_line == "En mémoire : bge-m3, LFM3-VL-2B"
    assert tip_line == "En mémoire : bge-m3, LFM3-VL-2B"

    menu_empty, _ = tray_app._format_loaded_models_lines(
        {
            "online": True,
            "active_backend": "none",
            "embed_model": "",
            "gen_model": "",
            "lmstudio_models": [],
        }
    )
    assert "Aucun modèle" in menu_empty

    menu_off, _ = tray_app._format_loaded_models_lines({"online": False})
    assert "arrêté" in menu_off.lower()


def test_engine_update_check_and_install(client, tmp_path: Path):
    test_client, _storage = client
    import json as _json
    import zipfile

    state = main.get_state()
    sample_zip = tmp_path / "llama_old.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ" + b"\x00" * 1024)
    state.engine._extract_engine_zip(sample_zip)
    (state.engine.engine_dir / "engine_meta.json").write_text(
        _json.dumps({"tag": "b10000", "variant": "vulkan", "asset": "old.zip"}),
        encoding="utf-8",
    )

    fake_release = {
        "tag": "b14000",
        "variant": "vulkan",
        "asset": {
            "name": "llama-b14000-bin-win-vulkan-x64.zip",
            "size": 123456,
            "browser_download_url": "https://example.invalid/llama-b14000-bin-win-vulkan-x64.zip",
        },
    }
    with patch.object(
        state.engine, "_fetch_latest_engine_release", new=AsyncMock(return_value=fake_release)
    ):
        chk = test_client.get("/api/models/local/engine/check?force=true")
        assert chk.status_code == 200
        data = chk.json()
        assert data["engine_installed"] is True
        assert data["current_version"] == "b10000"
        assert data["latest_version"] == "b14000"
        assert data["update_available"] is True

    # Test update endpoint triggers force_update
    with patch.object(
        state.engine,
        "ensure_engine_installed",
        new=AsyncMock(return_value=state.engine.engine_dir / "llama-server.exe"),
    ) as mock_ens:
        upd = test_client.post("/api/models/local/engine/update")
        assert upd.status_code == 200
        assert upd.json()["status"] == "started"
        assert mock_ens.called


def test_noise_cleaning_and_optional_ai_structuring(client):
    test_client, _storage = client

    # 1. Default setting is disabled
    s0 = test_client.get("/api/settings").json()["settings"]
    assert s0["ai_structuring_enabled"] is False

    # 2. Instant noise cleaning removes numeric counters and social UI boilerplate
    raw_social = (
        "### Créer une publication\n\n### Stories\n\n### Publications du Fil\n\n### Reels\n\n"
        "345\n\n## lokopic\n\nSuivi(e)\n\nlokopic · Audio d'origine\n\n"
        "Indicateur de statut En ligne\n\nEn ligne\n\n"
        "Cette publication vous intéresse-t-elle ?\n\nElle m’intéresse\n\n"
        "Suggestions Partagé avec : Public\n\n+5\n\n1 j\n\nVoir 2 réponses\n\n"
        "Commenter en tant que Ait Kheddache\n\n"
        "#### Play and Enjoy DZ Les comptes avec un badge Vérifié ont été authentifiés.\n\n"
        "كيف تجعل الذكاء الاصطناعي يتحكم في المتصفح تلقائياً؟\n\n"
        "En voir plus\n\n123\n\n4\n\n9\n\n23\n\n1"
    )
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        cap_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/reel/1151510117360660",
                "title": "Facebook",
                "text": raw_social,
                "is_video_page": True,
            },
        )
    assert cap_resp.status_code == 200
    det = test_client.get(f"/api/captures/{cap_resp.json()['capture_id']}").json()
    stored_txt = det["full_text"]
    assert "## lokopic" in stored_txt
    assert "#### Play and Enjoy DZ" in stored_txt
    assert "كيف تجعل الذكاء الاصطناعي" in stored_txt
    assert "Créer une publication" not in stored_txt
    assert "### Stories" not in stored_txt
    assert "Publications du Fil" not in stored_txt
    assert "### Reels" not in stored_txt
    assert "Suivi(e)" not in stored_txt
    assert "En voir plus" not in stored_txt
    assert "Indicateur de statut" not in stored_txt
    assert "Cette publication vous intéresse-t-elle" not in stored_txt
    assert "Suggestions Partagé avec" not in stored_txt
    assert "badge Vérifié" not in stored_txt
    assert "Commenter en tant que" not in stored_txt
    assert "\n345\n" not in f"\n{stored_txt}\n"
    assert "[Synthèse structurée]" not in stored_txt

    # 3. Enabling ai_structuring_enabled runs optional LLM structuring on capture
    upd = test_client.post("/api/settings", json={"ai_structuring_enabled": True})
    assert upd.status_code == 200
    assert upd.json()["settings"]["ai_structuring_enabled"] is True

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch(
            "main.structure_page_text_llm",
            new=AsyncMock(return_value="• Sujet / Titre : Automatisation navigateur par IA\n• Description : Tutoriel vidéo."),
        ),
    ):
        cap2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/reel/9988776655",
                "title": "Facebook",
                "text": "Tutoriel complet sur l'automatisation du navigateur avec l'intelligence artificielle locale.",
                "is_video_page": True,
            },
        )
    assert cap2.status_code == 200
    det2 = test_client.get(f"/api/captures/{cap2.json()['capture_id']}").json()
    assert "[Synthèse structurée]" in det2["full_text"]
    assert "Automatisation navigateur par IA" in det2["full_text"]


def test_openai_v1_relay_for_external_extensions(client, tmp_path: Path):
    test_client, _storage = client
    import local_engine
    import zipfile

    state = main.get_state()
    sample_zip = tmp_path / "llama_v1.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ" + b"\x00" * 1024)
    state.engine._extract_engine_zip(sample_zip)

    # Install bge-m3 (embedding) + LFM3-VL-2B (vlm/chat fallback)
    for mid in ("bge-m3", "LFM3-VL-2B"):
        spec = local_engine.MODEL_BY_ID[mid]
        mf = state.engine.model_file_path(spec)
        mf.parent.mkdir(parents=True, exist_ok=True)
        mf.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024 + 16))
        mm = state.engine.mmproj_file_path(spec)
        if mm is not None:
            mm.write_bytes(b"MMPROJ" + b"\x00" * (1024 * 1024 + 16))

    # 1. /v1/models lists generation model first so external "Auto" picks LFM3-VL-2B (not bge-m3)
    with patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}):
        m_resp = test_client.get("/v1/models")
        assert m_resp.status_code == 200
        ids = [m["id"] for m in m_resp.json()["data"]]
        assert ids[0] == "LFM3-VL-2B"
        assert "bge-m3" in ids

    # 2. /v1/chat/completions relays to built-in gen port and shares the single loaded model
    seen_req = {}

    class FakeResp:
        status_code = 200
        content = b'{"choices":[{"message":{"role":"assistant","content":"Resume OK"}}]}'
        headers = {"content-type": "application/json"}

    class FakeClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url, json=None):
            seen_req["url"] = url
            seen_req["json"] = json
            return FakeResp()

    with (
        patch("main.list_models", return_value={"connected": False, "models": [], "error": "offline"}),
        patch.object(state.engine, "ensure_model_running", new=AsyncMock(return_value="http://127.0.0.1:8767")),
        patch("main.httpx.AsyncClient", FakeClient),
    ):
        c_resp = test_client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Résume"}]},
        )
        assert c_resp.status_code == 200
        assert c_resp.json()["choices"][0]["message"]["content"] == "Resume OK"
        assert seen_req["url"] == "http://127.0.0.1:8767/v1/chat/completions"
        assert seen_req["json"]["model"] == "LFM3-VL-2B"


def test_performance_optimizations_cache_and_smart_gating(client):
    test_client, _storage = client
    import lmstudio_client

    # 1. Fast loopback helper & LFM3/Qwen3 fast thinking payload
    assert lmstudio_client._fast_loopback_url("http://localhost:1234/") == "http://127.0.0.1:1234"
    hinted_lfm = lmstudio_client._apply_fast_thinking_hint(
        [{"role": "user", "content": "Résume"}], "LFM3-VL-2B", True
    )
    assert hinted_lfm[0]["content"].endswith("/no_think")
    body_8767 = lmstudio_client._build_chat_payload(
        "http://127.0.0.1:8767",
        "LFM3-VL-2B",
        [{"role": "user", "content": "Test"}],
        temperature=0.1,
        max_tokens=120,
        fast_mode=True,
    )
    assert body_8767.get("chat_template_kwargs") == {"enable_thinking": False}

    # 2. Vector cache builds once, serves repeated search, and invalidates on capture/reset
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    test_client.post("/api/settings", json={"embedding_model": "bge-m3"})
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        test_client.post(
            "/api/capture",
            json={
                "url": "https://ar.example/post",
                "title": "منشور تقني",
                "text": "شرح الذكاء الاصطناعي المحلي بالعربية.",
            },
        )
        test_client.post(
            "/api/capture",
            json={
                "url": "https://fr.example/guide",
                "title": "Guide intelligence artificielle locale",
                "text": "Guide complet sur l'intelligence artificielle locale avec Flashback.",
            },
        )

    state = main.get_state()
    assert len(state.db._vec_cache) == 0

    # 3. With multiple languages in DB, LLM query expansion runs to translate queries across languages
    with (
        patch("main.get_single_embedding", new=AsyncMock(return_value=vec)),
        patch("main.list_models", return_value={"connected": True, "models": ["qwen3-8b"], "error": None}),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=["local artificial intelligence", "الذكاء الاصطناعي المحلي"])) as mock_exp,
        patch("main._embed_batch", new=AsyncMock(return_value=([vec, vec], "bge-m3"))),
    ):
        s_resp = test_client.post(
            "/api/search",
            json={"query": "intelligence artificielle locale", "multilingual": True},
        )
        assert s_resp.status_code == 200
        assert len(s_resp.json()["results"]) >= 1
        mock_exp.assert_called_once()

    assert ("bge-m3", 4) in state.db._vec_cache
    test_client.post("/api/reset")
    assert len(state.db._vec_cache) == 0


def test_structured_vlm_image_analysis_format_and_no_duplicate_tag(client):
    test_client, _storage = client
    import lmstudio_client

    img_b64 = _make_sample_jpeg_b64(640, 360)
    structured_vlm = (
        "[Synthèse structurée]\n"
        "• Sujet / Titre : Coucher de soleil sur la mer\n"
        "• Description : Soleil orange se couchant à l'horizon.\n"
        "• Contexte & Mots-clés : paysage, mer, soleil, orange, soir\n\n"
        "[Description visuelle] :\n"
        "Contexte de l'image : Vue côtière calme avec reflets dorés sur l'eau."
    )

    # 1. Verify prompt asks for the exact requested structure
    captured_prompts = []

    async def fake_chat(_url, messages, _model, **_kwargs):
        for part in messages[0]["content"]:
            if part.get("type") == "text":
                captured_prompts.append(part["text"])
        return f"```text\n{structured_vlm}\n```"

    import asyncio

    with patch("lmstudio_client.chat_completion", side_effect=fake_chat):
        out = asyncio.run(
            lmstudio_client.describe_web_image_vlm(
                "http://127.0.0.1:1234",
                img_b64,
                "Photo Mer",
                "https://example.com/photo",
                "LFM3-VL-2B",
            )
        )
    assert out == structured_vlm
    assert "[Synthèse structurée]" in captured_prompts[0]
    assert "• Sujet / Titre :" in captured_prompts[0]
    assert "• Description :" in captured_prompts[0]
    assert "• Contexte & Mots-clés :" in captured_prompts[0]
    assert "[Description visuelle] :" in captured_prompts[0]
    assert "Contexte de l'image :" in captured_prompts[0]

    # 2. Verify storing structured VLM on capture does not duplicate [Description visuelle]
    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "LFM3-VL-2B"})
    vec = np.ones(4, dtype=np.float32)
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch("main.describe_web_image_vlm", new=AsyncMock(return_value=structured_vlm)),
        patch("main.get_embeddings", new=AsyncMock(return_value=[vec])),
    ):
        cap_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/sunset.jpg",
                "title": "Sunset",
                "text": "",
                "image_base64": img_b64,
            },
        )
        assert cap_resp.status_code == 200
        cap_id = cap_resp.json()["capture_id"]

    detail = test_client.get(f"/api/captures/{cap_id}").json()
    assert detail["full_text"].count("[Description visuelle]") == 1
    assert "[Synthèse structurée]" in detail["full_text"]
    assert "Contexte de l'image :" in detail["full_text"]


def test_youtube_browser_transcript_error_no_spam_and_structured_frame_vlm(client):
    test_client, _storage = client
    import asyncio
    import lmstudio_client

    img_b64 = _make_sample_jpeg_b64(640, 360)
    vec = np.ones(4, dtype=np.float32)

    # 1. Browser-extracted transcript_segments bypasses Python API and indexes directly
    with (
        patch("main.fetch_and_chunk_transcript") as mock_fetch,
        patch("main.get_embeddings", new=AsyncMock(return_value=[vec, vec])),
    ):
        resp = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "browserVid1",
                "title": "Video With Browser Subs",
                "url": "https://www.youtube.com/watch?v=browserVid1",
                "image_base64": img_b64,
                "transcript_language": "fr",
                "transcript_segments": [
                    {"text": "Bonjour et bienvenue", "start": 0.0},
                    {"text": "Suite apres 45 secondes", "start": 48.0},
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "transcript"
        assert body["chunks_count"] == 2
        mock_fetch.assert_not_called()

    # 2. A youtube_frame for a video that already has a transcript is ignored
    frame_resp = test_client.post(
        "/api/capture",
        json={
            "source_type": "youtube_frame",
            "video_id": "browserVid1",
            "title": "Video With Browser Subs",
            "url": "https://www.youtube.com/watch?v=browserVid1&t=15s",
            "timestamp_sec": 15,
            "image_base64": img_b64,
        },
    )
    assert frame_resp.status_code == 200
    assert frame_resp.json()["status"] == "transcript_exists"

    # 3. Transient fetch error returns mode='error' instead of spamming mode='frames'
    with (
        patch("main.fetch_and_chunk_transcript", return_value=None),
        patch("main.get_last_transcript_status", return_value="error"),
        patch("main.get_last_transcript_error", return_value="RequestBlocked: 429"),
    ):
        err_resp = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "blockedVid1",
                "title": "Rate Limited Video",
                "url": "https://www.youtube.com/watch?v=blockedVid1",
            },
        )
        assert err_resp.status_code == 200
        assert err_resp.json()["mode"] == "error"
        assert "RequestBlocked" in err_resp.json()["reason"]

    # 4. describe_frame_vlm uses the structured format
    captured = []

    async def fake_chat(_url, messages, _model, **_kwargs):
        for part in messages[0]["content"]:
            if part.get("type") == "text":
                captured.append(part["text"])
        return "[Synthèse structurée]\n• Sujet / Titre : Demo\n\n[Description visuelle] :\nContexte de l'image : Test."

    with patch("lmstudio_client.chat_completion", side_effect=fake_chat):
        out = asyncio.run(
            lmstudio_client.describe_frame_vlm(
                "http://127.0.0.1:1234", img_b64, "Demo", 90, "LFM3-VL-2B"
            )
        )
    assert out is not None
    assert "[Synthèse structurée]" in captured[0]
    assert "[Description visuelle] :" in captured[0]
    assert "Contexte de l'image :" in captured[0]


def test_youtube_single_card_merging_caption_append_and_dedup(client):
    test_client, _storage = client
    import main

    img1 = _make_sample_jpeg_b64(640, 360)
    img2 = _make_sample_jpeg_b64(640, 361)
    vec = np.ones(4, dtype=np.float32)

    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "LFM3-VL-2B"})

    # 1. Two frames from the same video_id must stay in ONE single card
    with (
        patch("main.describe_frame_vlm", new=AsyncMock(side_effect=["Première scène.", "Deuxième scène."])),
        patch("main.get_single_embedding", new=AsyncMock(return_value=vec)),
    ):
        r1 = test_client.post(
            "/api/capture",
            json={
                "source_type": "youtube_frame",
                "video_id": "QZG6gpy7ZKA",
                "title": "Olares RTX 5090",
                "url": "https://www.youtube.com/watch?v=QZG6gpy7ZKA&t=15s",
                "timestamp_sec": 15,
                "image_base64": img1,
            },
        )
        r2 = test_client.post(
            "/api/capture",
            json={
                "source_type": "youtube_frame",
                "video_id": "QZG6gpy7ZKA",
                "title": "Olares RTX 5090",
                "url": "https://www.youtube.com/watch?v=QZG6gpy7ZKA&t=30s",
                "timestamp_sec": 30,
                "image_base64": img2,
            },
        )
    assert r1.status_code == 200 and r2.status_code == 200
    cap_id = r1.json()["capture_id"]
    assert r2.json()["capture_id"] == cap_id

    # 2. Live DOM captions append into the SAME card
    with patch("main.get_single_embedding", new=AsyncMock(return_value=vec)):
        cap_app = test_client.post(
            "/api/youtube/caption-append",
            json={
                "video_id": "QZG6gpy7ZKA",
                "title": "Olares RTX 5090",
                "segments": [{"text": "Voici le cloud IA local.", "start": 45.0}],
            },
        )
    assert cap_app.status_code == 200
    assert cap_app.json()["capture_id"] == cap_id
    assert cap_app.json()["added_chunks"] == 1

    detail = test_client.get(f"/api/captures/{cap_id}").json()
    assert "Première scène." in detail["full_text"]
    assert "Deuxième scène." in detail["full_text"]
    assert "Voici le cloud IA local." in detail["full_text"]

    # 3. Legacy duplicate rows for the same video_id are merged by /api/youtube/dedup
    state = main.get_state()
    state.db.insert_capture_with_chunks(
        source_type="youtube_frame",
        url="https://www.youtube.com/watch?v=legacyDup99&t=10s",
        title="Legacy Video",
        full_text="Scene A",
        chunks_data=[{"chunk_text": "Scene A", "start_time": 10, "deep_link": "https://www.youtube.com/watch?v=legacyDup99&t=10s", "embedding": vec}],
        video_id="legacyDup99",
        timestamp_sec=10,
        content_hash="hash_a",
        embedding_model="nomic",
    )
    state.db.insert_capture_with_chunks(
        source_type="youtube_frame",
        url="https://www.youtube.com/watch?v=legacyDup99&t=25s",
        title="Legacy Video",
        full_text="Scene B",
        chunks_data=[{"chunk_text": "Scene B", "start_time": 25, "deep_link": "https://www.youtube.com/watch?v=legacyDup99&t=25s", "embedding": vec}],
        video_id="legacyDup99",
        timestamp_sec=25,
        content_hash="hash_b",
        embedding_model="nomic",
    )

    dedup_resp = test_client.post("/api/youtube/dedup")
    assert dedup_resp.status_code == 200
    assert dedup_resp.json()["merged_videos"] == 1
    assert dedup_resp.json()["removed_captures"] == 1

    search_resp = test_client.post("/api/search", json={"query": "Legacy Video", "type_filter": "youtube"})
    legacy_cards = [r for r in search_resp.json()["results"] if "Legacy Video" in r["title"]]
    assert len(legacy_cards) == 1


def test_social_feed_single_capture_click_through_and_dedup(client):
    test_client, _storage = client
    import main

    vec = np.ones(4, dtype=np.float32)

    # 1. Social feed captured once even if scroll text changes
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        f1 = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/?sk=h_chr",
                "title": "Facebook",
                "text": "Fil d'actualité initial avec publication A et publication B.",
            },
        )
        f2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/",
                "title": "Facebook",
                "text": "Fil d'actualité scrollé plus bas avec publication C et publication D.",
            },
        )
    assert f1.status_code == 200 and f2.status_code == 200
    assert f1.json()["status"] == "stored"
    assert f2.json()["status"] == "duplicate"
    assert f2.json()["capture_id"] == f1.json()["capture_id"]

    # 2. Clicking on a specific post/reel creates a new dedicated capture
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        post_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.facebook.com/reel/987654321",
                "title": "Reel Tech",
                "text": "Vidéo expliquant Flashback en détail.",
                "is_video_page": True,
            },
        )
    assert post_resp.status_code == 200
    assert post_resp.json()["status"] == "stored"
    assert post_resp.json()["capture_id"] != f1.json()["capture_id"]

    # 3. Legacy duplicate feed captures are cleaned up without touching clicked reels/posts
    state = main.get_state()
    state.db.insert_capture_with_chunks(
        source_type="web",
        url="https://www.instagram.com/",
        title="Instagram Feed 1",
        full_text="Feed 1",
        chunks_data=[{"chunk_text": "Feed 1", "deep_link": "https://www.instagram.com/", "embedding": vec}],
        content_hash="ig_feed_1",
        embedding_model="nomic",
    )
    state.db.insert_capture_with_chunks(
        source_type="web",
        url="https://www.instagram.com/",
        title="Instagram Feed 2",
        full_text="Feed 2",
        chunks_data=[{"chunk_text": "Feed 2", "deep_link": "https://www.instagram.com/", "embedding": vec}],
        content_hash="ig_feed_2",
        embedding_model="nomic",
    )
    dedup = test_client.post("/api/dedup")
    assert dedup.status_code == 200
    assert dedup.json()["removed_feed_captures"] >= 1

    # 4. Web / social post duplicate canonical_url captures are also merged by /api/dedup
    state.db.insert_capture_with_chunks(
        source_type="web",
        url="https://github.com/chemce/Flashback",
        title="Flashback Repo",
        full_text="Old text",
        chunks_data=[{"chunk_text": "Old text", "deep_link": "https://github.com/chemce/Flashback", "embedding": vec}],
        content_hash="gh_old",
        embedding_model="nomic",
    )
    state.db.insert_capture_with_chunks(
        source_type="web",
        url="https://github.com/chemce/Flashback",
        title="Flashback Repo",
        full_text="Newer and richer text description",
        chunks_data=[{"chunk_text": "Newer and richer text description", "deep_link": "https://github.com/chemce/Flashback", "embedding": vec}],
        content_hash="gh_new",
        embedding_model="nomic",
    )
    dedup2 = test_client.post("/api/dedup")
    assert dedup2.status_code == 200
    assert dedup2.json()["removed_web_captures"] >= 1
    assert dedup2.json()["total_removed"] >= 1

    # 5. Playing a video inside a social feed (video_key) captures ONCE and is kept by /api/dedup
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        v1 = test_client.post(
            "/api/capture",
            json={
                "source_type": "video",
                "url": "https://www.facebook.com/",
                "title": "Vidéo du fil Facebook",
                "text": "Post vidéo intéressant dans le fil",
                "is_video_page": True,
                "video_key": "facebook.com::vid_abc_123",
            },
        )
        v2 = test_client.post(
            "/api/capture",
            json={
                "source_type": "video",
                "url": "https://www.facebook.com/",
                "title": "Vidéo du fil Facebook",
                "text": "Post vidéo intéressant dans le fil",
                "is_video_page": True,
                "video_key": "facebook.com::vid_abc_123",
            },
        )
    assert v1.status_code == 200 and v2.status_code == 200
    assert v1.json()["status"] == "stored"
    assert v2.json()["status"] == "duplicate"
    assert v2.json()["capture_id"] == v1.json()["capture_id"]
    assert v1.json()["capture_id"] != f1.json()["capture_id"]

    dedup3 = test_client.post("/api/dedup")
    assert dedup3.status_code == 200
    assert test_client.get(f"/api/captures/{v1.json()['capture_id']}").status_code == 200


def test_social_photo_post_keeps_full_description_at_top(client):
    test_client, _storage = client
    img_b64 = _make_sample_jpeg_b64(1280, 720)
    full_post = (
        "🚨 متصفح بحجم صورة تقريبًا... وفيه كل ده؟! 🔥 😳\n\n"
        "مطور قرر يبني متصفح ويب باستخدام Rust، والنتيجة تطبيق حجمه أقل من 1 ميجابايت فقط! 🤯\n\n"
        "اسمه Madify، وهو متصفح خفيف لنظام Windows 10 و11، ويأتي بمجموعة مميزات مثيرة للاهتمام:\n\n"
        "🔹 حجم التطبيق أقل من 1 MB.\n\n"
        "🔹 12 سمة لونية لتخصيص الواجهة."
    )
    noisy_payload = (
        f"{full_post}\n\n"
        "Compte vérifié\n\n"
        "1 h ·\n\n"
        "·\n\n"
        "12 commentaires\n\n"
        "Écrire un commentaire…"
    )

    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "qwen2.5-vl"})
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["qwen2.5-vl"], "error": None}),
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
        patch(
            "main.describe_web_image_vlm",
            new=AsyncMock(
                return_value="[Synthèse structurée]\n• Sujet / Titre : Madify\n\n[Description visuelle] :\nPage GitHub du navigateur."
            ),
        ),
    ):
        resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "web",
                "url": "https://www.facebook.com/photo?fbid=122200308860625049&set=a.122096671688625049",
                "title": "Facebook",
                "text": noisy_payload,
                "image_base64": img_b64,
                "is_image_page": True,
            },
        )
    assert resp.status_code == 200
    assert resp.json()["vlm_used"] is True
    detail = test_client.get(f"/api/captures/{resp.json()['capture_id']}").json()
    stored = detail["full_text"]
    assert stored.startswith(full_post)
    assert "Compte vérifié" not in stored
    assert "12 commentaires" not in stored
    assert "Écrire un commentaire" not in stored
    assert "[Description visuelle]" in stored


def test_vlm_video_global_context_and_rich_keywords(client):
    test_client, _storage = client
    import lmstudio_client

    img_b64 = _make_sample_jpeg_b64(640, 360)
    captured_prompts: list[str] = []

    async def fake_chat(_url, messages, _model, **_kwargs):
        content = messages[0]["content"]
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    captured_prompts.append(part["text"])
        else:
            captured_prompts.append(content)
        return (
            "[Synthèse structurée]\n"
            "• Sujet / Titre : Jeu vidéo Valorant — Cinématique lore trahison\n"
            "• Contexte global : Vidéo consacrée au jeu vidéo FPS compétitif Valorant et à son histoire.\n"
            "• Description : Scène narrative autour d'une horloge symbolisant le temps et la trahison.\n"
            "• Contexte & Mots-clés : jeu vidéo, FPS, gaming, Riot Games, Valorant, lore, cinématique, "
            "trahison, horloge, temps, mystère, agent, histoire\n\n"
            "[Description visuelle] :\n"
            "Contexte de l'image : Scène sombre issue du jeu vidéo Valorant montrant une horloge centrale."
        )

    # 1. describe_frame_vlm enforces global context + 12-20 keywords starting with main domain
    with patch("lmstudio_client.chat_completion", side_effect=fake_chat):
        frame_out = asyncio.run(
            lmstudio_client.describe_frame_vlm(
                "http://127.0.0.1:1234",
                img_b64,
                "Valorant Lore - La Trahison",
                120,
                "LFM3-VL-2B",
            )
        )
    assert frame_out is not None
    assert "• Contexte global :" in captured_prompts[-1]
    assert "12 à 20 mots-clés" in captured_prompts[-1]
    assert "jeu vidéo" in captured_prompts[-1].lower()

    # 2. describe_web_image_vlm receives video context_text & is_video=True during /api/capture
    test_client.post("/api/settings", json={"vlm_enabled": True, "vlm_model": "LFM3-VL-2B"})
    seen_calls: list[dict] = []

    async def spy_web_vlm(_url, _img, title, url, _model, **kwargs):
        seen_calls.append({"title": title, "url": url, **kwargs})
        return "[Synthèse structurée]\n• Sujet / Titre : Valorant\n\n[Description visuelle] :\nContexte de l'image : Jeu vidéo."

    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch("main.describe_web_image_vlm", side_effect=spy_web_vlm),
        patch("main.get_embeddings", side_effect=LMStudioError("offline")),
    ):
        resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "video",
                "url": "https://www.facebook.com/reel/555666777",
                "title": "Facebook",
                "text": "Analyse complète du nouveau trailer du jeu vidéo Valorant : trahison et mystère.",
                "image_base64": img_b64,
                "is_video_page": True,
            },
        )
    assert resp.status_code == 200
    assert len(seen_calls) == 1
    assert seen_calls[0]["is_video"] is True
    assert "Valorant" in seen_calls[0]["context_text"]

    # 3. _clean_vlm_context_excerpt strips prior VLM blocks before re-analyzing
    prior_full_text = (
        "Description originale du poste.\n\n"
        "[Synthèse structurée]\n• Sujet / Titre : Ancien\n\n[Description visuelle] :\nAncienne desc."
    )
    assert lmstudio_client._clean_vlm_context_excerpt(prior_full_text) == "Description originale du poste."

    # 4. describe_web_image_vlm embeds context_text & video instructions when is_video=True
    with patch("lmstudio_client.chat_completion", side_effect=fake_chat):
        asyncio.run(
            lmstudio_client.describe_web_image_vlm(
                "http://127.0.0.1:1234",
                img_b64,
                "Facebook",
                "https://www.facebook.com/reel/555666777",
                "LFM3-VL-2B",
                context_text=prior_full_text,
                is_video=True,
            )
        )
    assert "Description originale du poste." in captured_prompts[-1]
    assert "Ancienne desc." not in captured_prompts[-1]
    assert "de la vidéo" in captured_prompts[-1]
    assert "• Contexte global :" in captured_prompts[-1]

    # 5. structure_page_text_llm includes Contexte global and 12-20 keywords in original language
    with patch("lmstudio_client.chat_completion", side_effect=fake_chat):
        asyncio.run(
            lmstudio_client.structure_page_text_llm(
                "http://127.0.0.1:1234",
                "qwen3-8b",
                "Valorant Lore",
                "https://www.youtube.com/watch?v=abc",
                "Vidéo sur le jeu vidéo Valorant et l'histoire cachée autour de l'horloge et de la trahison.",
            )
        )
    assert "• Contexte global :" in captured_prompts[-1]
    assert "12 à 20 mots-clés" in captured_prompts[-1]
    assert "MÊME LANGUE" in captured_prompts[-1]
    assert "MÊME LANGUE" in captured_prompts[-1]


def test_embed_ubatch_flag_and_http_400_fallback(tmp_path: Path):
    import httpx
    import lmstudio_client
    import local_engine
    import zipfile

    # 1. local_engine launches embed llama-server with -b 4096 -ub 4096 so long chunks > 512 tokens succeed
    eng = local_engine.LocalEngineManager(tmp_path)
    sample_zip = tmp_path / "llama_embed.zip"
    with zipfile.ZipFile(sample_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ" + b"\x00" * 1024)
    eng._extract_engine_zip(sample_zip)

    spec = local_engine.MODEL_BY_ID["bge-m3"]
    mf = eng.model_file_path(spec)
    mf.parent.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024 + 16))

    launched_cmds: list[list[str]] = []

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, _timeout=None):
            return 0

        def kill(self):
            pass

    def fake_popen(cmd, **_kw):
        launched_cmds.append(list(cmd))
        return FakeProc()

    with (
        patch("local_engine.subprocess.Popen", side_effect=fake_popen),
        patch.object(eng, "_wait_server_ready", new=AsyncMock(return_value=None)),
    ):
        url = asyncio.run(eng.ensure_model_running("embed", "bge-m3"))
    assert url == "http://127.0.0.1:8766"
    assert launched_cmds
    cmd = launched_cmds[0]
    assert "--embeddings" in cmd
    assert "-b" in cmd and cmd[cmd.index("-b") + 1] == "4096"
    assert "-ub" in cmd and cmd[cmd.index("-ub") + 1] == "4096"

    # 2. get_embeddings recovers from HTTP 400 (oversized item) by splitting batch & shrinking item
    seen_inputs: list[list[str]] = []

    class FakeEmbedClient:
        async def post(self, url_arg, json=None, **_kw):
            batch = (json or {}).get("input") or []
            seen_inputs.append(list(batch))
            req = httpx.Request("POST", url_arg)
            if any(len(x) > 2200 for x in batch):
                return httpx.Response(
                    400,
                    json={"error": "input is too large to process"},
                    request=req,
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]}
                        for idx in range(len(batch))
                    ]
                },
                request=req,
            )

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_ctx(_timeout):
        yield FakeEmbedClient(), False

    with patch("lmstudio_client._http_client_ctx", side_effect=fake_ctx):
        vecs = asyncio.run(
            lmstudio_client.get_embeddings(
                "http://127.0.0.1:8766",
                ["court texte valide", "x" * 3500, "autre texte valide"],
                "bge-m3",
                batch_size=16,
            )
        )
    assert len(vecs) == 3
    assert all(v.shape == (4,) for v in vecs)
    assert any(len(b) == 1 and len(b[0]) <= 2000 for b in seen_inputs)


def test_youtube_transcript_auto_structures_when_enabled_and_vlm_no_echo(client):
    test_client, _storage = client
    import lmstudio_client

    img_b64 = _make_sample_jpeg_b64(640, 360)
    vec = np.ones(4, dtype=np.float32)

    # 1. Enable ai_structuring_enabled -> YouTube transcript capture runs structure_page_text_llm automatically
    test_client.post("/api/settings", json={"ai_structuring_enabled": True})
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch("main.get_embeddings", new=AsyncMock(return_value=[vec, vec])),
        patch(
            "main.structure_page_text_llm",
            new=AsyncMock(
                return_value=(
                    "[Synthèse structurée]\n"
                    "• Sujet / Titre : Linux sur smartphone OnePlus 6\n"
                    "• Contexte global : Tutoriel système d'exploitation mobile alternatif sous Linux.\n"
                    "• Description : Installation de /e/OS sur un ancien téléphone.\n"
                    "• Contexte & Mots-clés : système d'exploitation, Linux, Android, /e/OS, OnePlus 6, tutoriel"
                )
            ),
        ),
    ):
        resp = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "ytStruct01",
                "title": "Linux sur un vieux smartphone",
                "url": "https://www.youtube.com/watch?v=ytStruct01",
                "image_base64": img_b64,
                "transcript_language": "fr",
                "transcript_segments": [
                    {
                        "text": "Bonjour à tous, aujourd'hui je vous montre comment installer /e/OS basé sur Linux sur un OnePlus 6.",
                        "start": 0.0,
                    },
                ],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "transcript"
    assert body["chunks_count"] == 2  # structured summary chunk + transcript chunk
    detail = test_client.get(f"/api/captures/{body['capture_id']}").json()
    assert detail["full_text"].startswith("[Synthèse structurée]\n• Sujet / Titre : Linux sur smartphone OnePlus 6")
    assert detail["full_text"].count("[Synthèse structurée]") == 1
    assert "[00:00] Bonjour à tous" in detail["full_text"]

    # 2. _sanitize_vlm_output strips echoed prompt context lines & prompt puts source before format template
    echoed = (
        "[Synthèse structurée]\n"
        "• Sujet / Titre : Demo\n\n"
        "[Description visuelle] :\n"
        "Contexte de l'image : Personne devant un micro.\n\n"
        "Page source : « Demo » (https://example.com).\n"
        "Règle essentielle : ne pas répéter."
    )
    sanitized = lmstudio_client._sanitize_vlm_output(echoed)
    assert sanitized is not None
    assert "Page source :" not in sanitized
    assert "Règle essentielle :" not in sanitized
    assert sanitized.endswith("Contexte de l'image : Personne devant un micro.")

    captured_prompt = []

    async def capture_prompt(_url, messages, _model, **_kw):
        for p in messages[0]["content"]:
            if p.get("type") == "text":
                captured_prompt.append(p["text"])
        return echoed

    with patch("lmstudio_client.chat_completion", side_effect=capture_prompt):
        out = asyncio.run(
            lmstudio_client.describe_web_image_vlm(
                "http://127.0.0.1:1234",
                img_b64,
                "Demo",
                "https://example.com",
                "LFM3-VL-2B",
                context_text="Contexte test",
                is_video=True,
            )
        )
    assert out is not None and "Page source :" not in out
    assert captured_prompt[0].index("Page source :") < captured_prompt[0].index("[Synthèse structurée]")


def test_batch_structure_all_database_with_llm(client):
    test_client, _storage = client
    vec = np.ones(4, dtype=np.float32)

    # 1. Capture a YouTube transcript and a web page with ai_structuring_enabled=False
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        yt_resp = test_client.post(
            "/api/youtube/check",
            json={
                "video_id": "batchYt01",
                "title": "Valorant Lore Episode 1",
                "url": "https://www.youtube.com/watch?v=batchYt01",
                "transcript_language": "fr",
                "transcript_segments": [
                    {
                        "text": "Analyse complète du jeu vidéo Valorant, du lore, des agents et de l'histoire cachée.",
                        "start": 0.0,
                    },
                ],
            },
        )
        web_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/valorant-guide",
                "title": "Guide Valorant",
                "text": "Guide complet du jeu vidéo FPS Valorant : agents, cartes, stratégies et classement.",
            },
        )
        already_resp = test_client.post(
            "/api/capture",
            json={
                "url": "https://example.com/already-structured",
                "title": "Déjà structuré",
                "text": "[Synthèse structurée]\n• Sujet / Titre : Déjà fait\n\nContenu détaillé de l'article déjà structuré précédemment.",
            },
        )
    assert yt_resp.status_code == 200 and web_resp.status_code == 200 and already_resp.status_code == 200
    yt_id = yt_resp.json()["capture_id"]
    web_id = web_resp.json()["capture_id"]

    # 2. Trigger POST /api/structure-all -> structures only the 2 unstructured captures
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch(
            "main.structure_page_text_llm",
            new=AsyncMock(
                return_value=(
                    "• Sujet / Titre : Jeu vidéo Valorant\n"
                    "• Contexte global : Contenu consacré au jeu vidéo FPS compétitif Valorant.\n"
                    "• Description : Présentation détaillée du jeu.\n"
                    "• Contexte & Mots-clés : jeu vidéo, FPS, gaming, Valorant, Riot Games"
                )
            ),
        ),
        patch("main.get_single_embedding", new=AsyncMock(return_value=vec)),
    ):
        st_resp = test_client.post("/api/structure-all")
        assert st_resp.status_code == 200
        assert st_resp.json()["status"] == "started"
        assert st_resp.json()["reindex"]["mode"] == "structure"
        assert st_resp.json()["reindex"]["total"] == 2

        for _ in range(30):
            st = test_client.get("/api/reindex/status").json()
            if not st["running"]:
                break
            time.sleep(0.05)

    assert st["done"] == 2
    assert st["errors"] == 0

    for cid, expected_fragment in (
        (yt_id, "[00:00] Analyse complète"),
        (web_id, "Guide complet du jeu vidéo FPS Valorant"),
    ):
        det = test_client.get(f"/api/captures/{cid}").json()
        assert det["full_text"].startswith("[Synthèse structurée]\n• Sujet / Titre : Jeu vidéo Valorant")
        assert expected_fragment in det["full_text"]

    # 3. Calling /api/structure-all again finds nothing left to do
    with patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}):
        again = test_client.post("/api/structure-all")
        assert again.status_code == 200
        assert again.json()["status"] == "nothing_to_do"


def test_search_singular_plural_and_typo_with_existing_exact_hits(client):
    test_client, _storage = client

    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        # 3 unrelated pages containing exact singular "serveur" so fts_and_hits >= 3
        for idx in range(3):
            test_client.post(
                "/api/capture",
                json={
                    "url": f"https://docs.local/server-{idx}",
                    "title": f"Config {idx}",
                    "text": f"Démarrer le serveur local numéro {idx} sur le port 8765.",
                },
            )
        # Target video mentioning only plural "serveurs"
        vid_resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "video",
                "url": "https://www.youtube.com/watch?v=srvPlural01",
                "title": "Problème de ping en Algérie",
                "text": "Discussion sur les serveurs de jeux vidéo en Afrique du Nord et le ping.",
                "is_video_page": True,
            },
        )
    assert vid_resp.status_code == 200
    vid_id = vid_resp.json()["capture_id"]

    with patch("main.get_single_embedding", return_value=None):
        # 1. Singular "serveur" finds the plural "serveurs" video despite >= 3 singular hits
        s_sing = test_client.post("/api/search", json={"query": "serveur", "multilingual": False}).json()
        assert any(r["capture_id"] == vid_id for r in s_sing["results"])

        # 2. Plural "serveurs" also finds singular "serveur" pages
        s_plur = test_client.post("/api/search", json={"query": "serveurs", "multilingual": False}).json()
        assert len(s_plur["results"]) == 4

        # 3. Typo "servuer" finds "serveurs" / "serveur" via fuzzy matching
        s_typo = test_client.post("/api/search", json={"query": "servuer", "multilingual": False}).json()
        assert any(r["capture_id"] == vid_id for r in s_typo["results"])


def test_ai_structuring_cleans_noise_and_replaces_raw_text(client):
    test_client, _storage = client
    vec = np.ones(4, dtype=np.float32)

    # 1. clean_noise_text immediately strips YouTube view+date lines and GitHub table headers
    raw_yt_github = (
        "6,3 k il y a 1 j\n"
        "### Claude Code gratuit et illimité (tourne sur votre ordinateur)\n"
        "Cedric Oden IA\n"
        "203 k il y a 1 m.\n"
        "Name\n"
        "Last commit message\n"
        "Last commit date\n"
        "7 Commits\n"
        "Folders and files\n"
        "backend"
    )
    cleaned_immediate = database.clean_noise_text(raw_yt_github)
    assert "6,3 k il y a 1 j" not in cleaned_immediate
    assert "203 k il y a 1 m." not in cleaned_immediate
    assert "Last commit message" not in cleaned_immediate
    assert "7 Commits" not in cleaned_immediate
    assert "Claude Code gratuit et illimité" in cleaned_immediate

    # 2. Batch /api/structure-all replaces noisy raw text with [Texte nettoyé] while keeping [Description visuelle]
    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        cap = test_client.post(
            "/api/capture",
            json={
                "url": "https://www.youtube.com/",
                "title": "YouTube",
                "text": "123 likes\n\n### Claude Code gratuit et illimité\n\nCedric Oden IA\n\nSuper commentaire inutile",
            },
        )
    assert cap.status_code == 200
    cid = cap.json()["capture_id"]

    llm_cleaned = (
        "[Synthèse structurée]\n"
        "• Sujet / Titre : Vidéos IA et programmation locale\n"
        "• Contexte global : Fil YouTube consacré au développement et à l'IA locale.\n"
        "• Description : Sélection de vidéos sur Claude Code.\n"
        "• Contexte & Mots-clés : IA, programmation, YouTube, Claude Code\n\n"
        "[Texte nettoyé]\n"
        "### Claude Code gratuit et illimité — Cedric Oden IA"
    )
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch("main.structure_page_text_llm", new=AsyncMock(return_value=llm_cleaned)),
        patch("main.get_embeddings", new=AsyncMock(return_value=[vec])),
    ):
        r = test_client.post("/api/structure-all")
        assert r.status_code == 200
        for _ in range(30):
            st = test_client.get("/api/reindex/status").json()
            if not st["running"]:
                break
            time.sleep(0.05)

    det = test_client.get(f"/api/captures/{cid}").json()
    assert "[Texte nettoyé]" in det["full_text"]
    assert "Claude Code gratuit et illimité" in det["full_text"]
    assert "Super commentaire inutile" not in det["full_text"]
    assert "123 likes" not in det["full_text"]


def test_youtube_transcript_prefers_original_spoken_language():
    import youtube_handler

    class FakeTrack:
        def __init__(self, lang: str, is_generated: bool, text: str):
            self.language_code = lang
            self.is_generated = is_generated
            self._text = text

        def fetch(self):
            return [{"text": self._text, "start": 0.0}]

    class FakeList(list):
        def find_transcript(self, langs):
            for lang in langs:
                for t in self:
                    if t.language_code == lang:
                        return t
            raise Exception("not found")

    # 1. Single ASR track video (Arabic 'ar' + English manual) -> picks Arabic!
    fake_tracks = FakeList(
        [
            FakeTrack("en", False, "Peace be upon you"),
            FakeTrack("ar", True, "السلام عليكم شرح برنامج Rusty Files"),
        ]
    )

    class FakeApi:
        def list(self, _vid):
            return fake_tracks

    with patch("youtube_handler.YouTubeTranscriptApi", return_value=FakeApi()):
        res = youtube_handler.fetch_and_chunk_transcript("NXYlHJyA63I")
    assert res is not None
    assert res["language"] == "ar"
    assert "السلام عليكم" in res["full_text"]

    # 2. Auto-dubbed video with 21 generated tracks ('ar' alphabetically first, 'en' original via audioTracks) -> picks English!
    dubbed_tracks = FakeList(
        [
            FakeTrack("ar", True, "مرحباً يا رفاق"),
            FakeTrack("bn", True, "হ্যালো"),
            FakeTrack("en", True, "Hey guys, Bob here, checking out Wild OS"),
            FakeTrack("fr", True, "Salut les gars"),
        ]
    )

    class FakeDubbedApi:
        def list(self, _vid):
            return dubbed_tracks

    with (
        patch("youtube_handler.YouTubeTranscriptApi", return_value=FakeDubbedApi()),
        patch("youtube_handler._detect_youtube_original_lang", return_value="en"),
    ):
        res2 = youtube_handler.fetch_and_chunk_transcript("yqd8QlGLwgU")
    assert res2 is not None
    assert res2["language"] == "en"
    assert "Wild OS" in res2["full_text"]


def test_arabic_definite_article_al_matching_and_cross_lingual_ranking(client):
    test_client, _storage = client
    vec = np.ones(4, dtype=np.float32)

    with patch("main.get_embeddings", new=AsyncMock(return_value=[vec])):
        vid_resp = test_client.post(
            "/api/capture",
            json={
                "source_type": "youtube_transcript",
                "url": "https://www.youtube.com/watch?v=NXYlHJyA63I",
                "title": "شرح كامل | مدير ملفات احترافي لويندوز بميزات خرافية",
                "text": "[00:00] السلام عليكم في هذا الفيديو نشرح برنامج ادارة الملفات لويندوز.",
            },
        )
    assert vid_resp.status_code == 200
    vid_id = vid_resp.json()["capture_id"]

    # 1. Direct Arabic query with 'ال' ("مدير الملفات") matches title "مدير ملفات" strongly
    with patch("main.get_single_embedding", return_value=None):
        ar_res = test_client.post("/api/search", json={"query": "مدير الملفات", "multilingual": False}).json()
        assert len(ar_res["results"]) == 1
        assert ar_res["results"][0]["capture_id"] == vid_id
        assert ar_res["results"][0]["score"] >= 0.85

    # 2. Cross-lingual French query ("Gestionnaire de fichiers") expanded to "مدير الملفات" ranks the video high
    with (
        patch("main.list_models", return_value={"connected": True, "models": ["LFM3-VL-2B"], "error": None}),
        patch("main.get_single_embedding", return_value=vec),
        patch("main.expand_query_multilingual", new=AsyncMock(return_value=["file manager", "مدير الملفات"])),
        patch("main._embed_batch", new=AsyncMock(return_value=([vec, vec], "bge-m3"))),
    ):
        fr_res = test_client.post("/api/search", json={"query": "Gestionnaire de fichiers", "multilingual": True}).json()
        assert len(fr_res["results"]) >= 1
        assert fr_res["results"][0]["capture_id"] == vid_id
        assert fr_res["results"][0]["score"] >= 0.85


def _make_colored_jpeg_b64(color: tuple[int, int, int], stripe_color: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (320, 180), color=color)
    for x in range(40, 280):
        for y in range(60, 120):
            img.putpixel((x, y), stripe_color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_visual_image_search_ranks_matching_image_first(client):
    test_client, _storage = client
    blue_img = _make_colored_jpeg_b64((20, 60, 200), (250, 250, 250))
    orange_img = _make_colored_jpeg_b64((230, 90, 20), (15, 15, 15))

    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        r1 = test_client.post(
            "/api/capture",
            json={
                "url": "https://blue.example/page",
                "title": "Page Bleue",
                "text": "Contenu de la page bleue.",
                "image_base64": blue_img,
            },
        )
        r2 = test_client.post(
            "/api/capture",
            json={
                "url": "https://orange.example/page",
                "title": "Page Orange",
                "text": "Contenu de la page orange.",
                "image_base64": orange_img,
            },
        )
    assert r1.status_code == 200 and r2.status_code == 200
    blue_id = r1.json()["capture_id"]

    res = test_client.post("/api/search/image", json={"image_base64": blue_img})
    assert res.status_code == 200
    data = res.json()
    assert data["query_type"] == "visual"
    assert len(data["results"]) >= 1
    assert data["results"][0]["capture_id"] == blue_id
    assert data["results"][0]["score"] >= 0.85

    # Semantic VLM image search: uploading a ball image (where only "MINSA" is printed)
    # extracts "Ballon de volleyball" + keywords and finds a captured volleyball match
    # even when the word "MINSA" is absent and the thumbnails look visually different.
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        match_cap = test_client.post(
            "/api/capture",
            json={
                "source_type": "youtube_transcript",
                "url": "https://www.youtube.com/watch?v=volley123",
                "title": "Finale Championnat de Volleyball 2026 — Match complet",
                "text": "[00:00] Résumé du match de volleyball international et meilleurs points.",
                "image_base64": _make_colored_jpeg_b64((15, 20, 30), (35, 110, 45)),
            },
        )
    assert match_cap.status_code == 200
    volley_id = match_cap.json()["capture_id"]

    ball_img = _make_colored_jpeg_b64((250, 250, 250), (240, 200, 10))
    with (
        patch("main._resolve_vlm_endpoint", new=AsyncMock(return_value=("http://127.0.0.1:8767", "LFM3-VL-2B", True))),
        patch(
            "main.extract_image_search_query_vlm",
            new=AsyncMock(
                return_value={
                    "context": "Ballon de volleyball",
                    "keywords": ["volleyball", "match de volleyball", "sport", "Minsa"],
                }
            ),
        ),
        patch("main._extract_ocr_text", new=AsyncMock(return_value="MINSA SPORT")),
        patch("main.get_single_embedding", return_value=None),
    ):
        sem_img_res = test_client.post("/api/search/image", json={"image_base64": ball_img}).json()
        assert sem_img_res["vlm_used"] is True
        assert sem_img_res["vlm_context"] == "Ballon de volleyball"
        assert "volleyball" in sem_img_res["vlm_keywords"]
        assert len(sem_img_res["results"]) >= 1
        assert sem_img_res["results"][0]["capture_id"] == volley_id


def test_ocr_enrichment_settings_and_search(client):
    test_client, _storage = client
    import ocr_engine

    assert ocr_engine.clean_ocr_text("a\n\n  Hello   Flashback \nHello Flashback\n!") == "Hello Flashback"

    img_b64 = _make_sample_jpeg_b64(400, 225)
    with patch("main.get_embeddings", side_effect=LMStudioError("offline")):
        cap = test_client.post(
            "/api/capture",
            json={
                "url": "https://slide.example/demo",
                "title": "Diapositive Démo",
                "text": "Présentation visuelle sans texte brut complet.",
                "image_base64": img_b64,
            },
        )
    assert cap.status_code == 200
    cid = cap.json()["capture_id"]

    with (
        patch("main.extract_text_from_image_path", return_value="Architecture Quantique 2026"),
        patch("main.get_single_embedding", return_value=None),
    ):
        r = test_client.post("/api/ocr-enrich")
        assert r.status_code == 200
        for _ in range(30):
            st = test_client.get("/api/reindex/status").json()
            if not st["running"]:
                break
            time.sleep(0.05)

    det = test_client.get(f"/api/captures/{cid}").json()
    assert "[Texte image (OCR)]" in det["full_text"]
    assert "Architecture Quantique 2026" in det["full_text"]

    # OCR text is immediately searchable
    with patch("main.get_single_embedding", return_value=None):
        sr = test_client.post("/api/search", json={"query": "Quantique", "multilingual": False}).json()
        assert len(sr["results"]) == 1
        assert sr["results"][0]["capture_id"] == cid

    # Toggle ocr_enabled via /api/settings
    upd = test_client.post("/api/settings", json={"ocr_enabled": False}).json()
    assert upd["settings"]["ocr_enabled"] is False


def test_multibrowser_cors_and_app_updater(client):
    test_client, _storage = client
    import updater

    # CORS allows Firefox moz-extension:// and Chromium chrome-extension:// origins
    for origin in ("moz-extension://1234-abcd-5678", "chrome-extension://abcdefghijklmnop"):
        h = test_client.get("/api/health", headers={"Origin": origin})
        assert h.status_code == 200
        assert h.headers.get("access-control-allow-origin") == origin

    assert updater.is_newer_version("v0.7", "0.6") is True
    assert updater.is_newer_version("v0.6", "0.6") is False
    assert updater.is_newer_version("0.6.1", "0.6") is True

    class FakeReleaseResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "tag_name": "v0.7",
                "name": "Flashback v0.7",
                "body": "Next update",
                "html_url": "https://github.com/chemce/Flashback/releases/tag/v0.7",
                "assets": [
                    {
                        "name": "Flashback_Setup_v0.7.exe",
                        "size": 54000000,
                        "browser_download_url": "https://github.com/chemce/Flashback/releases/download/v0.7/Flashback_Setup_v0.7.exe",
                    }
                ],
            }

    class FakeClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            return FakeReleaseResp()

    with patch("updater.httpx.AsyncClient", FakeClient):
        up = test_client.get("/api/app-update?force=true").json()
        assert up["update_available"] is True
        assert up["latest_version"] == "0.7"
        assert up["asset_name"] == "Flashback_Setup_v0.7.exe"




















