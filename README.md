<img width="1000" height="563" alt="logo-1000" src="https://github.com/user-attachments/assets/fb4e46da-79ff-4bd2-822f-57ba302bd187" />

# Flashback v0.6 — Your Local, Intelligent Memory for Web Browsers

**Version:** `0.6`

**Flashback** is a 100% local, lightweight, privacy-first alternative to Windows Recall built for **Google Chrome** (and Chromium-based browsers: Edge, Brave, Opera, Vivaldi) as well as **Mozilla Firefox**.  
Your web pages, PDF documents, YouTube videos, and social videos (Facebook, Instagram, TikTok) are indexed locally on your Windows disk (SQLite + compressed JPEG thumbnails + extracted text) and queried with hybrid search (semantic + keyword + visual image search) or multi-turn RAG (**Recherche Profonde**) using the **built-in AI engine** (no third-party software required) or **LM Studio** as an option.

---

## Key Features

- **Windows Standalone Installer (`Flashback_Setup_v0.6.exe`)**: installs Flashback to `C:\Flashback` with bundled Python runtime, built-in `llama-server` engine, Desktop & Start Menu shortcuts, and an interactive 3-step extension setup wizard at the end of installation.
- **Refined Compartmentalized UI & GitHub Auto-Updater**: redesigned soft-depth light interface separating search, filters, timebar, captures, and settings cleanly; automatic version check against GitHub Releases with one-click download & install without losing data.
- **Local OCR (Text Detection in Images)**: extracts text directly inside screenshots, web images, and slides using **Windows OCR (0 MB, instant)** or optional lightweight downloadable OCR models (`SmolVLM 256M OCR`, `SmolVLM2 256M`, `SmolVLM 500M OCR`), plus batch OCR extraction in Settings.
- **Semantic & Visual Image Search**: upload, drag-and-drop, or paste (`Ctrl+V`) any image into the search bar — Flashback analyzes the image globally with local Vision AI (subject, context, FR/EN keywords), reads embedded text (OCR), and matches both semantically across all captures and visually across thumbnails.
- **Multi-Browser Extension (`extension/` & `extension_firefox/`)**: works across Chrome, Edge, Brave, Opera, Vivaldi, and Mozilla Firefox.
- **Smart Capture & Full Social Post Extraction**: triggers after full page load + 3 seconds of active tab dwell (ignores Incognito windows, browser system pages, and excluded domains). Extracts complete social media post descriptions right at the top of the capture, preserves original YouTube spoken language on auto-dubbed multi-track videos, strips boilerplate instantly, and offers optional **AI Text Structuring** plus **Structurer toute la base (IA)**.
- **OpenAI-Compatible Relay (`/v1/*`) — Share VRAM Models**: Flashback exposes `/v1/models`, `/v1/chat/completions` (with streaming), and `/v1/embeddings` on **`http://127.0.0.1:8765/v1`**, allowing other local-AI extensions (such as **Orbit AI**) to reuse the loaded model without loading it twice.
- **Context Menu & Global Shortcut**: right-click *Remember this page / selection / image*, or press `Alt+Shift+F` from any tab.
- **Videos & PDF Indexing**: extracts YouTube transcripts (45-second timestamped chunks) or falls back to periodic video frame capture, plus dedicated social video detection and automatic PDF text extraction (`pypdf`).
- **Vision Analysis (VLM) & Deep Search (RAG)**: visual descriptions with global context and rich domain-first keywords, plus streaming multi-turn RAG answers (**Recherche Profonde**) with passage reranking and source citations.
- **Built-in Multi-Model AI Engine**: organized catalog across **Embeddings**, **2-in-1 Omni**, **Chat / RAG**, **Vision (VLM)**, and **OCR** with Pause / Resume / Cancel downloads and automatic CPU fallback.

---

## Project Architecture

```text
Flashback/
├── backend/
│   ├── main.py              # FastAPI server & OpenAI /v1/* relay (http://127.0.0.1:8765)
│   ├── database.py          # SQLite storage + NumPy cosine similarity + FTS5 + RAG reranker
│   ├── lmstudio_client.py   # /v1/models, /v1/embeddings, /v1/chat/completions (+ VLM/OCR) client
│   ├── local_engine.py      # Built-in llama-server engine manager & multi-model GGUF catalog
│   ├── ocr_engine.py        # Local Windows WinRT OCR engine wrapper
│   ├── visual_search.py     # Offline perceptual & structural image descriptor
│   ├── updater.py           # GitHub Releases auto-updater
│   ├── youtube_handler.py   # YouTube transcript extractor (original spoken language)
│   ├── tray_app.py          # Windows system tray icon (Start/Stop/Models in RAM/Logs/Startup)
│   ├── launcher.py          # Standalone Windows entry point (PyInstaller)
│   ├── pyproject.toml       # Python dependencies managed with uv
│   ├── start_tray.bat       # Silent launcher with system tray icon (recommended)
│   ├── start_background.bat # Background server launcher
│   ├── stop_server.bat      # Stop background server helper
│   └── start_server.bat     # Classic console launcher
├── extension/               # Chrome / Edge / Brave / Opera / Vivaldi (Manifest V3)
├── extension_firefox/       # Mozilla Firefox (Manifest V3)
└── installer/               # Inno Setup script & icon (Flashback_Setup_v0.6.exe)
```

### Single Data Directory (`STORAGE_DIR`)

By default, all personal data is stored in `D:\Flashback\` (or `%USERPROFILE%\Flashback` if drive `D:` does not exist), configurable anytime in `config.json` or **Settings & Stats**:

```text
<STORAGE_DIR>/
├── flashback.db   # SQLite database (metadata, chunks, float32 embedding vectors)
├── images/        # Compressed JPEG thumbnails (max width 640px)
├── text/          # Extracted plain text (.txt) from pages and transcripts
├── models/        # Locally downloaded GGUF models (Embeddings, Chat, VLM)
├── engine/        # Built-in llama-server binary (auto-downloaded on first use)
└── config.json    # Persistent configuration
```

---

## Installation on a Fresh Windows PC (Step by Step)

### 1. Install Prerequisites

1. **Google Chrome** (or a Chromium browser such as Brave / Edge).
2. **`uv` (Python package manager)** — automatically installs and manages Python and all dependencies:  
   Open **PowerShell** and run:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. **AI Models** *(no third-party software required)*:
   - **Built-in Mode (recommended, no LM Studio needed)**: nothing to pre-install! On first launch, Flashback opens the model manager with **BGE-M3 Multilingual** and **LFM3 VL 2B** pre-selected for one-click download with live progress.
   - **Optional Alternative (LM Studio)**: if you prefer [LM Studio](https://lmstudio.ai/), load your models on port `1234` and Flashback will detect them automatically.

### 2. Download and Start the Backend

1. **Option A (Recommended on Windows):** Download and run **`Flashback_Setup_v0.6.exe`** from [Releases](https://github.com/chemce/Flashback/releases) — installs to `C:\Flashback`, bundles Python + built-in AI engine, creates Desktop shortcuts, and opens an animated extension guide.
2. **Option B (From source):** Clone this repository (`git clone https://github.com/chemce/Flashback.git`) into a folder of your choice.
2. Double-click **`backend\start_tray.bat`** (recommended, runs silently in the system tray) or **`backend\start_server.bat`**.
   - On first launch, `uv` automatically installs Python and dependencies into `backend\.venv`.
   - Once ready, the **Flashback** icon appears in the Windows system tray (bottom-right, near the clock).
   - Double-click the icon to open Flashback, or right-click to enable **Lancer avec Windows** (Launch with Windows), inspect models loaded in memory, restart, or stop the server.

### 3. Load the Extension in Google Chrome

1. Open `chrome://extensions/` in Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked**.
4. Select the **`Flashback\extension\`** folder.
5. Click the **Flashback** toolbar icon (or press **`Alt+Shift+F`**) to open the interface.

### 4. Optional: Share Flashback's Model with Other Extensions (e.g., Orbit AI)

Any Chrome extension supporting an OpenAI / LM Studio-compatible local server can reuse Flashback's model already loaded in VRAM instead of running LM Studio separately:

- **Server URL**: `http://127.0.0.1:8765/v1`
- **Model**: `Auto` *(Flashback lists your active Chat/VLM generation model first)*

---

## Tests (Developers)

```powershell
cd backend
uv sync --group dev
uv run pytest -v
```

---

## Developer & Contact

- **Developer**: Ait kheddache
- **GitHub**: [github.com/chemce/Flashback](https://github.com/chemce/Flashback)
- **Email**: [Chemce512@gmail.com](mailto:Chemce512@gmail.com)
- **WhatsApp**: [+213 557 99 30 68](https://wa.me/213557993068)
