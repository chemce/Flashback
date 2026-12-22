<img width="1000" height="563" alt="logo-1000" src="https://github.com/user-attachments/assets/fb4e46da-79ff-4bd2-822f-57ba302bd187" />

# Flashback v0.5 — Your Local, Intelligent Memory for Chrome

**Version:** `0.5`

**Flashback** is a 100% local, lightweight, privacy-first alternative to Windows Recall built exclusively for **Google Chrome** (and Chromium-based browsers).  
Your web pages, PDF documents, YouTube videos, and social videos (Facebook, Instagram, TikTok) are indexed locally on your Windows disk (SQLite + compressed JPEG thumbnails + extracted text) and queried with hybrid search (semantic + keyword) or multi-turn RAG using the **built-in AI engine** (no third-party software required) or **LM Studio** as an option.

---

## Key Features

- **Smart Capture & Full Social Post Extraction**: triggers after full page load + 3 seconds of active tab dwell (ignores Incognito windows, browser system pages, and excluded domains). Extracts complete social media post descriptions (Facebook, Instagram, X/Twitter, LinkedIn, TikTok, Reddit, Threads) right at the top of the capture (including photo/video dialogs and expanded *"See more"* posts), strips social UI counters/boilerplate instantly without AI, and offers an optional **AI Text Structuring** toggle (covering web pages and YouTube transcripts) plus a **Structurer toute la base (IA)** batch button in Settings.
- **OpenAI-Compatible Relay (`/v1/*`) — Share VRAM Models**: Flashback exposes `/v1/models`, `/v1/chat/completions` (with streaming), and `/v1/embeddings` on **`http://127.0.0.1:8765/v1`**, allowing other local-AI Chrome extensions (such as **Orbit AI**) to reuse the exact model already loaded in VRAM without running LM Studio or loading it twice.
- **Context Menu (Right-Click)**: *Remember this page / selection / image* on demand.
- **Global Shortcut**: `Alt+Shift+F` to open Flashback from any tab.
- **Videos & Social Media**: extracts YouTube transcripts (45-second timestamped chunks) or falls back to periodic video frame capture, plus dedicated detection for Facebook, Instagram, TikTok, Vimeo, and Twitch videos.
- **PDF Indexing**: automatic text extraction from PDF documents opened in Chrome (`pypdf`).
- **Vision Analysis (VLM)**: visual descriptions for web images and short videos with global context, central theme, and rich domain-first keywords (`12–20` keywords), plus a per-card VLM re-analyze button.
- **Hybrid Search, Reranking & Timebar**: structure-aware chunking with per-chunk metadata, singular/plural (`serveur` ↔ `serveurs`) and typo-tolerant fuzzy matching, recency boost, near-duplicate deduplication, passage reranking before RAG generation, domain filter (`site:domain.com`), type filters (`Web`, `Video`, `YouTube`, `PDF`), automatic tags, an interactive 30-day histogram timebar, and a top-bar **Refresh** button.
- **Built-in Multi-Model AI Engine (No LM Studio Required)**: **Automatic** mode by default, first-run setup assistant (pre-selecting **BGE-M3 Multilingual** and **LFM3 VL 2B**), long-context embedding support (`-b 4096 -ub 4096` + automatic HTTP 400 fallback), downloads with **Pause / Resume / Cancel**, one-click `llama-server` engine updates when a new release is available, and full CPU fallback when no dedicated GPU is present.
- **AI Assistant (Multi-Turn RAG)**: streaming answers with live pipeline stages and follow-up questions.
- **Export, Dashboard & System Tray**: filtered Markdown (`.md`) or JSON (`.json`) export, disk usage stats, and a Windows System Tray icon showing models currently loaded in memory with a *Launch with Windows* toggle.

---

## Project Architecture

```text
Flashback/
├── backend/
│   ├── main.py              # FastAPI server & OpenAI /v1/* relay (http://127.0.0.1:8765)
│   ├── database.py          # SQLite storage + NumPy cosine similarity + FTS5 + RAG reranker
│   ├── lmstudio_client.py   # /v1/models, /v1/embeddings, /v1/chat/completions (+ VLM) client
│   ├── youtube_handler.py   # YouTube transcript extractor (45s timestamped chunks)
│   ├── local_engine.py      # Built-in llama-server engine manager & multi-model GGUF catalog
│   ├── tray_app.py          # Windows system tray icon (Start/Stop/Models in RAM/Logs/Startup)
│   ├── pyproject.toml       # Python dependencies managed with uv
│   ├── start_tray.bat       # Silent launcher with system tray icon (recommended)
│   ├── start_background.bat # Background server launcher
│   ├── stop_server.bat      # Stop background server helper
│   └── start_server.bat     # Classic console launcher
├── extension/
│   ├── manifest.json        # Chrome Extension Manifest V3
│   ├── background.js        # Service worker (3s capture, context menu, shortcut, YouTube)
│   ├── content.js           # Cleaned structure-aware DOM extraction, PDF & video detection
│   ├── timeline.html        # Main UI (Timeline, Timebar, Search, RAG, Model Manager, Settings)
│   ├── timeline.js          # UI logic
│   ├── styles.css           # Clean light theme with blue accents (100% offline)
│   └── icons/               # Extension icons
└── README.md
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

1. Clone this repository (`git clone https://github.com/chemce/Flashback.git`) or download **`Flashback_v0.5.zip`** from [Releases](https://github.com/chemce/Flashback/releases) and unzip it into a folder of your choice (e.g., `C:\Apps\Flashback` or `Desktop\Flashback`).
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
