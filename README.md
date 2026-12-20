# Flashback — Votre mémoire locale et intelligente pour Chrome

**Flashback** est une alternative 100 % locale, légère et respectueuse de la vie privée à Windows Recall, dédiée exclusivement à **Google Chrome** (et navigateurs Chromium compatibles).  
Vos pages web, documents PDF, vidéos YouTube et vidéos sociales (Facebook, Instagram, TikTok) sont indexés localement sur votre disque Windows (SQLite + miniatures JPEG + textes extraits) et interrogés par recherche hybride (sémantique + mots-clés) ou RAG multi-tours grâce au **moteur IA intégré** (sans aucun autre logiciel requis) ou à **LM Studio** en option.

---

## Fonctionnalités principales

- **Capture intelligente** : déclenchement après chargement complet + 3 secondes de présence active (ignore la navigation privée, les pages système et les domaines exclus).
- **Menu contextuel (clic droit)** : *Mémoriser cette page / la sélection / cette image* instantanément.
- **Raccourci global** : `Alt+Shift+F` pour ouvrir Flashback depuis n'importe quel onglet.
- **Vidéos & Réseaux sociaux** : extraction des sous-titres YouTube (blocs de 45 s horodatés) ou captures périodiques en fallback, et détection dédiée des vidéos Facebook, Instagram, TikTok, Vimeo et Twitch.
- **Indexation PDF** : extraction automatique du texte des documents PDF ouverts dans Chrome (`pypdf`).
- **Analyse Vision (VLM)** : description visuelle optionnelle des images et vidéos courtes via LM Studio, ainsi qu'un bouton d'analyse VLM sur chaque carte.
- **Recherche hybride & Timebar** : filtre par domaine (`site:domaine.com`), par type (`Web`, `Vidéo`, `YouTube`, `PDF`), par thèmes/tags automatiques et par plage de dates avec histogramme interactif sur 30 jours.
- **Moteur IA intégré & multi-modèles (sans LM Studio)** : mode **Automatique** par défaut, assistant au 1er lancement (pré-sélectionnant **BGE-M3 Multilingue** et **LFM3 VL 2B**), téléchargement avec **Pause / Reprendre / Annuler**, et exécution locale via `llama-server` (ou LM Studio en option).
- **Assistant IA (RAG multi-tours)** : réponses synthétiques en streaming avec étapes en temps réel et questions de suivi.
- **Export & Tableau de bord** : export filtré en Markdown (`.md`) ou JSON (`.json`), statistiques d'espace disque et icône Windows System Tray avec option *Lancer avec Windows*.

---

## Architecture du projet

```text
Flashback/
├── backend/
│   ├── main.py              # API FastAPI (http://127.0.0.1:8765)
│   ├── database.py          # Stockage SQLite + similarité cosinus NumPy + FTS5
│   ├── lmstudio_client.py   # Client /v1/models, /v1/embeddings et /v1/chat/completions (+ VLM)
│   ├── youtube_handler.py   # Extraction sous-titres YouTube (45s chunks horodatés)
│   ├── local_engine.py      # Moteur IA intégré llama-server & catalogue multi-modèles GGUF
│   ├── tray_app.py          # Icône barre des tâches Windows (Start/Stop/Logs/Startup)
│   ├── pyproject.toml       # Dépendances Python compatibles uv
│   ├── start_tray.bat       # Lanceur silencieux avec icône barre des tâches (recommandé)
│   └── start_server.bat     # Lanceur console classique
├── extension/
│   ├── manifest.json        # Extension Chrome Manifest V3
│   ├── background.js        # Service worker (capture 3s, menu contextuel, raccourci, YouTube)
│   ├── content.js           # Extraction DOM nettoyée, PDF & détection vidéo
│   ├── timeline.html        # Interface Frise, Timebar, Recherche, RAG et Paramètres
│   ├── timeline.js          # Logique de l'interface
│   ├── styles.css           # Thème clair moderne avec accents bleus (100 % hors ligne)
│   └── icons/               # Icônes de l'extension
└── README.md
```

### Dossier de données unique (`STORAGE_DIR`)

Par défaut, toutes vos données personnelles sont enregistrées dans `D:\Flashback\` (ou `%USERPROFILE%\Flashback` si le lecteur `D:` n'existe pas), modifiable à tout moment dans `config.json` ou dans **Paramètres & Stats** :

```text
<STORAGE_DIR>/
├── flashback.db   # Base SQLite (métadonnées, chunks, vecteurs float32)
├── images/        # Miniatures JPEG compressées (largeur max 640px)
├── text/          # Textes bruts (.txt) extraits des pages et transcriptions
├── models/        # Modèles GGUF téléchargés localement (Embeddings, Chat, VLM)
├── engine/        # Binaire llama-server intégré (téléchargé automatiquement si utilisé)
└── config.json    # Configuration persistante
```

---

## Installation sur un nouveau PC Windows (étape par étape)

### 1. Installer les prérequis

1. **Google Chrome** (ou un navigateur Chromium comme Brave / Edge).
2. **`uv` (gestionnaire Python)** — il télécharge et gère Python ainsi que toutes les dépendances automatiquement :
   Ouvrez **PowerShell** et exécutez :
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   *(Fermez puis rouvrez PowerShell après l'installation pour que `uv` soit reconnu.)*
3. **Modèles IA** *(aucun logiciel tiers obligatoire)* :
   - **Mode intégré (recommandé, sans LM Studio)** : rien à installer au préalable ! Au premier lancement de Flashback, un assistant vous propose de télécharger vos modèles (**Embeddings**, **Chat / RAG**, **Vision VLM**) en un clic avec progression en direct.
   - **Alternative optionnelle (LM Studio)** : si vous préférez utiliser [LM Studio](https://lmstudio.ai/), chargez vos modèles sur le port `1234` et Flashback les détectera automatiquement.

### 2. Décompresser et lancer le backend

1. Clonez ce dépôt (`git clone https://github.com/chemce/Flashback.git`) ou téléchargez/décompressez l'archive dans un dossier de votre choix (ex. `C:\Apps\Flashback` ou `Desktop\Flashback`).
2. Double-cliquez sur **`backend\start_tray.bat`** (recommandé, sans fenêtre terminal visible) ou sur **`backend\start_server.bat`**.
   - Au premier lancement, `uv` installe automatiquement Python et les dépendances dans `backend\.venv`.
   - Une fois prêt, l'icône **Flashback** apparaît dans la barre des tâches Windows (en bas à droite, près de l'horloge).
   - Double-cliquez sur l'icône pour ouvrir Flashback, ou faites un clic droit pour activer **Lancer avec Windows**, redémarrer ou arrêter le serveur.

### 3. Charger l'extension dans Google Chrome

1. Ouvrez `chrome://extensions/` dans Chrome.
2. Activez le **Mode développeur** (en haut à droite).
3. Cliquez sur **Charger l'extension non empaquetée**.
4. Sélectionnez le dossier **`Flashback\extension\`**.
5. Cliquez sur l'icône **Flashback** (ou appuyez sur **`Alt+Shift+F`**) pour ouvrir l'interface.

---

## Tests (développeurs)

```powershell
cd backend
uv sync --group dev
uv run pytest -v
```

---

## Développeur & Contact

- **Développeur** : Ait kheddache
- **Email** : [Chemce512@gmail.com](mailto:Chemce512@gmail.com)
- **WhatsApp** : [+213 557 99 30 68](https://wa.me/213557993068)
