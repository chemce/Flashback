from __future__ import annotations

import ctypes
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import pystray
from PIL import Image, ImageDraw

FROZEN = bool(getattr(sys, "frozen", False))
INSTALL_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
BACKEND_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or str(Path.home())) / "Flashback"
    if FROZEN
    else Path(__file__).resolve().parent
)
if FROZEN:
    BACKEND_DIR.mkdir(parents=True, exist_ok=True)
APP_ICON_PATH = INSTALL_DIR / "extension" / "icon-512.png"
PID_FILE = BACKEND_DIR / "server.pid"
LOG_FILE = BACKEND_DIR / "server.log"
HOST = "127.0.0.1"
PORT = 8765
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
STARTUP_BAT_NAME = "Flashback.bat"


def _get_startup_script_path(startup_dir: Path | None = None) -> Path | None:
    if startup_dir is not None:
        return startup_dir / STARTUP_BAT_NAME
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    return (
        Path(appdata)
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / STARTUP_BAT_NAME
    )


def _is_startup_enabled(startup_dir: Path | None = None) -> bool:
    target = _get_startup_script_path(startup_dir)
    return bool(target and target.is_file())


def _set_startup_enabled(
    enabled: bool,
    startup_dir: Path | None = None,
    backend_dir: Path | None = None,
) -> Path | None:
    target = _get_startup_script_path(startup_dir)
    if target is None:
        return None
    if not enabled:
        if target.is_file():
            target.unlink()
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    bdir = (backend_dir or BACKEND_DIR).resolve()
    if FROZEN:
        lines = [
            "@echo off",
            f'start "" "{Path(sys.executable).resolve()}"',
            "",
        ]
    else:
        pythonw = bdir / ".venv" / "Scripts" / "pythonw.exe"
        tray_py = bdir / "tray_app.py"
        start_tray_bat = bdir / "start_tray.bat"
        lines = [
            "@echo off",
            f'if exist "{pythonw}" (',
            f'    start "" "{pythonw}" "{tray_py}"',
            ") else (",
            f'    call "{start_tray_bat}"',
            ")",
            "",
        ]
    target.write_text("\r\n".join(lines), encoding="utf-8")
    return target


def _acquire_single_instance_mutex() -> bool:
    """Prevent duplicate tray icons on Windows."""
    if os.name != "nt":
        return True
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, "FlashbackSystemTraySingletonMutex")
    ERROR_ALREADY_EXISTS = 183
    if handle and kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        return False
    return True


def _is_server_online() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.35):
            return True
    except OSError:
        return False


def _build_tray_icon(online: bool) -> Image.Image:
    size = 64
    if APP_ICON_PATH.is_file():
        with Image.open(APP_ICON_PATH) as src:
            img = src.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img)
    else:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([2, 2, size - 3, size - 3], radius=14, fill=(37, 99, 235, 255))
        draw.arc([14, 14, size - 15, size - 15], start=40, end=320, fill=(255, 255, 255, 255), width=6)
        cx, cy = size // 2, size // 2
        draw.polygon([(cx + 8, cy - 8), (cx + 8, cy + 8), (cx - 7, cy)], fill=(255, 255, 255, 255))

    # Status dot (green = online, red = stopped)
    dot_color = (34, 197, 94, 255) if online else (239, 68, 68, 255)
    draw.ellipse([size - 22, size - 22, size - 2, size - 2], fill=(255, 255, 255, 255))
    draw.ellipse([size - 19, size - 19, size - 5, size - 5], fill=dot_color)
    return img


def _fetch_loaded_models_info() -> dict[str, Any]:
    """Query local Flashback server for models loaded in memory."""
    empty = {
        "online": False,
        "active_backend": "none",
        "embed_model": "",
        "gen_model": "",
        "lmstudio_models": [],
    }
    try:
        # /api/models/local responds in a few ms without waiting for LM Studio TCP timeouts
        req = urllib.request.Request(f"http://{HOST}:{PORT}/api/models/local")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status != 200:
                return empty
            local_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return empty

    embed_model = str(local_data.get("embed_model") or "") if local_data.get("embed_running") else ""
    gen_model = str(local_data.get("gen_model") or "") if local_data.get("gen_running") else ""
    ai_backend = str(local_data.get("ai_backend") or "auto")

    if embed_model or gen_model:
        return {
            "online": True,
            "active_backend": "builtin",
            "embed_model": embed_model,
            "gen_model": gen_model,
            "lmstudio_models": [],
        }

    # If no built-in model is loaded yet and LM Studio isn't disabled, check /api/health
    if ai_backend != "builtin":
        try:
            req_h = urllib.request.Request(f"http://{HOST}:{PORT}/api/health")
            with urllib.request.urlopen(req_h, timeout=3.5) as resp_h:
                if resp_h.status == 200:
                    hdata = json.loads(resp_h.read().decode("utf-8", errors="ignore"))
                    ai = hdata.get("ai_status") or {}
                    lms = hdata.get("lmstudio") or {}
                    return {
                        "online": True,
                        "active_backend": str(ai.get("active_backend") or "none"),
                        "embed_model": "",
                        "gen_model": "",
                        "lmstudio_models": list(lms.get("models") or []) if lms.get("connected") else [],
                    }
        except Exception:
            pass

    return {
        "online": True,
        "active_backend": "none",
        "embed_model": "",
        "gen_model": "",
        "lmstudio_models": [],
    }


def _format_loaded_models_lines(info: dict[str, Any]) -> tuple[str, str]:
    """Return (menu_summary, tooltip_suffix) describing models currently loaded in memory."""
    if not info.get("online"):
        return "Mémoire : Serveur arrêté", "Serveur arrêté"

    embed = info.get("embed_model") or ""
    gen = info.get("gen_model") or ""
    builtin_loaded = [m for m in (embed, gen) if m]

    if builtin_loaded:
        joined = ", ".join(builtin_loaded)
        return f"En mémoire : {joined}", f"En mémoire : {joined}"

    lms_models = info.get("lmstudio_models") or []
    if info.get("active_backend") == "lmstudio" and lms_models:
        preview = ", ".join(str(m) for m in lms_models[:2])
        if len(lms_models) > 2:
            preview += f" (+{len(lms_models) - 2})"
        return f"LM Studio : {preview}", f"LM Studio : {preview}"

    return "En mémoire : Aucun modèle chargé", "Aucun modèle en mémoire"


class FlashbackTrayController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._last_online = _is_server_online()
        self._models_info = _fetch_loaded_models_info() if self._last_online else {
            "online": False,
            "active_backend": "none",
            "embed_model": "",
            "gen_model": "",
            "lmstudio_models": [],
        }
        self._last_tooltip = self._tooltip(self._last_online, self._models_info)
        self._icon = pystray.Icon(
            "Flashback",
            _build_tray_icon(self._last_online),
            self._last_tooltip,
            menu=self._build_menu(),
        )

    def _tooltip(self, online: bool, models_info: dict[str, Any] | None = None) -> str:
        if not online:
            return "Flashback — Serveur arrêté"
        _, suffix = _format_loaded_models_lines(models_info or self._models_info)
        tip = f"Flashback — Actif ({HOST}:{PORT})\n{suffix}"
        # Windows tray tooltips are capped at 127 chars
        return tip[:124] + "..." if len(tip) > 127 else tip

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem(
                "Ouvrir Flashback",
                self._on_open_ui,
                default=True,
            ),
            pystray.MenuItem(
                lambda _item: (
                    f"Statut : En ligne ({HOST}:{PORT})"
                    if _is_server_online()
                    else "Statut : Arrêté"
                ),
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                lambda _item: _format_loaded_models_lines(self._models_info)[0],
                None,
                enabled=False,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Démarrer le serveur",
                self._on_start,
                enabled=lambda _item: not _is_server_online(),
            ),
            pystray.MenuItem(
                "Arrêter le serveur",
                self._on_stop,
                enabled=lambda _item: _is_server_online(),
            ),
            pystray.MenuItem(
                "Redémarrer le serveur",
                self._on_restart,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Ouvrir les logs (server.log)", self._on_open_logs),
            pystray.MenuItem(
                "Lancer avec Windows",
                self._on_toggle_startup,
                checked=lambda _item: _is_startup_enabled(),
            ),
            pystray.MenuItem("Arrêter et quitter", self._on_quit),
        )

    def _refresh_icon_state(self) -> None:
        online = _is_server_online()
        if online:
            self._models_info = _fetch_loaded_models_info()
        else:
            self._models_info = {
                "online": False,
                "active_backend": "none",
                "embed_model": "",
                "gen_model": "",
                "lmstudio_models": [],
            }
        if online != self._last_online:
            self._last_online = online
            self._icon.icon = _build_tray_icon(online)
        new_tip = self._tooltip(online, self._models_info)
        if new_tip != self._last_tooltip:
            self._last_tooltip = new_tip
            self._icon.title = new_tip
        self._icon.update_menu()

    def start_server(self) -> None:
        with self._lock:
            if _is_server_online():
                self._refresh_icon_state()
                return

            if FROZEN:
                self._proc = subprocess.Popen(
                    [str(Path(sys.executable).resolve()), "--server"],
                    cwd=str(BACKEND_DIR),
                    creationflags=CREATE_NO_WINDOW,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                pythonw = BACKEND_DIR / ".venv" / "Scripts" / "pythonw.exe"
                exe = str(pythonw if pythonw.is_file() else Path(sys.executable))
                code = (
                    "import os, pathlib, sys, uvicorn; "
                    "log=open(pathlib.Path('server.log'), 'a', encoding='utf-8', buffering=1); "
                    "sys.stdout=log; sys.stderr=log; "
                    "pathlib.Path('server.pid').write_text(str(os.getpid()), encoding='utf-8'); "
                    f"uvicorn.run('main:app', host='{HOST}', port={PORT}, use_colors=False)"
                )
                self._proc = subprocess.Popen(
                    [exe, "-c", code],
                    cwd=str(BACKEND_DIR),
                    creationflags=CREATE_NO_WINDOW,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

        for _ in range(20):
            if _is_server_online():
                break
            time.sleep(0.2)
        self._refresh_icon_state()

    def stop_server(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None

            if PID_FILE.is_file():
                pid_txt = PID_FILE.read_text(encoding="utf-8", errors="ignore").strip()
                if pid_txt.isdigit():
                    subprocess.run(
                        ["taskkill", "/PID", pid_txt, "/T", "/F"],
                        creationflags=CREATE_NO_WINDOW,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                PID_FILE.unlink(missing_ok=True)

            # Fallback: kill any listener remaining on Flashback or built-in engine ports
            if os.name == "nt":
                try:
                    out = subprocess.check_output(
                        ["netstat", "-ano"],
                        creationflags=CREATE_NO_WINDOW,
                        text=True,
                        errors="ignore",
                    )
                    for line in out.splitlines():
                        if any(f":{p} " in line for p in (PORT, 8766, 8767)) and "LISTENING" in line:
                            parts = re.split(r"\s+", line.strip())
                            if parts and parts[-1].isdigit():
                                subprocess.run(
                                    ["taskkill", "/PID", parts[-1], "/T", "/F"],
                                    creationflags=CREATE_NO_WINDOW,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                except Exception:
                    pass

        for _ in range(10):
            if not _is_server_online():
                break
            time.sleep(0.15)
        self._refresh_icon_state()

    def _on_open_ui(self, _icon, _item) -> None:
        def _do() -> None:
            if not _is_server_online():
                self.start_server()
            webbrowser.open(f"http://{HOST}:{PORT}/")

        threading.Thread(target=_do, daemon=True).start()

    def _on_start(self, _icon, _item) -> None:
        threading.Thread(target=self.start_server, daemon=True).start()

    def _on_stop(self, _icon, _item) -> None:
        threading.Thread(target=self.stop_server, daemon=True).start()

    def _on_restart(self, _icon, _item) -> None:
        def _do() -> None:
            self.stop_server()
            self.start_server()

        threading.Thread(target=_do, daemon=True).start()

    def _on_open_logs(self, _icon, _item) -> None:
        if not LOG_FILE.exists():
            LOG_FILE.write_text("", encoding="utf-8")
        if os.name == "nt":
            os.startfile(str(LOG_FILE))

    def _on_toggle_startup(self, icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        new_state = not _is_startup_enabled()
        try:
            _set_startup_enabled(new_state)
            try:
                icon.notify(
                    "Démarrage Windows activé."
                    if new_state
                    else "Démarrage Windows désactivé.",
                    "Flashback",
                )
            except Exception:
                pass
        except Exception as exc:
            try:
                icon.notify(f"Impossible de modifier le démarrage Windows : {exc}", "Flashback")
            except Exception:
                pass
        icon.update_menu()

    def _on_quit(self, _icon, _item) -> None:
        self._stop_event.set()
        self.stop_server()
        self._icon.stop()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(3.0):
            self._refresh_icon_state()

    def run(self) -> None:
        if not _is_server_online():
            threading.Thread(target=self.start_server, daemon=True).start()
        threading.Thread(target=self._poll_loop, daemon=True).start()
        self._icon.run()


def main() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if not _acquire_single_instance_mutex():
        return

    FlashbackTrayController().run()


if __name__ == "__main__":
    main()
