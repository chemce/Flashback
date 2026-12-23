from __future__ import annotations

import os
import sys
from pathlib import Path


def _runtime_dir() -> Path:
    if getattr(sys, "frozen", False):
        local = os.environ.get("LOCALAPPDATA") or str(Path.home())
        base = Path(local) / "Flashback"
    else:
        base = Path(__file__).resolve().parent
    base.mkdir(parents=True, exist_ok=True)
    return base


def _run_server() -> None:
    runtime = _runtime_dir()
    log_path = runtime / "server.log"
    pid_path = runtime / "server.pid"
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = log_fp
    sys.stderr = log_fp
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    import uvicorn
    import main as app_module

    uvicorn.run(app_module.app, host="127.0.0.1", port=8765, use_colors=False)


def main() -> None:
    if "--server" in sys.argv:
        _run_server()
        return
    import tray_app

    tray_app.main()


if __name__ == "__main__":
    main()
