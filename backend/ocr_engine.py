from __future__ import annotations

import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

_WINRT_OCR_SCRIPT_TEMPLATE = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
Function Await($WinRtTask, $ResultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('__IMG_PATH__')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $ocr) {
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) {
        $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0])
    }
}
if ($null -ne $ocr) {
    $res = Await ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    if ($null -ne $res -and $null -ne $res.Lines) {
        foreach ($ln in $res.Lines) {
            if ($ln.Text) { Write-Output $ln.Text }
        }
    }
}
$stream.Dispose()
"""


def clean_ocr_text(raw_text: str) -> str:
    """Normalize extracted OCR lines and drop noisy 1-char fragments."""
    if not raw_text:
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if len(cleaned) < 2:
            continue
        if not any(ch.isalnum() for ch in cleaned):
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        lines.append(cleaned)
    joined = "\n".join(lines).strip()
    if len(joined) < 4:
        return ""
    return joined[:12000]


def _guess_image_suffix(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG"):
        return ".png"
    if image_bytes.startswith(b"RIFF") and b"WEBP" in image_bytes[:16]:
        return ".webp"
    return ".jpg"


def extract_text_from_image_path(image_path: Path, timeout_sec: float = 12.0) -> str:
    """Extract text from an image file using Windows 10/11 built-in WinRT OCR."""
    if os.name != "nt" or not image_path.is_file():
        return ""
    safe_path = str(image_path.resolve()).replace("'", "''")
    ps_script = _WINRT_OCR_SCRIPT_TEMPLATE.replace("__IMG_PATH__", safe_path)
    encoded_cmd = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                encoded_cmd,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            return ""
        return clean_ocr_text(proc.stdout or "")
    except Exception:
        return ""


def extract_text_from_image_bytes(image_bytes: bytes, timeout_sec: float = 12.0) -> str:
    """Extract text from raw image bytes via a temporary file and Windows OCR."""
    if not image_bytes or os.name != "nt":
        return ""
    suffix = _guess_image_suffix(image_bytes)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(image_bytes)
            tmp_path = Path(tmp.name)
        return extract_text_from_image_path(tmp_path, timeout_sec=timeout_sec)
    except Exception:
        return ""
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


def extract_text_from_image_b64(image_b64: str | None, timeout_sec: float = 12.0) -> str:
    """Decode base64/data-URL image and extract visible text with local OCR."""
    if not image_b64 or os.name != "nt":
        return ""
    try:
        payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        raw_bytes = base64.b64decode(payload)
        return extract_text_from_image_bytes(raw_bytes, timeout_sec=timeout_sec)
    except Exception:
        return ""
