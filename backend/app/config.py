"""CutPulse AI (精剪 AI Studio) 系統組態與環境偵測。"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
DATA_DIR = Path(os.getenv("CUTPULSE_DATA_DIR", str(BASE_DIR / "data")))
PROJECTS_DIR = DATA_DIR / "projects"

PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


def detect_ffmpeg() -> tuple[bool, str]:
    """檢查 FFmpeg 是否可用並回傳版本資訊。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "未安裝 FFmpeg"
    try:
        out = subprocess.check_output([ffmpeg_bin, "-version"], text=True, timeout=5)
        first_line = out.splitlines()[0] if out else "ffmpeg"
        return True, first_line
    except Exception as exc:
        return False, str(exc)


def detect_cjk_font() -> tuple[str, str | None]:
    """偵測系統中最適合台灣繁體中文的字體名稱與檔案路徑。"""
    preferred_families = [
        "Noto Sans CJK TC",
        "Noto Serif CJK TC",
        "PingFang TC",
        "Microsoft JhengHei",
        "Source Han Sans TC",
        "WenQuanYi Zen Hei",
    ]
    fc_list = shutil.which("fc-list")
    if fc_list:
        try:
            out = subprocess.check_output(
                [fc_list, ":lang=zh-tw", "file", "family"], text=True, timeout=5
            )
            lines = out.splitlines()
            for fam in preferred_families:
                for line in lines:
                    if fam.lower() in line.lower():
                        font_path = line.split(":")[0].strip()
                        return fam, font_path
            if lines:
                parts = lines[0].split(":")
                font_path = parts[0].strip()
                fam_name = parts[1].split(",")[0].strip() if len(parts) > 1 else "Noto Sans CJK TC"
                return fam_name, font_path
        except Exception:
            pass
    return "Noto Sans CJK TC", None


def detect_hardware_capabilities() -> dict[str, object]:
    """偵測目前運行環境的 GPU、FFmpeg、Whisper 與 Gemini 可用狀態。"""
    ffmpeg_ok, ffmpeg_ver = detect_ffmpeg()
    font_name, font_path = detect_cjk_font()

    has_cuda = False
    gpu_name: str | None = None
    try:
        import torch  # type: ignore

        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                out = subprocess.check_output(
                    [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                    text=True,
                    timeout=3,
                ).strip()
                if out:
                    has_cuda = True
                    gpu_name = out.splitlines()[0].strip()
            except Exception:
                pass

    has_faster_whisper = _module_available("faster_whisper")
    has_whisperx = _module_available("whisperx")
    has_opencc = _module_available("opencc")
    has_librosa = _module_available("librosa")
    has_google_genai = _module_available("google.genai")

    return {
        "ffmpeg_available": ffmpeg_ok,
        "ffmpeg_version": ffmpeg_ver,
        "cjk_font_name": font_name,
        "cjk_font_path": font_path,
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "has_faster_whisper": has_faster_whisper,
        "has_whisperx": has_whisperx,
        "has_opencc": has_opencc,
        "has_librosa": has_librosa,
        "has_google_genai": has_google_genai,
        "gemini_env_configured": bool(os.getenv("GEMINI_API_KEY")),
        "recommended_engine": "hybrid_gemini" if os.getenv("GEMINI_API_KEY") else "free_gpu",
    }


def _module_available(module_name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False
