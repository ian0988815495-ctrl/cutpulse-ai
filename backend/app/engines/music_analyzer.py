"""本機匯入音樂分析引擎：讀取時長並計算真實 BPM 與重拍點 (Beat Grid)。

優先使用 librosa；若未安裝 librosa，以 FFmpeg 抽取單聲道 PCM 並以純 Python 能量包絡自相關
估算 60–180 BPM（絕不回傳寫死的假 120 BPM）。
"""

from __future__ import annotations

import array
import json
import logging
import subprocess
from pathlib import Path

from app.models.edl import MusicTrack

logger = logging.getLogger(__name__)


def analyze_music_file(audio_path: Path) -> MusicTrack:
    """分析上傳的本機背景音樂檔，回傳時長、BPM 與重拍時間點。"""
    duration_ms = _probe_audio_duration_ms(audio_path)
    bpm: float | None = None
    beats_ms: list[int] = []

    try:
        import librosa  # type: ignore

        y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=120.0)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        tempo_val = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
        if tempo_val > 0:
            bpm = round(tempo_val, 1)
            beat_times = librosa.frames_to_time(beat_frames, sr=sr)
            beats_ms = [int(round(float(t) * 1000)) for t in beat_times[:200]]
    except Exception as exc:
        logger.info("改用純 Python + FFmpeg 能量包絡自相關估算 BPM: %s", exc)
        bpm, beats_ms = _estimate_bpm_ffmpeg_pure_python(audio_path, duration_ms)

    return MusicTrack(
        filename=audio_path.name,
        duration_ms=duration_ms,
        bpm=bpm,
        beat_times_ms=beats_ms,
        volume_db=-12.0,
        ducking_enabled=True,
        ducking_db=-14.0,
        enabled=True,
    )


def _estimate_bpm_ffmpeg_pure_python(
    audio_path: Path,
    duration_ms: int,
) -> tuple[float | None, list[int]]:
    """以 FFmpeg 抽取 8kHz 16-bit 單聲道 PCM，計算起始能量包絡與自相關估算 60–180 BPM。"""
    try:
        sample_rate = 8000
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-t",
            "45",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ]
        raw = subprocess.check_output(cmd, timeout=20)
        if len(raw) < sample_rate * 2:  # 少於 1 秒無法估算節拍
            return None, []

        samples = array.array("h")
        samples.frombytes(raw[: len(raw) - (len(raw) % 2)])

        # 每 20ms (160 samples) 計算 RMS 能量 → 50 frames/sec
        hop = 160
        fps = sample_rate / hop  # 50.0 Hz
        n_frames = len(samples) // hop
        if n_frames < 80:
            return None, []

        energies: list[float] = []
        for i in range(n_frames):
            chunk = samples[i * hop : (i + 1) * hop]
            e = sum(s * s for s in chunk) / hop
            energies.append(e**0.5)

        # 半波整流一階差分（強調鼓點／重拍起始點）
        onset = [0.0]
        for i in range(1, len(energies)):
            diff = energies[i] - energies[i - 1]
            onset.append(diff if diff > 0.0 else 0.0)

        mean_o = sum(onset) / len(onset)
        if mean_o < 1e-6:
            return None, []
        centered = [x - mean_o for x in onset]

        # 搜尋 60–180 BPM 對應的 lag（frame 數）
        min_lag = max(1, int(round(fps * 60.0 / 180.0)))  # ~17 frames
        max_lag = min(len(centered) // 2, int(round(fps * 60.0 / 60.0)))  # ~50 frames
        if max_lag <= min_lag:
            return None, []

        scores: dict[int, float] = {}
        best_lag = -1
        best_score = -1.0
        for lag in range(min_lag, max_lag + 1):
            n = len(centered) - lag
            corr = 0.0
            for i in range(n):
                corr += centered[i] * centered[i + lag]
            corr /= n
            scores[lag] = corr
            if corr > best_score:
                best_score = corr
                best_lag = lag

        if best_lag <= 0 or best_score <= 0.0:
            return None, []

        # 避免倍頻誤判（例如 120 BPM 被自相關選到 60 BPM）：若半周期 lag 相關性 ≥ 75%，優先取基頻
        half_lag = best_lag // 2
        if half_lag >= min_lag:
            near_half = max(
                range(max(min_lag, half_lag - 1), min(max_lag, half_lag + 1) + 1),
                key=lambda k: scores.get(k, -1.0),
            )
            if scores.get(near_half, 0.0) >= best_score * 0.75:
                best_lag = near_half

        bpm = round(60.0 * fps / best_lag, 1)
        step_ms = int(round(60_000.0 / bpm))
        if step_ms < 250:
            return bpm, []

        # 找前兩個拍子內能量最強的起始偏移
        search_frames = min(len(onset), best_lag)
        offset_frame = max(range(search_frames), key=lambda idx: onset[idx])
        first_beat_ms = int(round(offset_frame * (1000.0 / fps)))

        beats_ms = list(range(first_beat_ms, min(duration_ms, 120_000), step_ms))[:200]
        return bpm, beats_ms
    except Exception as exc:
        logger.debug("純 Python BPM 估算未成功: %s", exc)
        return None, []


def _probe_audio_duration_ms(audio_path: Path) -> int:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=20)
    info = json.loads(out)
    sec = float(info.get("format", {}).get("duration") or 0.0)
    return max(1, int(round(sec * 1000)))
