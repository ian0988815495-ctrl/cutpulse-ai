"""高精準度語音辨識、毫秒詞級對齊、靜音氣口偵測與預覽代理產生引擎。

優先順序：
1. 若安裝 faster-whisper，使用 GPU（或 CPU 自動降階 small 模型）執行毫秒級繁體中文詞級辨識，
   搭配模型快取、幻覺過濾與詞界緊縮。
2. 若無 Whisper 環境（例如輕量本機開發或離線降級），自動以 FFmpeg silencedetect 切分人聲／靜音區段，
   並保留空字幕（不塞假佔位字，避免誤判 NG 與燒錄錯誤字幕）。
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from app.config import detect_hardware_capabilities
from app.engines.tw_corrector import rebuild_word_tokens_for_text
from app.models.edl import EditSegment, MediaMetadata, WordToken

logger = logging.getLogger(__name__)

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], object] = {}

# 常見 Whisper 靜音／片尾幻覺片語（不影響正常創作者口播）
_HALLUCINATION_RE = re.compile(
    r"(?:amara\.org|明鏡|點點欄目|請不吝點贊|請不吝按讚|訂閱轉發打賞|優優獨播劇場|中文字幕志願者|字幕由.+提供|字幕製作)",
    re.IGNORECASE,
)


@lru_cache(maxsize=32)
def ffmpeg_has_filter(filter_name: str) -> bool:
    """檢查目前環境的 FFmpeg 是否編譯支援指定濾鏡（例如 zscale / tonemap）。"""
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-filters"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return re.search(rf"\b{re.escape(filter_name)}\b", out) is not None
    except Exception:
        return False


def probe_media(video_path: Path) -> MediaMetadata:
    """使用 ffprobe 讀取影片精確時長、解析度、FPS、音軌與 HDR 狀態。"""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=30)
    info = json.loads(out)

    fmt = info.get("format", {})
    duration_sec = float(fmt.get("duration") or 0.0)
    width, height, fps = 1080, 1920, 30.0
    has_audio = False
    is_hdr = False

    for stream in info.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video":
            width = int(stream.get("width") or width)
            height = int(stream.get("height") or height)
            r_fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
            if "/" in r_fps:
                num, den = r_fps.split("/", 1)
                if float(den) > 0:
                    fps = round(float(num) / float(den), 2)

            # 偵測 iPhone HLG / PQ / Dolby Vision HDR
            color_transfer = str(stream.get("color_transfer") or "").lower()
            if color_transfer in ("arib-std-b67", "smpte2084"):
                is_hdr = True

            # 處理 iPhone 直拍旋轉中繼資料 (rotate=90 / 270)
            tags = stream.get("tags") or {}
            rotate = abs(int(tags.get("rotate", 0))) if str(tags.get("rotate", "0")).lstrip("-").isdigit() else 0
            side_data = stream.get("side_data_list") or []
            for sd in side_data:
                if "rotation" in sd and abs(int(sd["rotation"])) in (90, 270):
                    rotate = 90
                sd_type = str(sd.get("side_data_type") or "").lower()
                if "dovi" in sd_type or "dolby vision" in sd_type or "mastering display" in sd_type:
                    is_hdr = True
            if rotate in (90, 270) and width > height:
                width, height = height, width
        elif codec_type == "audio":
            has_audio = True

    return MediaMetadata(
        filename=video_path.name,
        duration_ms=max(1, int(round(duration_sec * 1000))),
        width=width,
        height=height,
        fps=fps or 30.0,
        has_audio=has_audio,
        size_bytes=video_path.stat().st_size,
        is_hdr=is_hdr,
    )


def create_preview_proxy(
    source_video: Path,
    proxy_path: Path,
    is_hdr: bool = False,
) -> Path:
    """為大檔或 HDR iPhone 影片建立輕量預覽代理檔 (H.264 SDR ≤960px + faststart)，讓手機串流預覽流暢不卡頓。"""
    proxy_path.parent.mkdir(parents=True, exist_ok=True)
    vf_parts: list[str] = []
    if is_hdr and ffmpeg_has_filter("zscale") and ffmpeg_has_filter("tonemap"):
        vf_parts.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    vf_parts.append(
        "scale=960:960:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2"
    )
    vf = ",".join(vf_parts)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_video),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(proxy_path),
    ]
    subprocess.run(cmd, check=True, timeout=300)
    return proxy_path


def detect_silences_ffmpeg(
    video_path: Path,
    threshold_db: float = -34.0,
    min_silence_ms: int = 450,
    duration_ms: int | None = None,
) -> list[tuple[int, int]]:
    """使用 FFmpeg silencedetect 偵測精確靜音氣口區間 (start_ms, end_ms)。"""
    min_sec = max(0.15, min_silence_ms / 1000.0)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-af",
        f"silencedetect=noise={threshold_db}dB:d={min_sec:.2f}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    stderr = proc.stderr

    silences: list[tuple[int, int]] = []
    current_start: int | None = None

    for line in stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            current_start = int(round(float(m_start.group(1)) * 1000))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and current_start is not None:
            end_ms = int(round(float(m_end.group(1)) * 1000))
            if end_ms - current_start >= min_silence_ms:
                silences.append((current_start, end_ms))
            current_start = None

    if current_start is not None and duration_ms and duration_ms - current_start >= min_silence_ms:
        silences.append((current_start, duration_ms))

    return silences


def extract_wav_16k(video_path: Path, output_wav: Path) -> Path:
    """抽取 16kHz 單聲道 WAV 供語音辨識引擎使用。"""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True, timeout=180)
    return output_wav


def _get_cached_whisper_model(model_size: str, device: str, compute_type: str):
    """快取 Faster-Whisper 模型實例，避免每次分析重複載入耗時與佔記憶體。"""
    from faster_whisper import WhisperModel  # type: ignore

    key = (model_size, device, compute_type)
    with _WHISPER_LOCK:
        model = _WHISPER_MODEL_CACHE.get(key)
        if model is None:
            logger.info("載入 WhisperModel(%s, device=%s, compute_type=%s)", model_size, device, compute_type)
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            _WHISPER_MODEL_CACHE[key] = model
        return model


def transcribe_and_align(
    video_path: Path,
    metadata: MediaMetadata,
    whisper_model_size: str = "large-v3-turbo",
    silence_threshold_db: float = -34.0,
    min_silence_ms: int = 450,
    custom_vocabulary: list[str] | None = None,
) -> tuple[list[EditSegment], str, list[str]]:
    """
    執行完整語音轉逐字稿＋毫秒詞對齊＋靜音氣口穿插。
    回傳: (segments, engine_label, analysis_notes)
    """
    caps = detect_hardware_capabilities()
    notes: list[str] = []

    if not metadata.has_audio:
        seg = EditSegment(
            id=f"seg_{uuid.uuid4().hex[:8]}",
            order=0,
            start_ms=0,
            end_ms=metadata.duration_ms,
            kind="speech",
            text="",
            original_text="",
            words_aligned=False,
            reason="影片無音軌（可直接於時間軸或 Vlog 模式剪輯）",
        )
        return [seg], "video_only", ["影片未偵測到音軌，已建立單一畫面區段"]

    # 1. 若安裝了 faster-whisper，執行真實繁中語音辨識 + 詞級時間戳
    if caps["has_faster_whisper"]:
        try:
            segs, label = _run_faster_whisper(
                video_path=video_path,
                metadata=metadata,
                model_size=whisper_model_size,
                has_cuda=bool(caps["has_cuda"]),
                min_silence_ms=min_silence_ms,
                custom_vocabulary=custom_vocabulary,
            )
            if segs:
                notes.append(f"使用 {label} 完成繁體中文毫秒詞級對齊")
                return segs, label, notes
            # 若音軌為純音樂或非人聲（Whisper 沒辨識出任何語音），降級用 FFmpeg 靜音切分
            notes.append(f"{label} 未偵測到語音內容，已改用 FFmpeg 音訊能量分段")
        except Exception as exc:
            logger.warning("faster-whisper 執行失敗，自動切換至 FFmpeg 音訊分段引擎: %s", exc)
            notes.append(f"Whisper 暫時不可用（{exc}），已自動降級為 FFmpeg 精準靜音分析")

    # 2. 輕量／離線降級方案：FFmpeg 精準 silencedetect 切分人聲段與靜音氣口段
    silences = detect_silences_ffmpeg(
        video_path=video_path,
        threshold_db=silence_threshold_db,
        min_silence_ms=min_silence_ms,
        duration_ms=metadata.duration_ms,
    )
    segments = _build_segments_from_silences(metadata.duration_ms, silences)
    notes.append(
        "已透過 FFmpeg 毫秒靜音偵測完成人聲與氣口分段（連上 Google Colab GPU 後將自動啟用高精度繁中逐字稿）"
    )
    return segments, "ffmpeg_vad_fallback", notes


def _load_wav_16k_float32(wav_path: Path):
    """使用內建 wave 讀取 16kHz 單聲道 PCM WAV 並轉為 float32 numpy 陣列，避開 PyAV 版本相容性問題。"""
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _join_whisper_words(words: list[WordToken]) -> str:
    """將 Whisper 詞級 token 還原為自然字串（英文單字間保留空白，中文直接相接）。"""
    out = ""
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            out += " "
        out += t
    return out


def _split_words_into_clause_segments(
    words: list[WordToken],
    duration_ms: int,
    pause_split_ms: int = 320,
    comma_pause_ms: int = 180,
) -> list[tuple[int, int, str, list[WordToken]]]:
    """
    依 Whisper 詞級時間戳將過長或合併的語音區段拆成自然短句：
    1. 詞間停頓 >= 320ms（即使低於 VAD 450ms 靜音門檻，仍切開 NG 卡詞與重講！）
    2. 句尾標點（。！？!?）
    3. 逗號／分號搭配 >= 180ms 微停頓
    """
    if not words:
        return []

    groups: list[list[WordToken]] = []
    buf: list[WordToken] = []

    for i, w in enumerate(words):
        buf.append(w)
        if i == len(words) - 1:
            break
        nxt = words[i + 1]
        gap_ms = nxt.start_ms - w.end_ms
        buf_text = _join_whisper_words(buf)
        buf_len = len(re.sub(r"\s+", "", buf_text))

        ends_sentence = bool(w.text) and w.text[-1] in "。！？!?"
        ends_clause = bool(w.text) and w.text[-1] in "，,；;"

        should_split = (
            (gap_ms >= pause_split_ms and buf_len >= 2)
            or (ends_sentence and buf_len >= 2)
            or (ends_clause and gap_ms >= comma_pause_ms and buf_len >= 3)
        )
        if should_split:
            groups.append(buf)
            buf = []

    if buf:
        groups.append(buf)

    result: list[tuple[int, int, str, list[WordToken]]] = []
    for grp in groups:
        txt = _join_whisper_words(grp).strip()
        if not txt:
            continue
        s_ms = max(0, grp[0].start_ms)
        e_ms = min(duration_ms, max(s_ms + 40, grp[-1].end_ms))
        result.append((s_ms, e_ms, txt, grp))
    return result


def _run_faster_whisper(
    video_path: Path,
    metadata: MediaMetadata,
    model_size: str,
    has_cuda: bool,
    min_silence_ms: int,
    custom_vocabulary: list[str] | None,
) -> tuple[list[EditSegment], str]:
    """在 Colab T4 GPU 或本機 CPU 執行 Faster-Whisper 詞級辨識，並依詞級停頓與句界切分短句利於 NG 偵測。"""
    device = "cuda" if has_cuda else "cpu"
    compute_type = "float16" if has_cuda else "int8"
    # 無 GPU 時自動改用輕量 small 模型，避免 CPU 推論超時或爆記憶體
    effective_model = model_size if has_cuda else "small"

    # 避免使用「請使用繁體字...」等指令型 initial_prompt（容易在低訊噪比片段被 Whisper 回音幻覺）；
    # 繁中轉換統一交由後段 OpenCC s2twp + 台灣慣用語表確保 100% 精準，此處僅在有自訂詞庫時提示詞彙。
    prompt_terms = "、".join(custom_vocabulary[:20]) if custom_vocabulary else ""
    initial_prompt = prompt_terms or None

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = extract_wav_16k(video_path, Path(tmpdir) / "audio.wav")
        audio_np = _load_wav_16k_float32(wav_path)
        model = _get_cached_whisper_model(effective_model, device, compute_type)
        raw_segments, _info = model.transcribe(
            audio_np,
            language="zh",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": max(260, min(min_silence_ms, 400))},
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
        )

        speech_segs: list[EditSegment] = []
        for idx, rs in enumerate(raw_segments):
            no_speech_prob = float(getattr(rs, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(rs, "avg_logprob", 0.0) or 0.0)
            if no_speech_prob > 0.6 and avg_logprob < -1.0:
                continue

            text = (rs.text or "").strip()
            if not text or _HALLUCINATION_RE.search(text):
                continue
            if initial_prompt and text == initial_prompt:
                continue

            s_ms = max(0, int(round(rs.start * 1000)))
            e_ms = min(metadata.duration_ms, int(round(rs.end * 1000)))
            if e_ms <= s_ms:
                continue

            words: list[WordToken] = []
            if getattr(rs, "words", None):
                for w_idx, w in enumerate(rs.words):
                    ws = max(0, int(round(w.start * 1000)))
                    we = min(metadata.duration_ms, int(round(w.end * 1000)))
                    wt = (w.word or "").strip()
                    if not wt:
                        continue
                    words.append(
                        WordToken(
                            id=f"seg{idx}_w{w_idx}",
                            text=wt,
                            start_ms=ws,
                            end_ms=max(ws + 20, we),
                            confidence=round(float(getattr(w, "probability", 0.92) or 0.92), 3),
                        )
                    )

            if words:
                # 依詞級停頓 (>=320ms) 與句界拆開，避免 Whisper 把「講錯半句＋重講完整句」黏在同一段
                sub_clauses = _split_words_into_clause_segments(
                    words,
                    duration_ms=metadata.duration_ms,
                    pause_split_ms=min(320, max(240, min_silence_ms - 80)),
                    comma_pause_ms=180,
                )
                for cs, ce, ctext, cwords in sub_clauses:
                    speech_segs.append(
                        EditSegment(
                            id=f"seg_{uuid.uuid4().hex[:8]}",
                            order=0,
                            start_ms=cs,
                            end_ms=ce,
                            kind="speech",
                            text=ctext,
                            original_text=ctext,
                            words=cwords,
                            words_aligned=True,
                        )
                    )
            else:
                seg = EditSegment(
                    id=f"seg_{uuid.uuid4().hex[:8]}",
                    order=0,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    kind="speech",
                    text=text,
                    original_text=text,
                    words=[],
                    words_aligned=False,
                )
                seg.words = rebuild_word_tokens_for_text(seg)
                speech_segs.append(seg)

    if not speech_segs:
        return [], f"faster-whisper ({effective_model} / {device.upper()})"

    # 在相鄰語音段之間自動補上「靜音氣口」區段，讓時間軸完整覆蓋 0 ~ duration_ms
    merged = _interleave_silence_gaps(speech_segs, metadata.duration_ms, min_silence_ms)
    return merged, f"faster-whisper ({effective_model} / {device.upper()})"


def _interleave_silence_gaps(
    speech_segs: list[EditSegment],
    duration_ms: int,
    min_silence_ms: int,
) -> list[EditSegment]:
    ordered: list[EditSegment] = []
    cursor = 0

    for seg in sorted(speech_segs, key=lambda s: s.start_ms):
        gap = seg.start_ms - cursor
        if gap >= min_silence_ms:
            ordered.append(
                EditSegment(
                    id=f"sil_{uuid.uuid4().hex[:8]}",
                    order=len(ordered),
                    start_ms=cursor,
                    end_ms=seg.start_ms,
                    kind="silence",
                    text=f"[氣口停頓 {gap / 1000:.1f}s]",
                    original_text="",
                    reason=f"空白停頓 {gap / 1000:.1f} 秒",
                )
            )
        seg.order = len(ordered)
        ordered.append(seg)
        cursor = max(cursor, seg.end_ms)

    tail_gap = duration_ms - cursor
    if tail_gap >= min_silence_ms:
        ordered.append(
            EditSegment(
                id=f"sil_{uuid.uuid4().hex[:8]}",
                order=len(ordered),
                start_ms=cursor,
                end_ms=duration_ms,
                kind="silence",
                text=f"[結尾空白 {tail_gap / 1000:.1f}s]",
                original_text="",
                reason=f"結尾靜音 {tail_gap / 1000:.1f} 秒",
            )
        )

    for i, s in enumerate(ordered):
        s.order = i
    return ordered


def _build_segments_from_silences(
    duration_ms: int,
    silences: list[tuple[int, int]],
) -> list[EditSegment]:
    """依據 FFmpeg 靜音區間切分出語音與氣口段（不塞假佔位文字，避免誤判 NG 與錯誤燒錄字幕）。"""
    segments: list[EditSegment] = []
    cursor = 0

    for sil_start, sil_end in sorted(silences):
        sil_start = max(cursor, min(sil_start, duration_ms))
        sil_end = max(sil_start, min(sil_end, duration_ms))

        if sil_start - cursor >= 180:
            segments.append(
                EditSegment(
                    id=f"seg_{uuid.uuid4().hex[:8]}",
                    order=len(segments),
                    start_ms=cursor,
                    end_ms=sil_start,
                    kind="speech",
                    text="",
                    original_text="",
                    words=[],
                    words_aligned=False,
                    reason="尚未辨識文字（需 Whisper）",
                )
            )

        if sil_end - sil_start >= 150:
            gap_sec = (sil_end - sil_start) / 1000.0
            segments.append(
                EditSegment(
                    id=f"sil_{uuid.uuid4().hex[:8]}",
                    order=len(segments),
                    start_ms=sil_start,
                    end_ms=sil_end,
                    kind="silence",
                    text=f"[氣口停頓 {gap_sec:.1f}s]",
                    original_text="",
                    reason=f"靜音停頓 {gap_sec:.1f} 秒",
                )
            )
        cursor = sil_end

    if duration_ms - cursor >= 180 or not segments:
        segments.append(
            EditSegment(
                id=f"seg_{uuid.uuid4().hex[:8]}",
                order=len(segments),
                start_ms=cursor,
                end_ms=duration_ms,
                kind="speech",
                text="",
                original_text="",
                words=[],
                words_aligned=False,
                reason="尚未辨識文字（需 Whisper）",
            )
        )

    for i, s in enumerate(segments):
        s.order = i
    return segments
