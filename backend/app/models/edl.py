"""非破壞性剪輯決策清單 (EDL) 與專案資料模型。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


EngineMode = Literal["free_gpu", "hybrid_gemini", "local_fast"]
SegmentKind = Literal["speech", "silence", "filler", "ng_take", "highlight"]
AspectRatio = Literal["9:16", "16:9", "1:1"]
SubtitleTemplateId = Literal["shorts_pop", "vlog_minimal", "talk_card"]
TransitionType = Literal["none", "fade", "dissolve"]


class WordToken(BaseModel):
    """毫秒級詞語時間標記，用於精準剪輯與逐字高亮字幕。"""

    id: str
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    is_filler: bool = False
    is_deleted: bool = False
    is_emphasis: bool = False


class EditSegment(BaseModel):
    """單一非破壞性時間軸區段（對應逐字稿一句或一段靜音氣口）。"""

    id: str
    order: int
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    kind: SegmentKind = "speech"
    text: str = ""
    original_text: str = ""
    words: list[WordToken] = Field(default_factory=list)
    # True only when word timestamps come from real speech alignment (Whisper);
    # interpolated timings never drive word-level audio cuts.
    words_aligned: bool = False
    is_deleted: bool = False
    reason: str | None = None  # 例如："靜音停頓 1.4s"、"NG 重講段落"、"贅詞"
    highlight_score: float = Field(default=0.5, ge=0.0, le=1.0)
    title_card: str | None = None  # 選填：於此段顯示的重點標題字卡


class MusicTrack(BaseModel):
    """匯入的本機背景音樂設定與節拍分析資訊。"""

    filename: str
    duration_ms: int = 0
    bpm: float | None = None
    beat_times_ms: list[int] = Field(default_factory=list)
    volume_db: float = -12.0
    ducking_enabled: bool = True
    ducking_db: float = -14.0
    enabled: bool = True


class ExportSettings(BaseModel):
    """匯出與視覺風格設定。"""

    aspect_ratio: AspectRatio = "9:16"
    resolution: Literal["720p", "1080p"] = "1080p"
    subtitle_enabled: bool = True
    subtitle_template: SubtitleTemplateId = "shorts_pop"
    transition: TransitionType = "none"
    transition_duration_ms: int = Field(default=220, ge=0, le=800)
    keep_breath_padding_ms: int = Field(default=140, ge=0, le=400)
    audio_fade_ms: int = Field(default=18, ge=0, le=80)


class EngineSettings(BaseModel):
    """可切換 AI 引擎設定（免費 GPU / 混合 Gemini / 本機快速）。"""

    mode: EngineMode = "free_gpu"
    whisper_model: Literal["small", "medium", "large-v3-turbo"] = "large-v3-turbo"
    # 選配混合模式預設使用官方文件標示「免費層可用」的模型，維持 $0 底線
    gemini_model: str = "gemini-4-hydrogen"
    # 注意：API Key 僅在記憶體/請求中傳遞，預設不寫入磁碟專案檔
    custom_vocabulary: list[str] = Field(default_factory=list)
    silence_threshold_db: float = -34.0
    min_silence_ms: int = 450


class MediaMetadata(BaseModel):
    """原始上傳影片的技術中繼資料。"""

    filename: str
    duration_ms: int = 0
    width: int = 1080
    height: int = 1920
    fps: float = 30.0
    has_audio: bool = True
    size_bytes: int = 0
    is_hdr: bool = False  # iPhone HLG / Dolby Vision 等 HDR 影片需色調映射
    has_preview_proxy: bool = False


class ExportRecord(BaseModel):
    """已完成匯出的成品紀錄。"""

    export_id: str
    filename: str
    created_at: str
    duration_ms: int
    size_bytes: int
    aspect_ratio: AspectRatio
    subtitle_template: SubtitleTemplateId


class ProjectState(BaseModel):
    """完整剪輯專案狀態（所有 UI 與渲染皆以此為單一真實來源）。"""

    id: str
    title: str
    video_type: Literal["shorts", "talking_head", "vlog"] = "shorts"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: Literal["empty", "uploaded", "analyzed", "rendering", "ready"] = "empty"
    media: MediaMetadata | None = None
    music: MusicTrack | None = None
    segments: list[EditSegment] = Field(default_factory=list)
    export_settings: ExportSettings = Field(default_factory=ExportSettings)
    engine_settings: EngineSettings = Field(default_factory=EngineSettings)
    exports: list[ExportRecord] = Field(default_factory=list)
    ai_notes: list[str] = Field(default_factory=list)
    can_undo: bool = False
    can_redo: bool = False


class AnalyzeRequest(BaseModel):
    """觸發語音對齊、台灣繁中校對與靜音/NG 分析請求。"""

    engine_mode: EngineMode | None = None
    gemini_api_key: str | None = None
    custom_vocabulary: list[str] | None = None
    silence_threshold_db: float | None = None
    min_silence_ms: int | None = None
    auto_mark_cuts: bool = True


class AiCommandRequest(BaseModel):
    """AI 對話式剪輯指令請求。"""

    instruction: str = Field(min_length=1, max_length=1000)
    engine_mode: EngineMode | None = None
    gemini_api_key: str | None = None


class AiCommandResponse(BaseModel):
    """AI 對話式剪輯回應與已套用操作摘要。"""

    reply: str
    actions_applied: list[str]
    engine_used: str
    project: ProjectState


class SmartCutRequest(BaseModel):
    """一鍵智慧清理設定（去氣口 / 去贅詞 / 去 NG 句 / 還原全部）。"""

    remove_silence: bool = True
    remove_fillers: bool = True
    remove_ng_takes: bool = True
    restore_all: bool = False


class SegmentsPatchRequest(BaseModel):
    """批量更新時間軸區段（刪除/還原/改字/調順序/加字卡）。"""

    segments: list[EditSegment]
    action_label: str = "更新逐字稿與剪點"
