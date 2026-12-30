"""CutPulse AI (精剪 AI Studio) FastAPI 主服務。

同時提供完整剪輯 API（支援分塊上傳、非同步背景作業輪詢、預覽代理串流、Range 206）
與靜態託管編譯後的 iPhone PWA 前端，讓使用者透過 Google Colab 單一 HTTPS 網址即可在 iPhone 直接使用。
"""

from __future__ import annotations

import logging
import mimetypes
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import FRONTEND_DIST_DIR, detect_hardware_capabilities
from app.engines.ai_router import enhance_analysis_with_gemini, execute_ai_edit_command
from app.engines.music_analyzer import analyze_music_file
from app.engines.speech_aligner import create_preview_proxy, probe_media, transcribe_and_align
from app.engines.tw_corrector import rebuild_word_tokens_for_text, refine_segments_taiwan
from app.engines.video_renderer import render_project_video
from app.models.edl import (
    AiCommandRequest,
    AiCommandResponse,
    AnalyzeRequest,
    EngineSettings,
    ExportSettings,
    MusicTrack,
    ProjectState,
    SegmentsPatchRequest,
    SmartCutRequest,
)
from app.services.project_store import ProjectStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("cutpulse")

app = FastAPI(title="CutPulse AI 精剪工作室", version="0.2.0")

# 允許來自獨立前端、Colab Tunnel 或本機開發伺服器的跨網域請求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = ProjectStore()

# ---------------------------------------------------------------------------
# 背景作業排程器（解決 Cloudflare Quick Tunnel ~100 秒單次請求逾時問題）
# 使用單一執行緒佇列避免免費 Colab T4 同時跑多個 Whisper/FFmpeg 造成爆記憶體
# ---------------------------------------------------------------------------
_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cutpulse-job")
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}

ALLOWED_VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
VIDEO_MIME_MAP = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}


class JobStatus(BaseModel):
    job_id: str
    project_id: str
    kind: Literal["analyze", "export", "proxy"]
    status: Literal["queued", "running", "done", "error"]
    progress: int = 0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str
    updated_at: str


class ChunkUploadResponse(BaseModel):
    completed: bool
    received_chunks: int
    total_chunks: int
    project: ProjectState | None = None
    proxy_job_id: str | None = None


class CreateProjectBody(BaseModel):
    title: str = "未命名影片專案"
    video_type: str = "shorts"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _create_job(project_id: str, kind: Literal["analyze", "export", "proxy"], message: str) -> dict[str, Any]:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    now = _now_iso()
    record: dict[str, Any] = {
        "job_id": job_id,
        "project_id": project_id,
        "kind": kind,
        "status": "queued",
        "progress": 5,
        "message": message,
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = record
        # 只保留最近 200 筆避免長時間運行累積過多記憶體
        if len(_JOBS) > 200:
            oldest = list(_JOBS.keys())[: len(_JOBS) - 200]
            for k in oldest:
                if _JOBS[k]["status"] in ("done", "error"):
                    del _JOBS[k]
    return dict(record)


def _update_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        if not rec:
            return
        rec.update(fields)
        rec["updated_at"] = _now_iso()


def _get_job(job_id: str) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        rec = _JOBS.get(job_id)
        return dict(rec) if rec else None


def _schedule_proxy_job(project_id: str, source_path: Path, is_hdr: bool) -> str:
    job = _create_job(project_id, "proxy", "正在背景建立手機流暢預覽代理檔...")
    job_id = job["job_id"]

    def _run() -> None:
        _update_job(job_id, status="running", progress=25, message="FFmpeg 正在轉出 SDR 輕量預覽檔...")
        try:
            proxy_path = store.preview_proxy_path(project_id)
            create_preview_proxy(source_path, proxy_path, is_hdr=is_hdr)
            fresh = store.get(project_id)
            if fresh and fresh.media:
                fresh.media.has_preview_proxy = True
                store.save(fresh, record_undo=False)
            _update_job(
                job_id,
                status="done",
                progress=100,
                message="輕量預覽代理檔已就緒",
                result={"has_preview_proxy": True},
            )
        except Exception as exc:
            logger.warning("建立預覽代理檔失敗（不影響原始檔預覽與匯出）: %s", exc)
            _update_job(job_id, status="error", progress=100, message="預覽代理建立失敗", error=str(exc))

    _JOB_EXECUTOR.submit(_run)
    return job_id


def _finalize_uploaded_video(project_id: str, dest: Path, orig_name: str) -> tuple[ProjectState, str | None]:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    # 清除舊預覽代理檔，避免新影片誤用到舊代理
    old_proxy = store.preview_proxy_path(project_id)
    old_proxy.unlink(missing_ok=True)

    try:
        proj.media = probe_media(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"無法讀取影片資訊：{exc}") from exc

    proj.media.has_preview_proxy = False
    proj.status = "uploaded"
    proj.segments = []
    hdr_tag = "｜偵測到 HDR，將自動套用 SDR 色調映射" if proj.media.is_hdr else ""
    proj.ai_notes = [
        f"已匯入影片：{orig_name}（{proj.media.width}×{proj.media.height}, {proj.media.duration_ms / 1000:.1f}秒{hdr_tag}）"
    ]
    saved = store.save(proj, record_undo=False)

    proxy_job_id: str | None = None
    needs_proxy = proj.media.is_hdr or dest.suffix.lower() == ".mov" or proj.media.size_bytes > 15 * 1024 * 1024
    if needs_proxy:
        proxy_job_id = _schedule_proxy_job(project_id, dest, is_hdr=proj.media.is_hdr)

    return saved, proxy_job_id


@app.get("/api/health")
def health_check() -> dict:
    """回傳伺服器狀態與目前環境的免費 GPU / FFmpeg / AI 引擎能力。"""
    return {
        "ok": True,
        "service": "CutPulse AI (精剪 AI Studio)",
        "capabilities": detect_hardware_capabilities(),
    }


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def get_job_status(job_id: str) -> JobStatus:
    """查詢背景分析／渲染／預覽代理作業進度與結果。"""
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到此背景作業（可能伺服器已重啟）")
    return JobStatus(**job)


@app.get("/api/projects", response_model=list[ProjectState])
def list_projects() -> list[ProjectState]:
    return store.list_projects()


@app.post("/api/projects", response_model=ProjectState)
def create_project(body: CreateProjectBody) -> ProjectState:
    return store.create(title=body.title, video_type=body.video_type)


@app.post("/api/projects/demo", response_model=ProjectState)
def create_demo_project() -> ProjectState:
    """建立含真實影片、氣口、贅詞與 NG 重講片段的台灣口播示範專案。"""
    return store.create_demo_project()


@app.get("/api/projects/{project_id}", response_model=ProjectState)
def get_project(project_id: str) -> ProjectState:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    return proj


@app.post("/api/projects/{project_id}/upload", response_model=ProjectState)
async def upload_video(project_id: str, file: UploadFile = File(...)) -> ProjectState:
    """單次上傳（適合 < 80 MB 檔案；大檔請使用 /upload-chunk 避開 Cloudflare 100 MB 限制）。"""
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    orig_name = Path(file.filename or "input.mp4").name
    ext = Path(orig_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支援的影片格式：{ext}（支援 MP4 / MOV / M4V / WebM）")

    media_dir = store.project_dir(project_id) / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / f"source{ext}"

    with dest.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    saved, _proxy_job = _finalize_uploaded_video(project_id, dest, orig_name)
    return saved


@app.post("/api/projects/{project_id}/upload-chunk", response_model=ChunkUploadResponse)
async def upload_video_chunk(
    project_id: str,
    upload_id: str = Form(...),
    index: int = Form(...),
    total: int = Form(...),
    filename: str = Form(...),
    file: UploadFile = File(...),
) -> ChunkUploadResponse:
    """分塊上傳端點（每塊建議 8 MB，可完整繞過免費 Cloudflare Tunnel 單次請求 100 MB 上限）。"""
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    if total < 1 or index < 0 or index >= total:
        raise HTTPException(status_code=400, detail="無效的分塊索引或總分塊數")

    orig_name = Path(filename or "input.mp4").name
    ext = Path(orig_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支援的影片格式：{ext}（支援 MP4 / MOV / M4V / WebM）")

    cdir = store.chunks_dir(project_id, upload_id)
    part_path = cdir / f"{index:06d}.part"
    with part_path.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    received = len(list(cdir.glob("*.part")))
    if received < total:
        return ChunkUploadResponse(completed=False, received_chunks=received, total_chunks=total)

    # 檢查 0..total-1 是否全數到齊後依序組裝
    part_files = [cdir / f"{i:06d}.part" for i in range(total)]
    if not all(p.is_file() for p in part_files):
        return ChunkUploadResponse(completed=False, received_chunks=received, total_chunks=total)

    media_dir = store.project_dir(project_id) / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / f"source{ext}"

    try:
        with dest.open("wb") as out_f:
            for p in part_files:
                with p.open("rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
    finally:
        shutil.rmtree(cdir, ignore_errors=True)

    saved, proxy_job_id = _finalize_uploaded_video(project_id, dest, orig_name)
    return ChunkUploadResponse(
        completed=True,
        received_chunks=total,
        total_chunks=total,
        project=saved,
        proxy_job_id=proxy_job_id,
    )


@app.post("/api/projects/{project_id}/music", response_model=ProjectState)
async def upload_music(project_id: str, file: UploadFile = File(...)) -> ProjectState:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    orig_name = Path(file.filename or "bgm.mp3").name
    ext = Path(orig_name).suffix.lower() or ".mp3"
    if ext not in (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"):
        raise HTTPException(status_code=400, detail=f"不支援的音樂格式：{ext}")

    music_dir = store.project_dir(project_id) / "music"
    music_dir.mkdir(parents=True, exist_ok=True)
    dest = music_dir / f"bgm{ext}"

    with dest.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    try:
        proj.music = analyze_music_file(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"音樂分析失敗：{exc}") from exc

    bpm_desc = f"偵測節奏約 {proj.music.bpm:.0f} BPM" if proj.music.bpm else "已完成音軌載入"
    proj.ai_notes.append(f"已匯入背景音樂：{orig_name}（{bpm_desc}，已開啟人聲自動閃避）")
    return store.save(proj, record_undo=True)


@app.patch("/api/projects/{project_id}/music", response_model=ProjectState)
def update_music_settings(project_id: str, track: MusicTrack) -> ProjectState:
    proj = store.get(project_id)
    if not proj or not proj.music:
        raise HTTPException(status_code=404, detail="專案尚未匯入背景音樂")
    proj.music.volume_db = track.volume_db
    proj.music.ducking_enabled = track.ducking_enabled
    proj.music.ducking_db = track.ducking_db
    proj.music.enabled = track.enabled
    return store.save(proj, record_undo=True)


@app.post("/api/projects/{project_id}/analyze", response_model=JobStatus)
def analyze_project(project_id: str, req: AnalyzeRequest) -> JobStatus:
    """排程背景語音辨識、空白氣口切分、台灣繁中校對與 NG 重講偵測，立即回傳 job_id 供前端輪詢。"""
    proj = store.get(project_id)
    if not proj or not proj.media:
        raise HTTPException(status_code=404, detail="請先上傳影片再進行 AI 分析")

    video_path = store.source_video_path(proj)
    if not video_path:
        raise HTTPException(status_code=404, detail="找不到原始影片檔案")

    # 預先套用引擎設定並存檔，避免背景作業期間設定遺失
    if req.engine_mode:
        proj.engine_settings.mode = req.engine_mode
    if req.custom_vocabulary is not None:
        proj.engine_settings.custom_vocabulary = req.custom_vocabulary
    if req.silence_threshold_db is not None:
        proj.engine_settings.silence_threshold_db = req.silence_threshold_db
    if req.min_silence_ms is not None:
        proj.engine_settings.min_silence_ms = req.min_silence_ms
    store.save(proj, record_undo=False)

    job = _create_job(project_id, "analyze", "已加入分析佇列，準備執行語音對齊...")
    job_id = job["job_id"]
    req_snapshot = req.model_copy()

    def _run_analyze() -> None:
        try:
            _update_job(job_id, status="running", progress=15, message="正在執行毫秒級語音辨識與靜音氣口偵測...")
            fresh = store.get(project_id)
            if not fresh or not fresh.media:
                raise RuntimeError("專案或媒體資料已不存在")
            vpath = store.source_video_path(fresh)
            if not vpath:
                raise RuntimeError("原始影片檔案遺失")

            segments, _engine_label, align_notes = transcribe_and_align(
                video_path=vpath,
                metadata=fresh.media,
                whisper_model_size=fresh.engine_settings.whisper_model,
                silence_threshold_db=fresh.engine_settings.silence_threshold_db,
                min_silence_ms=fresh.engine_settings.min_silence_ms,
                custom_vocabulary=fresh.engine_settings.custom_vocabulary,
            )

            _update_job(job_id, progress=65, message="正在執行台灣繁中校對與 NG 重講偵測...")
            refined, tw_notes = refine_segments_taiwan(
                segments=segments,
                custom_vocabulary=fresh.engine_settings.custom_vocabulary,
                auto_mark_cuts=req_snapshot.auto_mark_cuts,
            )

            gemini_notes: list[str] = []
            if fresh.engine_settings.mode == "hybrid_gemini":
                _update_job(job_id, progress=82, message="正在呼叫 Gemini 免費層模型進行語意精校...")
                refined, gemini_notes = enhance_analysis_with_gemini(
                    segments=refined,
                    custom_vocabulary=fresh.engine_settings.custom_vocabulary,
                    gemini_api_key=req_snapshot.gemini_api_key,
                    model_name=fresh.engine_settings.gemini_model,
                )

            # 重新讀取最新專案再寫入分析結果，確保不覆蓋期間產生的預覽代理標記
            latest = store.get(project_id) or fresh
            latest.segments = refined
            latest.ai_notes = align_notes + tw_notes + gemini_notes
            latest.status = "analyzed"
            saved = store.save(latest, record_undo=True)

            _update_job(
                job_id,
                status="done",
                progress=100,
                message="AI 語音與 NG 分析完成！",
                result={"project": saved.model_dump()},
            )
        except Exception as exc:
            logger.exception("背景 AI 分析失敗")
            _update_job(job_id, status="error", progress=100, message="AI 分析失敗", error=str(exc))

    _JOB_EXECUTOR.submit(_run_analyze)
    return JobStatus(**job)


@app.patch("/api/projects/{project_id}/segments", response_model=ProjectState)
def patch_segments(project_id: str, body: SegmentsPatchRequest) -> ProjectState:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    for i, seg in enumerate(body.segments):
        seg.order = i
        if seg.kind != "silence" and seg.text.strip() and not seg.words:
            seg.words = rebuild_word_tokens_for_text(seg)
            seg.words_aligned = False
    proj.segments = body.segments
    return store.save(proj, record_undo=True)


@app.post("/api/projects/{project_id}/smart-cut", response_model=ProjectState)
def smart_cut(project_id: str, req: SmartCutRequest) -> ProjectState:
    """一鍵智慧清理：只對勾選為 True 的項目進行刪除（不會把其他已刪項目還原）；restore_all=True 才全部還原。"""
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    if req.restore_all:
        for s in proj.segments:
            s.is_deleted = False
            for w in s.words:
                w.is_deleted = False
        return store.save(proj, record_undo=True)

    for s in proj.segments:
        if req.remove_silence and s.kind == "silence":
            s.is_deleted = True
        if req.remove_fillers:
            if s.kind == "filler":
                s.is_deleted = True
            for w in s.words:
                if w.is_filler:
                    w.is_deleted = True
        if req.remove_ng_takes and s.kind == "ng_take":
            s.is_deleted = True
    return store.save(proj, record_undo=True)


@app.patch("/api/projects/{project_id}/settings/export", response_model=ProjectState)
def update_export_settings(project_id: str, settings: ExportSettings) -> ProjectState:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    proj.export_settings = settings
    return store.save(proj, record_undo=True)


@app.patch("/api/projects/{project_id}/settings/engine", response_model=ProjectState)
def update_engine_settings(project_id: str, settings: EngineSettings) -> ProjectState:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    proj.engine_settings = settings
    return store.save(proj, record_undo=False)


@app.post("/api/projects/{project_id}/ai-command", response_model=AiCommandResponse)
def run_ai_command(project_id: str, req: AiCommandRequest) -> AiCommandResponse:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    reply, actions, engine_used = execute_ai_edit_command(
        project=proj,
        instruction=req.instruction,
        engine_mode=req.engine_mode,
        gemini_api_key=req.gemini_api_key,
    )
    saved = store.save(proj, record_undo=bool(actions))
    return AiCommandResponse(
        reply=reply,
        actions_applied=actions,
        engine_used=engine_used,
        project=saved,
    )


@app.post("/api/projects/{project_id}/undo", response_model=ProjectState)
def undo_project(project_id: str) -> ProjectState:
    proj = store.undo(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    return proj


@app.post("/api/projects/{project_id}/redo", response_model=ProjectState)
def redo_project(project_id: str) -> ProjectState:
    proj = store.redo(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    return proj


@app.post("/api/projects/{project_id}/export", response_model=JobStatus)
def export_project(project_id: str) -> JobStatus:
    """排程背景 FFmpeg 精準剪輯與繁中字幕燒錄，立即回傳 job_id 供前端輪詢（免受 Tunnel 100 秒逾時限制）。"""
    proj = store.get(project_id)
    if not proj or not proj.media:
        raise HTTPException(status_code=404, detail="找不到專案或尚未上傳影片")

    source_video = store.source_video_path(proj)
    if not source_video:
        raise HTTPException(status_code=404, detail="原始影片檔案遺失")

    # 預檢至少有一段未刪除，快速回饋 400
    if not any(not s.is_deleted and s.end_ms > s.start_ms for s in proj.segments):
        raise HTTPException(status_code=400, detail="目前所有片段都被標記為刪除了，請至少保留一個片段再匯出！")

    job = _create_job(project_id, "export", "已加入匯出佇列，準備啟動 FFmpeg 渲染...")
    job_id = job["job_id"]

    def _run_export() -> None:
        try:
            _update_job(job_id, status="running", progress=20, message="正在生成繁中 ASS 字幕與人聲閃避管線...")
            snap = store.get(project_id)
            if not snap or not snap.media:
                raise RuntimeError("找不到專案或影片")
            src_video = store.source_video_path(snap)
            if not src_video:
                raise RuntimeError("原始影片檔案遺失")
            music_path = store.music_file_path(snap)

            _update_job(job_id, progress=45, message="FFmpeg 正在進行高畫質剪輯、字幕燒錄與音軌混音...")
            record = render_project_video(
                project=snap,
                source_video=src_video,
                music_file=music_path,
                output_dir=store.exports_dir(project_id),
            )

            # 重新載入最新專案狀態後再寫入匯出紀錄，避免覆蓋渲染期間使用者的其他編輯
            latest = store.get(project_id) or snap
            latest.exports.insert(0, record)
            latest.status = "ready"
            saved = store.save(latest, record_undo=False)

            _update_job(
                job_id,
                status="done",
                progress=100,
                message="MP4 成片匯出完成！",
                result={"export": record.model_dump(), "project": saved.model_dump()},
            )
        except Exception as exc:
            logger.exception("背景渲染失敗")
            _update_job(job_id, status="error", progress=100, message="影片匯出失敗", error=str(exc))

    _JOB_EXECUTOR.submit(_run_export)
    return JobStatus(**job)


@app.get("/api/projects/{project_id}/media")
def stream_source_video(
    project_id: str,
    original: bool = Query(default=False),
) -> FileResponse:
    """串流預覽影片（優先回傳 SDR 輕量預覽代理檔；自動支援 HTTP Range 206 供 iOS Safari 拖拉）。"""
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")

    proxy_path = store.preview_proxy_path(project_id)
    if not original and proxy_path.is_file():
        return FileResponse(proxy_path, media_type="video/mp4", filename=proxy_path.name)

    vpath = store.source_video_path(proj)
    if not vpath:
        raise HTTPException(status_code=404, detail="尚未上傳影片")
    mime = VIDEO_MIME_MAP.get(vpath.suffix.lower()) or mimetypes.guess_type(vpath.name)[0] or "video/mp4"
    return FileResponse(vpath, media_type=mime, filename=vpath.name)


@app.get("/api/projects/{project_id}/music-file")
def stream_music_file(project_id: str) -> FileResponse:
    proj = store.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="找不到此專案")
    mpath = store.music_file_path(proj)
    if not mpath:
        raise HTTPException(status_code=404, detail="尚未上傳音樂")
    mime = mimetypes.guess_type(mpath.name)[0] or "audio/mpeg"
    return FileResponse(mpath, media_type=mime, filename=mpath.name)


@app.get("/api/projects/{project_id}/exports/{filename}")
def download_export(project_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = store.exports_dir(project_id) / safe_name
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail="找不到匯出影片")
    return FileResponse(
        fpath,
        media_type="video/mp4",
        filename=safe_name,
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


# 若前端已建置 (frontend/dist)，直接於同網域掛載，讓 Colab 單一網址同時打開 App + API！
if FRONTEND_DIST_DIR.is_dir():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_pwa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
