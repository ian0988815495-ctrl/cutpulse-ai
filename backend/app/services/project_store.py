"""專案儲存層：非破壞性 EDL 持久化、Undo/Redo 歷史管理、與內建台灣口播 Demo 影片產生器。"""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import PROJECTS_DIR
from app.engines.speech_aligner import probe_media
from app.engines.tw_corrector import rebuild_word_tokens_for_text, refine_segments_taiwan
from app.models.edl import EditSegment, ProjectState


class ProjectStore:
    """檔案系統型專案管理器（零資料庫依賴，本機與 Colab 皆可即開即用）。"""

    def __init__(self, root_dir: Path = PROJECTS_DIR) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._undo_stack: dict[str, list[str]] = {}
        self._redo_stack: dict[str, list[str]] = {}

    def project_dir(self, project_id: str) -> Path:
        safe_id = "".join(ch for ch in project_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id:
            raise ValueError("無效的專案 ID")
        return self.root_dir / safe_id

    def state_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def source_video_path(self, project: ProjectState) -> Path | None:
        if not project.media:
            return None
        path = self.project_dir(project.id) / "media" / project.media.filename
        return path if path.exists() else None

    def preview_proxy_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "media" / "preview_proxy.mp4"

    def chunks_dir(self, project_id: str, upload_id: str) -> Path:
        safe_uid = "".join(ch for ch in upload_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_uid:
            raise ValueError("無效的上傳 ID")
        d = self.project_dir(project_id) / "chunks" / safe_uid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def music_file_path(self, project: ProjectState) -> Path | None:
        if not project.music:
            return None
        path = self.project_dir(project.id) / "music" / project.music.filename
        return path if path.exists() else None

    def exports_dir(self, project_id: str) -> Path:
        d = self.project_dir(project_id) / "exports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def list_projects(self) -> list[ProjectState]:
        projects: list[ProjectState] = []
        for pdir in sorted(self.root_dir.iterdir(), reverse=True):
            spath = pdir / "project.json"
            if spath.is_file():
                try:
                    data = json.loads(spath.read_text(encoding="utf-8"))
                    proj = ProjectState.model_validate(data)
                    proj.can_undo = bool(self._undo_stack.get(proj.id))
                    proj.can_redo = bool(self._redo_stack.get(proj.id))
                    projects.append(proj)
                except Exception:
                    continue
        projects.sort(key=lambda p: p.updated_at, reverse=True)
        return projects

    def get(self, project_id: str) -> ProjectState | None:
        spath = self.state_path(project_id)
        if not spath.is_file():
            return None
        data = json.loads(spath.read_text(encoding="utf-8"))
        proj = ProjectState.model_validate(data)
        proj.can_undo = bool(self._undo_stack.get(proj.id))
        proj.can_redo = bool(self._redo_stack.get(proj.id))
        return proj

    def create(self, title: str, video_type: str = "shorts") -> ProjectState:
        pid = f"proj_{uuid.uuid4().hex[:8]}"
        pdir = self.project_dir(pid)
        (pdir / "media").mkdir(parents=True, exist_ok=True)
        (pdir / "music").mkdir(parents=True, exist_ok=True)
        (pdir / "exports").mkdir(parents=True, exist_ok=True)

        aspect = "9:16" if video_type == "shorts" else "16:9"
        template = "shorts_pop" if video_type == "shorts" else ("vlog_minimal" if video_type == "vlog" else "talk_card")

        project = ProjectState(
            id=pid,
            title=title.strip() or "未命名剪輯專案",
            video_type=video_type if video_type in ("shorts", "talking_head", "vlog") else "shorts",
        )
        project.export_settings.aspect_ratio = aspect  # type: ignore[assignment]
        project.export_settings.subtitle_template = template  # type: ignore[assignment]
        self.save(project, record_undo=False)
        return project

    def save(self, project: ProjectState, record_undo: bool = True) -> ProjectState:
        if record_undo:
            existing = self.get(project.id)
            if existing is not None:
                stack = self._undo_stack.setdefault(project.id, [])
                stack.append(existing.model_dump_json())
                if len(stack) > 30:
                    del stack[0]
                self._redo_stack[project.id] = []

        project.updated_at = datetime.now(timezone.utc).isoformat()
        project.can_undo = bool(self._undo_stack.get(project.id))
        project.can_redo = bool(self._redo_stack.get(project.id))

        spath = self.state_path(project.id)
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(project.model_dump_json(indent=2), encoding="utf-8")
        return project

    def undo(self, project_id: str) -> ProjectState | None:
        stack = self._undo_stack.get(project_id)
        current = self.get(project_id)
        if not stack or current is None:
            return current
        prev_json = stack.pop()
        self._redo_stack.setdefault(project_id, []).append(current.model_dump_json())
        restored = ProjectState.model_validate_json(prev_json)
        return self.save(restored, record_undo=False)

    def redo(self, project_id: str) -> ProjectState | None:
        rstack = self._redo_stack.get(project_id)
        current = self.get(project_id)
        if not rstack or current is None:
            return current
        next_json = rstack.pop()
        self._undo_stack.setdefault(project_id, []).append(current.model_dump_json())
        restored = ProjectState.model_validate_json(next_json)
        return self.save(restored, record_undo=False)

    def create_demo_project(self) -> ProjectState:
        """
        使用 FFmpeg 即時生成一支真實可播放、可真實匯出的 14 秒台灣口播示範片，
        內含空白氣口、口語贅詞、講錯重講 (NG Take) 與簡轉繁誤詞，讓使用者開箱 10 秒體驗完整精準剪輯流程！
        """
        project = self.create(title="示範專案｜3 個免費 AI 剪片秘訣", video_type="shorts")
        pdir = self.project_dir(project.id)
        video_path = pdir / "media" / "demo_shorts_tw.mp4"
        music_path = pdir / "music" / "demo_lofi_beat.wav"

        # 生成 14 秒 720x1280 質感深暖炭底動態波紋影片＋模擬語音起伏音軌
        cmd_vid = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#191817:s=720x1280:r=30:d=14",
            "-f",
            "lavfi",
            "-i",
            (
                "aevalsrc="
                "'0.22*sin(2*PI*220*t)*(between(t,0.0,2.2)+between(t,3.4,5.6)+between(t,6.4,8.6)+between(t,9.6,13.6))"
                "+0.12*sin(2*PI*330*t)*(between(t,3.4,5.6)+between(t,9.6,13.6))'"
                ":s=48000:d=14"
            ),
            "-vf",
            (
                "drawbox=x=60:y=220:w=600:h=840:color=#262421@0.85:t=fill,"
                "drawbox=x=90:y=260:w=540:h=4:color=#E8873A@0.9:t=fill,"
                "drawbox=x='90+mod(t*120,460)':y=260:w=80:h=4:color=#F4F3EE:t=fill"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        subprocess.run(cmd_vid, check=True, timeout=60)

        # 生成 14 秒柔和免費背景節拍音軌
        cmd_bgm = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='0.18*sin(2*PI*130.81*t)*exp(-3*mod(t,0.5))+0.10*sin(2*PI*196*t)':s=44100:d=14",
            str(music_path),
        ]
        subprocess.run(cmd_bgm, check=True, timeout=30)

        project.media = probe_media(video_path)
        from app.engines.music_analyzer import analyze_music_file

        project.music = analyze_music_file(music_path)

        # 刻意包含：簡轉繁用語（視頻/軟件）、氣口停頓、講錯重講 NG 片段、口語贅詞、精彩金句
        raw_segments = [
            EditSegment(
                id="demo_s1",
                order=0,
                start_ms=0,
                end_ms=2200,
                kind="speech",
                text="哈囉大家好，今天要分享這個免費AI剪輯視頻...",
                original_text="哈囉大家好，今天要分享這個免費AI剪輯視頻...",
            ),
            EditSegment(
                id="demo_sil1",
                order=1,
                start_ms=2200,
                end_ms=3400,
                kind="silence",
                text="[氣口停頓 1.2s]",
                reason="靜音停頓 1.2 秒",
            ),
            EditSegment(
                id="demo_s2",
                order=2,
                start_ms=3400,
                end_ms=5600,
                kind="speech",
                text="哈囉大家好，今天要分享這個完全免費的 AI 剪輯軟件！",
                original_text="哈囉大家好，今天要分享這個完全免費的 AI 剪輯軟件！",
                title_card="完全免費 AI 剪片",
            ),
            EditSegment(
                id="demo_f1",
                order=3,
                start_ms=5600,
                end_ms=6400,
                kind="speech",
                text="嗯...那個",
                original_text="嗯...那個",
            ),
            EditSegment(
                id="demo_s3",
                order=4,
                start_ms=6400,
                end_ms=8600,
                kind="speech",
                text="你講錯重講的時候它會自動保留最後一遍。",
                original_text="你講錯重講的時候它會自動保留最後一遍。",
            ),
            EditSegment(
                id="demo_sil2",
                order=5,
                start_ms=8600,
                end_ms=9600,
                kind="silence",
                text="[氣口停頓 1.0s]",
                reason="靜音停頓 1.0 秒",
            ),
            EditSegment(
                id="demo_s4",
                order=6,
                start_ms=9600,
                end_ms=13600,
                kind="speech",
                text="用 iPhone 搭配免費 GPU，三分鐘就能剪出高畫質台灣繁中短影音！",
                original_text="用 iPhone 搭配免費 GPU，三分鐘就能剪出高畫質台灣繁中短影音！",
            ),
        ]
        for s in raw_segments:
            if s.kind != "silence":
                s.words = rebuild_word_tokens_for_text(s)

        refined, notes = refine_segments_taiwan(
            raw_segments,
            custom_vocabulary=["iPhone", "AI", "GPU"],
            auto_mark_cuts=True,
        )
        project.segments = refined
        project.ai_notes = notes
        project.status = "analyzed"
        return self.save(project, record_undo=False)
