"""CutPulse AI 完整端到端測試套件：
驗證 NG 重講真陽性與反誤判、字幕零截斷與無漂移高亮、音訊剪輯禁區/合併/詞級去贅詞、
精準 ducking_db 表達式、分塊上傳、非同步作業輪詢、HTTP Range 206、FFmpeg 燒錄視覺幀比對，
以及選配真實語音 (espeak-ng + faster-whisper) NG 偵測。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.engines.ai_router import execute_ai_edit_command  # noqa: E402
from app.engines.music_analyzer import analyze_music_file  # noqa: E402
from app.engines.speech_aligner import _build_segments_from_silences, probe_media, transcribe_and_align  # noqa: E402
from app.engines.tw_corrector import (  # noqa: E402
    normalize_taiwan_text,
    rebuild_word_tokens_for_text,
    refine_segments_taiwan,
)
from app.engines.video_renderer import (  # noqa: E402
    _build_ducking_volume_expr,
    _compute_kept_timeline,
    _escape_ass_text,
    _wrap_zh_line,
    generate_ass_subtitle,
    render_project_video,
)
from app.main import app  # noqa: E402
from app.models.edl import EditSegment, WordToken  # noqa: E402
from app.services.project_store import ProjectStore  # noqa: E402


def _poll_job(client: TestClient, job_id: str, timeout_sec: float = 120.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200, res.text
        data = res.json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.15)
    raise AssertionError(f"Job {job_id} timed out after {timeout_sec}s")


def test_taiwan_text_normalization():
    raw = "這個免費軟件可以剪輯高清視頻項目，支援 iphone 與 ai！"
    out = normalize_taiwan_text(raw, custom_vocabulary=["iPhone", "AI"])
    assert "軟體" in out
    assert "高畫質" in out
    assert "影片" in out
    assert "專案" in out
    assert "iPhone" in out
    assert "AI" in out


def test_ng_retake_true_positives_including_merged_split_and_chain():
    """驗證四大 NG 真陽性情境：半句卡詞、說重來回溯、合併句切分保留正確句、連續重講 3 遍留最後一遍。"""
    segs = [
        # 情境 1：半句卡詞後重講
        EditSegment(id="a1", order=0, start_ms=0, end_ms=1500, kind="speech", text="今天要教大家三個..."),
        EditSegment(id="a_sil", order=1, start_ms=1500, end_ms=2100, kind="silence", text="[氣口 0.6s]"),
        EditSegment(id="a2", order=2, start_ms=2100, end_ms=4200, kind="speech", text="今天要教大家三個免費剪片技巧！"),
        # 情境 2：講錯後獨立說「啊講錯了重來」 -> 連帶刪 b1、b2，保留 b3
        EditSegment(id="b1", order=3, start_ms=4200, end_ms=6000, kind="speech", text="這套工具每個月要付三百元"),
        EditSegment(id="b2", order=4, start_ms=6000, end_ms=6800, kind="speech", text="啊講錯了重來"),
        EditSegment(id="b3", order=5, start_ms=6800, end_ms=9000, kind="speech", text="這套工具完全免費零月費！"),
        # 情境 3：Whisper 將「啊講錯了重來＋正確重講」合併為單段 -> 應切分並刪 m1 + m2_a，保留 m2_b！
        EditSegment(id="m1", order=6, start_ms=9200, end_ms=11000, kind="speech", text="這台手機只要三千元"),
        EditSegment(id="m2", order=7, start_ms=11000, end_ms=14800, kind="speech", text="啊講錯了重來這套軟體完全免費不用綁卡"),
        # 情境 4：連續重講 3 遍 -> 自動標記前兩遍為 NG，只留最後一遍 c3
        EditSegment(id="c1", order=8, start_ms=15000, end_ms=17000, kind="speech", text="記得幫我按讚訂閱分享"),
        EditSegment(id="c2", order=9, start_ms=17000, end_ms=19000, kind="speech", text="記得幫我按讚訂閱加分享"),
        EditSegment(id="c3", order=10, start_ms=19000, end_ms=21500, kind="speech", text="記得幫我按讚、訂閱加上分享給朋友喔！"),
    ]

    refined, notes = refine_segments_taiwan(segs, auto_mark_cuts=True)
    by_id = {s.id: s for s in refined}

    assert by_id["a1"].kind == "ng_take" and by_id["a1"].is_deleted is True
    assert by_id["a2"].is_deleted is False

    assert by_id["b1"].kind == "ng_take" and by_id["b1"].is_deleted is True
    assert by_id["b2"].kind == "ng_take" and by_id["b2"].is_deleted is True
    assert by_id["b3"].is_deleted is False

    assert by_id["m1"].kind == "ng_take" and by_id["m1"].is_deleted is True
    assert by_id["m2_a"].kind == "ng_take" and by_id["m2_a"].is_deleted is True
    assert by_id["m2_b"].is_deleted is False and "完全免費不用綁卡" in by_id["m2_b"].text

    assert by_id["c1"].kind == "ng_take" and by_id["c1"].is_deleted is True
    assert by_id["c2"].kind == "ng_take" and by_id["c2"].is_deleted is True
    assert by_id["c3"].is_deleted is False
    assert any("講錯重講" in n for n in notes)


def test_ng_retake_false_positive_guards():
    """反誤判護欄：列點序號、常見起手式、再一次提醒、討論講錯本身的句子皆絕不誤刪。"""
    segs = [
        EditSegment(id="e1", order=0, start_ms=0, end_ms=2000, kind="speech", text="第一個技巧是剪輯"),
        EditSegment(id="e2", order=1, start_ms=2000, end_ms=4000, kind="speech", text="第二個技巧是字幕"),
        EditSegment(id="p1", order=2, start_ms=4500, end_ms=6500, kind="speech", text="我覺得這個很好用"),
        EditSegment(id="p2", order=3, start_ms=6500, end_ms=8500, kind="speech", text="我覺得那個不好用"),
        EditSegment(id="q1", order=4, start_ms=9000, end_ms=11000, kind="speech", text="這是今天最重要的觀念"),
        EditSegment(id="q2", order=5, start_ms=11000, end_ms=14000, kind="speech", text="我再一次提醒大家一定要備份"),
        EditSegment(id="r1", order=6, start_ms=14500, end_ms=17000, kind="speech", text="如果你講錯了也沒關係"),
        EditSegment(id="r2", order=7, start_ms=17200, end_ms=20000, kind="speech", text="你講錯重講的時候它會自動保留最後一遍。"),
    ]
    refined, _ = refine_segments_taiwan(segs, auto_mark_cuts=True)
    for s in refined:
        assert s.kind != "ng_take", f"誤判為 NG: {s.id} ({s.text}) -> {s.reason}"
        assert s.is_deleted is False, f"誤刪好句子: {s.id} ({s.text})"

    # 降級空字串佔位也不得被標為 NG 或刪除
    fb = _build_segments_from_silences(10_000, [(2000, 3000), (5000, 6000)])
    fb_ref, _ = refine_segments_taiwan(fb, auto_mark_cuts=True)
    speech_fb = [s for s in fb_ref if s.kind != "silence"]
    assert len(speech_fb) == 3
    assert all(not s.is_deleted and s.text == "" for s in speech_fb)


def test_timeline_plan_no_overlap_no_ng_leak_merge_and_word_cuts():
    """驗證剪輯排程：無重疊、不滲入 NG 禁區、相鄰保留段合併、真實對齊詞級刪贅詞切掉音訊。"""
    # 1. 相鄰保留段合併（無重疊、無句中切點）
    s1 = EditSegment(id="s1", order=0, start_ms=0, end_ms=2000, kind="speech", text="第一句")
    s2 = EditSegment(id="s2", order=1, start_ms=2000, end_ms=4000, kind="speech", text="第二句")
    plan = _compute_kept_timeline([s1, s2], 4000, 140)
    assert len(plan) == 1
    assert plan[0]["src_start_ms"] == 0 and plan[0]["src_end_ms"] == 4000

    # 2. 呼吸留白絕不滲入已刪除 NG 禁區
    ng = EditSegment(id="ng", order=0, start_ms=0, end_ms=2000, kind="ng_take", text="講錯", is_deleted=True)
    good = EditSegment(id="good", order=1, start_ms=2000, end_ms=4000, kind="speech", text="正確")
    plan_ng = _compute_kept_timeline([ng, good], 4000, 140)
    assert len(plan_ng) == 1
    assert plan_ng[0]["src_start_ms"] == 2000

    # 3. 真實對齊詞級刪除贅詞 (≥80ms) 應切開為兩段 clip，跳過該贅詞音訊
    seg_w = EditSegment(
        id="wseg",
        order=0,
        start_ms=0,
        end_ms=3000,
        kind="speech",
        text="大家嗯早安",
        words_aligned=True,
        words=[
            WordToken(id="w0", text="大家", start_ms=0, end_ms=1000),
            WordToken(id="w1", text="嗯", start_ms=1000, end_ms=1400, is_filler=True, is_deleted=True),
            WordToken(id="w2", text="早安", start_ms=1400, end_ms=3000),
        ],
    )
    plan_w = _compute_kept_timeline([seg_w], 3000, 140)
    assert len(plan_w) == 2
    assert plan_w[0]["src_end_ms"] == 1000
    assert plan_w[1]["src_start_ms"] == 1400


def test_subtitles_no_truncation_karaoke_offset_and_safe_escape():
    """驗證繁中字幕零截斷、shorts_pop \\t 高亮精準對齊、安全全形跳脫。"""
    long_text = "今天我要跟大家分享一個非常實用而且完全免費的剪輯流程，從拍攝、整理素材、上字幕到最後匯出都可以在手機上完成，真的超級方便"
    assert len(_wrap_zh_line(long_text, 13).replace(r"\N", "")) == len(long_text)

    # 跳脫字元不可產出非法 \{
    esc = _escape_ass_text(r"測試 {標籤} \反斜線")
    assert "{" not in esc and "}" not in esc and "\\" not in esc
    assert "｛" in esc and "｝" in esc and "＼" in esc

    # 長句分時拆成多條 Dialogue，所有中文字不遺失
    seg_long = EditSegment(id="lg", order=0, start_ms=0, end_ms=8000, kind="speech", text=long_text)
    plan_long = _compute_kept_timeline([seg_long], 8000, 0)
    ass_long = generate_ass_subtitle(plan_long, 1080, 1920, "vlog_minimal", "Noto Sans CJK TC")
    dialogs = [l for l in ass_long.splitlines() if l.startswith("Dialogue:")]
    assert len(dialogs) >= 3
    assert "超級方便" in "".join(dialogs)

    # shorts_pop 卡拉OK使用 \t() 且反映詞語停頓偏移與正確白→琥珀色
    k = EditSegment(id="k", order=0, start_ms=1000, end_ms=3000, kind="speech", text="大家好")
    k.words = [
        WordToken(id="k0", text="大", start_ms=1000, end_ms=1300),
        WordToken(id="k1", text="家", start_ms=1700, end_ms=2100),  # 中間 400ms 停頓
        WordToken(id="k2", text="好", start_ms=2100, end_ms=2800),
    ]
    plan_k = _compute_kept_timeline([k], 4000, 200)
    ass_k = generate_ass_subtitle(plan_k, 1080, 1920, "shorts_pop", "Noto Sans CJK TC")
    k_dialog = [l for l in ass_k.splitlines() if l.startswith("Dialogue:")][0]
    assert r"\1c&HFFFFFF&\t(0,1,\1c&H3A87E8&)" in k_dialog
    assert r"\t(700,701,\1c&H3A87E8&)" in k_dialog  # 1700 - 1000 = 700ms 精準對齊！


def test_ducking_expression_and_local_ai_command_guards():
    """驗證精準 ducking_db 表達式生成，以及本機指令不會因『短影音』誤觸高光濃縮。"""
    s1 = EditSegment(id="d1", order=0, start_ms=500, end_ms=2500, kind="speech", text="第一句")
    s2 = EditSegment(id="d2", order=1, start_ms=4000, end_ms=6000, kind="speech", text="第二句")
    plan = _compute_kept_timeline([s1, s2], 7000, 0)
    expr_14 = _build_ducking_volume_expr(plan, -14.0)
    expr_6 = _build_ducking_volume_expr(plan, -6.0)
    assert expr_14 is not None and expr_6 is not None
    assert "0.1995" in expr_14  # 10**(-14/20) ≈ 0.1995
    assert "0.5012" in expr_6  # 10**(-6/20) ≈ 0.5012

    # 測試 AI 指令：「換成短影音字幕」不可觸發高光刪段
    store = ProjectStore()
    proj = store.create("指令測試", "talking_head")
    proj.segments = [
        EditSegment(id="x1", order=0, start_ms=0, end_ms=20000, kind="speech", text="第一大段內容", highlight_score=0.9),
        EditSegment(id="x2", order=1, start_ms=20000, end_ms=45000, kind="speech", text="第二大段內容", highlight_score=0.6),
    ]
    reply, actions, _ = execute_ai_edit_command(proj, "換成短影音字幕")
    assert proj.export_settings.subtitle_template == "shorts_pop"
    assert all(not s.is_deleted for s in proj.segments), f"不應刪除片段，actions={actions}"
    assert "右上角" in reply


def test_full_demo_workflow_range_206_smart_cut_and_subtitle_burnin_frame(tmp_path: Path):
    """完整端到端測試：示範專案 → smart-cut 不還原已刪氣口 → HTTP Range 206 → 異步匯出 → 字幕視覺幀差異驗證。"""
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["capabilities"]["ffmpeg_available"] is True

    # 1. 建立內建真實示範片
    proj = client.post("/api/projects/demo").json()
    pid = proj["id"]
    assert proj["media"]["duration_ms"] >= 13500
    assert proj["music"] is not None
    assert proj["music"]["bpm"] is not None and 100 <= proj["music"]["bpm"] <= 140

    segs_by_id = {s["id"]: s for s in proj["segments"]}
    assert segs_by_id["demo_s1"]["kind"] == "ng_take" and segs_by_id["demo_s1"]["is_deleted"] is True
    assert "軟體" in segs_by_id["demo_s2"]["text"] and segs_by_id["demo_s2"]["is_deleted"] is False
    demo_s2_words_joined = "".join(w["text"] for w in segs_by_id["demo_s2"]["words"])
    assert "軟體" in demo_s2_words_joined and "軟件" not in demo_s2_words_joined
    assert segs_by_id["demo_f1"]["kind"] == "filler" and segs_by_id["demo_f1"]["is_deleted"] is True
    # demo_s3 是介紹功能的句子（「你講錯重講的時候…」），不可被誤刪
    assert segs_by_id["demo_s3"]["is_deleted"] is False

    # 2. 驗證 smart-cut「只清講錯重講」不會把已刪除的氣口還原 (Bug #19)
    sc = client.post(
        f"/api/projects/{pid}/smart-cut",
        json={"remove_silence": False, "remove_fillers": True, "remove_ng_takes": True},
    )
    assert sc.status_code == 200
    sc_by_id = {s["id"]: s for s in sc.json()["segments"]}
    assert sc_by_id["demo_sil1"]["is_deleted"] is True
    assert sc_by_id["demo_sil2"]["is_deleted"] is True

    # 3. 驗證 HTTP Range 206 Partial Content（iOS Safari 預覽拖拉必要條件）
    rng = client.get(f"/api/projects/{pid}/media", headers={"Range": "bytes=0-1023"})
    assert rng.status_code == 206
    assert len(rng.content) == 1024

    # 4. 非同步匯出含字幕版本，並輪詢作業完成
    exp_job = client.post(f"/api/projects/{pid}/export")
    assert exp_job.status_code == 200
    done_on = _poll_job(client, exp_job.json()["job_id"])
    assert done_on["status"] == "done", done_on
    exp_on = done_on["result"]["export"]
    assert exp_on["aspect_ratio"] == "9:16"
    assert 7000 <= exp_on["duration_ms"] <= 11500
    assert exp_on["size_bytes"] > 20_000

    # 驗證下載端點
    dl = client.get(f"/api/projects/{pid}/exports/{exp_on['filename']}")
    assert dl.status_code == 200 and len(dl.content) == exp_on["size_bytes"]

    # 5. 再匯出一版「關閉字幕」做對照，抽取 t=1.2s 畫面驗證底部字幕區域像素確實有明顯差異
    cur = client.get(f"/api/projects/{pid}").json()
    es = cur["export_settings"]
    es["subtitle_enabled"] = False
    assert client.patch(f"/api/projects/{pid}/settings/export", json=es).status_code == 200
    done_off = _poll_job(client, client.post(f"/api/projects/{pid}/export").json()["job_id"])
    assert done_off["status"] == "done"
    exp_off = done_off["result"]["export"]

    exports_dir = ROOT / "data" / "projects" / pid / "exports"
    raw_on = tmp_path / "bottom_on.rgb"
    raw_off = tmp_path / "bottom_off.rgb"
    for mp4_name, raw_out in [(exp_on["filename"], raw_on), (exp_off["filename"], raw_off)]:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                "1.2",
                "-i",
                str(exports_dir / mp4_name),
                "-vf",
                "crop=iw:ih/3:0:ih*2/3,scale=180:100",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                str(raw_out),
            ],
            check=True,
        )
    b_on = raw_on.read_bytes()
    b_off = raw_off.read_bytes()
    assert len(b_on) == len(b_off) and len(b_on) > 0
    diff_pixels = sum(1 for a, b in zip(b_on, b_off) if abs(a - b) > 25)
    assert diff_pixels > 400, f"字幕區域差異像素過少 ({diff_pixels})，疑未成功燒錄字幕"


def test_chunked_upload_async_analyze_and_16_9_export(tmp_path: Path):
    """驗證分塊上傳 (/upload-chunk) → 非同步分析輪詢 → 16:9 橫式輸出與音軌檢查。"""
    sample_mp4 = tmp_path / "creator_clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#222222:s=640x360:r=25:d=6",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='0.3*sin(2*PI*300*t)*(between(t,0,2.0)+between(t,3.6,6.0))':s=44100:d=6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
    )

    client = TestClient(app)
    proj = client.post("/api/projects", json={"title": "分塊上傳實測", "video_type": "talking_head"}).json()
    pid = proj["id"]

    # 分成 3 塊上傳
    raw_bytes = sample_mp4.read_bytes()
    chunk_sz = max(1, (len(raw_bytes) + 2) // 3)
    chunks = [raw_bytes[i : i + chunk_sz] for i in range(0, len(raw_bytes), chunk_sz)]
    last_resp = None
    for idx, ch in enumerate(chunks):
        r = client.post(
            f"/api/projects/{pid}/upload-chunk",
            data={
                "upload_id": "test_u1",
                "index": str(idx),
                "total": str(len(chunks)),
                "filename": "creator_clip.mp4",
            },
            files={"file": (f"part{idx}", ch, "application/octet-stream")},
        )
        assert r.status_code == 200, r.text
        last_resp = r.json()
    assert last_resp is not None and last_resp["completed"] is True
    assert last_resp["project"]["media"]["duration_ms"] >= 5800

    # 非同步分析
    an_job = client.post(f"/api/projects/{pid}/analyze", json={"auto_mark_cuts": True}).json()
    done_an = _poll_job(client, an_job["job_id"])
    assert done_an["status"] == "done", done_an
    segs = done_an["result"]["project"]["segments"]
    silences = [s for s in segs if s["kind"] == "silence"]
    assert len(silences) >= 1 and silences[0]["is_deleted"] is True

    # 非同步匯出 16:9
    exp_job = client.post(f"/api/projects/{pid}/export").json()
    done_exp = _poll_job(client, exp_job["job_id"])
    assert done_exp["status"] == "done", done_exp
    exp = done_exp["result"]["export"]
    assert exp["duration_ms"] < 5200
    out_file = ROOT / "data" / "projects" / pid / "exports" / exp["filename"]
    meta = probe_media(out_file)
    assert meta.width == 1920 and meta.height == 1080
    assert meta.has_audio is True


def test_real_mandarin_speech_whisper_ng_retake_detection(tmp_path: Path):
    """真實語音端到端測試：espeak-ng 生成含講錯重講的中文語音 → faster-whisper small CPU 辨識 → NG 偵測。"""
    if not shutil.which("espeak-ng"):
        pytest.skip("未安裝 espeak-ng")

    # 合成兩段語音：第一段說錯「今天要教大家三個」，停頓 0.8s，再重講完整句「今天要教大家三個免費剪片技巧」
    wav1 = tmp_path / "take1.wav"
    wav2 = tmp_path / "take2.wav"
    mp4 = tmp_path / "speech_retake.mp4"

    subprocess.run(["espeak-ng", "-v", "cmn", "-s", "150", "-w", str(wav1), "今天要教大家三個"], check=True)
    subprocess.run(
        ["espeak-ng", "-v", "cmn", "-s", "150", "-w", str(wav2), "今天要教大家三個免費剪片技巧"], check=True
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav1),
            "-f",
            "lavfi",
            "-t",
            "0.9",
            "-i",
            "anullsrc=r=22050:cl=mono",
            "-i",
            str(wav2),
            "-f",
            "lavfi",
            "-t",
            "8",
            "-i",
            "color=c=#191817:s=360x640:r=24",
            "-filter_complex",
            "[0:a][1:a][2:a]concat=n=3:v=0:a=1[aout]",
            "-map",
            "3:v",
            "-map",
            "[aout]",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(mp4),
        ],
        check=True,
    )

    meta = probe_media(mp4)
    segs, label, _notes = transcribe_and_align(
        video_path=mp4,
        metadata=meta,
        whisper_model_size="small",
        min_silence_ms=400,
    )
    if "faster-whisper" not in label:
        pytest.skip(f"faster-whisper 模型下載或載入不可用（目前為 {label}）")

    refined, _ = refine_segments_taiwan(segs, auto_mark_cuts=True)
    speech_segs = [s for s in refined if s.kind != "silence"]
    assert len(speech_segs) >= 2, f"辨識結果不足兩句: {[s.text for s in speech_segs]}"
    # 最後一句應保留，且至少有一段被揪出為 NG 重講
    assert speech_segs[-1].is_deleted is False
    assert any(s.kind == "ng_take" and s.is_deleted for s in speech_segs[:-1]), (
        f"未將前段重講標記為 NG: {[(s.text, s.kind, s.is_deleted) for s in speech_segs]}"
    )


def test_colab_notebook_and_tunnel_module():
    """驗證 Colab 筆記本 JSON 結構完整且 colab_tunnel 通道設定不含故障的預設 QUIC trycloudflare。"""
    import colab_tunnel

    nb_path = ROOT / "colab" / "CutPulse_AI_Colab_GPU.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4
    full_src = "\n".join("".join(c.get("source") or []) for c in nb["cells"])
    assert "colab_tunnel" in full_src
    assert "serve_kernel_port_as_window" in full_src
    assert "cloudflared-linux-amd64" not in full_src

    cmd_p, rx_p, _ = colab_tunnel._provider_spec("pinggy", 8000)
    assert "-p" in cmd_p and "443" in cmd_p and "a.pinggy.io" in cmd_p
    assert "pinggy" in rx_p
    cmd_l, rx_l, _ = colab_tunnel._provider_spec("localhost_run", 8000)
    assert "nokey@localhost.run" in cmd_l and "lhr" in rx_l
    cmd_c, _, marker_c = colab_tunnel._provider_spec("cloudflared", 8000)
    assert "--protocol" in cmd_c and "http2" in cmd_c and marker_c == "Registered tunnel connection"

