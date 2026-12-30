"""可切換 AI 引擎路由器：支援免費 GPU / 本機規則模式與選配混合 Gemini API 免費層模式。

遵守最新 google-genai (>=3.8.0) Interactions API 規範，預設使用免費層可用的 gemini-4-hydrogen。
免費本機規則引擎不需任何 API Key 即可處理常見剪輯指令（NG 重偵測與剪除、去靜音／氣口、
調整留白／門檻、按段號或時間區間刪留、按關鍵字刪留、字幕／畫幅／配樂／字卡控制）；
若遇超出規則範圍的複雜語意指令，明確引導並說明免綁卡 Google AI Studio 免費 Key 取得方式，絕不靜默無效。
"""

from __future__ import annotations

import json
import logging
import os
import re

from app.engines.tw_corrector import rebuild_word_tokens_for_text, refine_segments_taiwan
from app.models.edl import EditSegment, ProjectState

logger = logging.getLogger(__name__)

DEFAULT_FREE_GEMINI_MODEL = "gemini-4-hydrogen"
FREE_GEMINI_KEY_URL = "https://aistudio.google.com/apikey"


def _resolve_gemini_key(explicit_key: str | None) -> str | None:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def enhance_analysis_with_gemini(
    segments: list[EditSegment],
    custom_vocabulary: list[str] | None,
    gemini_api_key: str | None,
    model_name: str = DEFAULT_FREE_GEMINI_MODEL,
) -> tuple[list[EditSegment], list[str]]:
    """
    選配混合精準模式：呼叫 Gemini 免費層模型對逐字稿進行：
    - 台灣繁體中文上下文精校（修正同音錯字、專有名詞）
    - 深層語意 NG 重講段落識別
    - 短影音高光評分與開頭鉤子建議
    """
    api_key = _resolve_gemini_key(gemini_api_key)
    if not api_key:
        return segments, ["未設定 Gemini API Key，本次僅使用免費本機引擎完成分析"]

    speech_payload = [
        {"id": s.id, "start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.text}
        for s in segments
        if s.kind != "silence" and s.text.strip()
    ]
    if not speech_payload:
        return segments, []

    schema = {
        "type": "object",
        "properties": {
            "summary_note": {"type": "string"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "corrected_text": {"type": "string"},
                        "is_ng_take": {"type": "boolean"},
                        "is_filler": {"type": "boolean"},
                        "reason": {"type": "string"},
                        "highlight_score": {"type": "number"},
                        "suggested_title_card": {"type": "string"},
                    },
                    "required": [
                        "id",
                        "corrected_text",
                        "is_ng_take",
                        "is_filler",
                        "reason",
                        "highlight_score",
                        "suggested_title_card",
                    ],
                },
            },
        },
        "required": ["summary_note", "items"],
    }

    vocab_hint = "、".join(custom_vocabulary or [])
    prompt = (
        "你是台灣頂尖的短影音與 YouTube 剪輯師。請精準檢視以下逐字稿區段：\n"
        "1. 將所有文字校正為自然道地的「台灣繁體中文」（修正同音錯字、簡轉繁誤譯、英文專有名詞）。\n"
        f"2. 使用者自訂專有名詞詞庫：{vocab_hint or '無'}。\n"
        "3. 判斷哪些句子是「講錯重講的 NG 片段」（is_ng_take=true），保留講得最順的完整版本；列點（第一、第二）與正常舉例不可誤判為 NG。\n"
        "4. 判斷純口語贅詞片段（is_filler=true）。\n"
        "5. 給予每句 0.0~1.0 的高光吸引力分數（highlight_score），並對最吸睛的 1~2 句提供簡短重點字卡（suggested_title_card，不超過 10 字；不需字卡請填空字串 \"\"）。\n\n"
        f"逐字稿資料：\n{json.dumps(speech_payload, ensure_ascii=False)}"
    )

    try:
        from google import genai

        resolved_model = model_name or DEFAULT_FREE_GEMINI_MODEL
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=resolved_model,
            input=prompt,
            system_instruction="你專門服務台灣創作者，一律輸出精確的台灣繁體中文與合法 JSON。",
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
            },
            store=False,
        )
        data = json.loads(interaction.output_text or "{}")
        by_id = {item["id"]: item for item in data.get("items", []) if isinstance(item, dict) and "id" in item}

        for seg in segments:
            item = by_id.get(seg.id)
            if not item:
                continue
            new_text = (item.get("corrected_text") or "").strip()
            if new_text and new_text != seg.text:
                seg.text = new_text
                seg.words = rebuild_word_tokens_for_text(seg)
                seg.words_aligned = False
            if item.get("is_ng_take"):
                seg.kind = "ng_take"
                seg.is_deleted = True
                seg.reason = item.get("reason") or "Gemini 判定為 NG 重講段落"
            elif item.get("is_filler"):
                seg.kind = "filler"
                seg.is_deleted = True
                seg.reason = item.get("reason") or "Gemini 判定為口語贅詞"
            score = float(item.get("highlight_score", seg.highlight_score))
            seg.highlight_score = round(max(0.0, min(1.0, score)), 2)
            if seg.highlight_score >= 0.8 and not seg.is_deleted:
                seg.kind = "highlight"
            card = (item.get("suggested_title_card") or "").strip()
            if card and not seg.is_deleted:
                seg.title_card = card[:14]

        note = f"Gemini ({resolved_model}) 混合精校完成：{data.get('summary_note', '已優化繁中用語、NG 辨識與高光標記')}"
        return segments, [note]
    except Exception as exc:
        logger.warning("Gemini 混合分析失敗，保留本機分析結果: %s", exc)
        return segments, [f"Gemini API 連線未成功（{exc}），已保留免費本機引擎精準結果"]


def execute_ai_edit_command(
    project: ProjectState,
    instruction: str,
    engine_mode: str | None = None,
    gemini_api_key: str | None = None,
) -> tuple[str, list[str], str]:
    """
    自然語言對話式剪輯：
    - 若為 hybrid_gemini 且有免費層 API Key -> 由 Gemini 解析意圖並回傳結構化 EDL 操作清單。
    - 否則 -> 走免費本機中文規則指令引擎（免 Key、零延遲、離線可用），並於失敗或需要 Key 時給予明確回饋。
    """
    mode = engine_mode or project.engine_settings.mode
    api_key = _resolve_gemini_key(gemini_api_key)
    gemini_notice = ""

    if mode == "hybrid_gemini":
        if api_key:
            try:
                return _execute_command_via_gemini(project, instruction, api_key)
            except Exception as exc:
                logger.warning("Gemini 對話指令降級為本機指令引擎: %s", exc)
                gemini_notice = f"（Gemini API 呼叫未成功：{exc}，已自動改用免費本機規則引擎嘗試處理）\n"
        else:
            gemini_notice = (
                f"（目前為混合模式但尚未填入 Gemini API Key，已改用免費本機規則引擎處理；"
                f"如需免費免綁卡 Key 可至 {FREE_GEMINI_KEY_URL} 取得）\n"
            )

    reply, actions, engine_used = _execute_command_local(project, instruction)
    if gemini_notice:
        reply = gemini_notice + reply
    return reply, actions, engine_used


def _execute_command_via_gemini(
    project: ProjectState,
    instruction: str,
    api_key: str,
) -> tuple[str, list[str], str]:
    from google import genai

    # 嚴格遵守合法 JSON Schema：不使用 null 於 enum 內，改以 "keep" 與 -1 代表不更動
    schema = {
        "type": "object",
        "properties": {
            "reply": {"type": "string"},
            "delete_segment_ids": {"type": "array", "items": {"type": "string"}},
            "restore_segment_ids": {"type": "array", "items": {"type": "string"}},
            "restore_all": {"type": "boolean"},
            "title_cards": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "segment_id": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["segment_id", "text"],
                },
            },
            "aspect_ratio": {"type": "string", "enum": ["keep", "9:16", "16:9", "1:1"]},
            "subtitle_template": {
                "type": "string",
                "enum": ["keep", "shorts_pop", "vlog_minimal", "talk_card"],
            },
            "transition": {"type": "string", "enum": ["keep", "none", "fade"]},
            "keep_breath_padding_ms": {"type": "integer"},
        },
        "required": [
            "reply",
            "delete_segment_ids",
            "restore_segment_ids",
            "restore_all",
            "title_cards",
            "aspect_ratio",
            "subtitle_template",
            "transition",
            "keep_breath_padding_ms",
        ],
    }

    seg_summary = [
        {
            "id": s.id,
            "order": s.order,
            "kind": s.kind,
            "start_s": round(s.start_ms / 1000, 2),
            "end_s": round(s.end_ms / 1000, 2),
            "is_deleted": s.is_deleted,
            "highlight_score": s.highlight_score,
            "text": s.text,
        }
        for s in project.segments
    ]

    prompt = (
        f"使用者剪輯指令：「{instruction}」\n\n"
        f"目前設定：畫幅={project.export_settings.aspect_ratio}, "
        f"字幕模板={project.export_settings.subtitle_template}, "
        f"轉場={project.export_settings.transition}, "
        f"呼吸留白={project.export_settings.keep_breath_padding_ms}ms\n"
        f"目前時間軸區段：\n{json.dumps(seg_summary, ensure_ascii=False)}\n\n"
        "若某設定不需更動，請填 \"keep\"（keep_breath_padding_ms 不變請填 -1）。\n"
        "請輸出精準的結構化剪輯操作 JSON，並用簡潔親切的台灣繁體中文在 reply 說明你做了什麼調整。"
    )

    model_name = project.engine_settings.gemini_model or DEFAULT_FREE_GEMINI_MODEL
    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model_name,
        input=prompt,
        system_instruction="你是精剪 AI Studio 的專業剪輯助理，請只對符合使用者意圖的區段進行非破壞性操作。",
        response_format={"type": "text", "mime_type": "application/json", "schema": schema},
        store=False,
    )
    plan = json.loads(interaction.output_text or "{}")

    actions: list[str] = []
    seg_map = {s.id: s for s in project.segments}

    if plan.get("restore_all"):
        for s in project.segments:
            s.is_deleted = False
            for w in s.words:
                w.is_deleted = False
        actions.append("還原所有已刪除片段")

    del_ids = plan.get("delete_segment_ids") or []
    for sid in del_ids:
        if sid in seg_map:
            seg_map[sid].is_deleted = True
    if del_ids:
        actions.append(f"隱藏 {len(del_ids)} 個指定片段")

    res_ids = plan.get("restore_segment_ids") or []
    for sid in res_ids:
        if sid in seg_map:
            seg_map[sid].is_deleted = False
    if res_ids:
        actions.append(f"還原 {len(res_ids)} 個片段")

    for card in plan.get("title_cards") or []:
        sid = card.get("segment_id")
        txt = (card.get("text") or "").strip()
        if sid in seg_map and txt:
            seg_map[sid].title_card = txt[:18]
            actions.append(f"加入重點字卡「{txt[:18]}」")

    if plan.get("aspect_ratio") in ("9:16", "16:9", "1:1"):
        project.export_settings.aspect_ratio = plan["aspect_ratio"]
        actions.append(f"切換畫幅為 {plan['aspect_ratio']}")

    if plan.get("subtitle_template") in ("shorts_pop", "vlog_minimal", "talk_card"):
        project.export_settings.subtitle_template = plan["subtitle_template"]
        actions.append(f"切換字幕模板為 {plan['subtitle_template']}")

    if plan.get("transition") in ("none", "fade"):
        project.export_settings.transition = plan["transition"]
        actions.append(f"套用轉場效果：{plan['transition']}")

    pad = plan.get("keep_breath_padding_ms")
    if isinstance(pad, int) and 0 <= pad <= 400:
        project.export_settings.keep_breath_padding_ms = pad
        actions.append(f"調整氣口呼吸留白為 {pad}ms")

    reply = plan.get("reply") or "已依照你的指令更新剪輯時間軸！"
    return reply, actions, f"hybrid_gemini ({model_name})"


_CN_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _parse_int_token(tok: str) -> int | None:
    tok = tok.strip()
    if tok.isdigit():
        return int(tok)
    if tok in _CN_NUM:
        return _CN_NUM[tok]
    if tok.startswith("十") and len(tok) == 2 and tok[1] in _CN_NUM:
        return 10 + _CN_NUM[tok[1]]
    return None


def _parse_time_to_ms(expr: str) -> int | None:
    expr = expr.strip()
    m_colon = re.fullmatch(r"(\d+):(\d{1,2})(?:\.(\d+))?", expr)
    if m_colon:
        mins = int(m_colon.group(1))
        secs = int(m_colon.group(2))
        frac = float(f"0.{m_colon.group(3)}") if m_colon.group(3) else 0.0
        return int(round((mins * 60 + secs + frac) * 1000))
    m_sec = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:秒|s|S)?", expr)
    if m_sec:
        return int(round(float(m_sec.group(1)) * 1000))
    return None


def _kept_duration_sec(project: ProjectState) -> float:
    ms = sum(max(0, s.end_ms - s.start_ms) for s in project.segments if not s.is_deleted)
    return round(ms / 1000.0, 1)


def _execute_command_local(project: ProjectState, instruction: str) -> tuple[str, list[str], str]:
    """免費本機中文自然語言剪輯指令解析器（零 API Key 即可執行所有常見剪輯與門檻調整）。"""
    text = instruction.strip()
    actions: list[str] = []
    info_notes: list[str] = []

    ordered = sorted(project.segments, key=lambda s: s.order)
    before_kept_s = _kept_duration_sec(project)

    # 1. 還原全部
    if any(k in text for k in ("還原全部", "全部還原", "復原全部", "都不要刪", "取消全部刪除", "恢復全部")):
        for s in project.segments:
            s.is_deleted = False
            for w in s.words:
                w.is_deleted = False
        actions.append("已還原全部時間軸片段")

    # 2. 調整參數門檻（呼吸留白、靜音門檻 dB、最小靜音時長）
    m_pad = re.search(r"(?:留白|呼吸)[^0-9\-]*(\d+)\s*(?:ms|毫秒)?", text)
    if m_pad:
        pad_val = max(0, min(400, int(m_pad.group(1))))
        project.export_settings.keep_breath_padding_ms = pad_val
        actions.append(f"將自然呼吸留白設為 {pad_val}ms")
    elif any(k in text for k in ("節奏調快", "節奏快", "快節奏", "緊湊", "剪緊")):
        project.export_settings.keep_breath_padding_ms = 60
        actions.append("將呼吸留白縮緊至 60ms（快節奏）")
    elif any(k in text for k in ("節奏放慢", "節奏慢", "留白多一點", "呼吸多一點")):
        project.export_settings.keep_breath_padding_ms = 200
        actions.append("將呼吸留白放寬至 200ms（自然慢節奏）")

    m_sil_db = re.search(r"靜音門檻[^0-9\-]*(-?\d+(?:\.\d+)?)\s*(?:db|dB)?", text)
    if m_sil_db:
        val = float(m_sil_db.group(1))
        if val > 0:
            val = -val
        val = max(-55.0, min(-15.0, val))
        project.engine_settings.silence_threshold_db = val
        actions.append(f"將靜音偵測門檻調整為 {val:.0f} dB（點「重新分析」可依新門檻重掃音軌）")
    elif "靜音門檻" in text and any(k in text for k in ("敏感", "嚴格", "高")):
        project.engine_settings.silence_threshold_db = -30.0
        actions.append("將靜音偵測門檻調敏感至 -30 dB（點「重新分析」可重掃音軌）")
    elif "靜音門檻" in text and any(k in text for k in ("寬鬆", "低")):
        project.engine_settings.silence_threshold_db = -38.0
        actions.append("將靜音偵測門檻調寬鬆至 -38 dB（點「重新分析」可重掃音軌）")

    m_min_sil = re.search(r"(?:最小靜音|停頓超過|靜音超過|氣口超過)\s*(\d+(?:\.\d+)?)\s*(秒|s|S|ms|毫秒)?", text)
    if m_min_sil:
        raw_v = float(m_min_sil.group(1))
        unit = (m_min_sil.group(2) or "").lower()
        new_ms = int(round(raw_v * 1000)) if (unit in ("秒", "s") or (not unit and raw_v < 10)) else int(round(raw_v))
        new_ms = max(200, min(3000, new_ms))
        project.engine_settings.min_silence_ms = new_ms
        sil_cut = 0
        for s in project.segments:
            if s.kind == "silence" and (s.end_ms - s.start_ms) >= new_ms and not s.is_deleted:
                s.is_deleted = True
                sil_cut += 1
        actions.append(f"將最小靜音門檻設為 {new_ms}ms" + (f"並切除 {sil_cut} 段停頓" if sil_cut else ""))

    # 3. 去氣口 / 靜音 / 空白 / 停頓
    wants_silence_cut = any(
        k in text
        for k in (
            "去氣口",
            "刪氣口",
            "剪氣口",
            "清氣口",
            "去靜音",
            "刪靜音",
            "剪靜音",
            "清靜音",
            "刪空白",
            "去空白",
            "清空白",
            "刪停頓",
            "去停頓",
            "清停頓",
            "快節奏",
            "節奏調快",
            "節奏快",
            "緊湊",
            "智慧清理",
        )
    ) or (
        any(k in text for k in ("氣口", "靜音", "空白", "停頓"))
        and any(v in text for v in ("去", "刪", "剪", "清", "拿掉", "移除"))
        and "門檻" not in text
    )
    if wants_silence_cut:
        cnt = 0
        already = 0
        for s in project.segments:
            if s.kind == "silence":
                if not s.is_deleted:
                    s.is_deleted = True
                    cnt += 1
                else:
                    already += 1
        if cnt:
            actions.append(f"自動切除 {cnt} 段空白停頓")
        elif already:
            info_notes.append(f"目前 {already} 段靜音停頓已全數標記隱藏")

    # 4. NG 重講與贅詞清理（真正重跑最新版 NG 偵測引擎，不再空轉！）
    wants_ng_or_filler = any(
        k in text
        for k in (
            "講錯",
            "說錯",
            "唸錯",
            "念錯",
            "NG",
            "ng",
            "重講",
            "重錄",
            "重複",
            "口誤",
            "卡詞",
            "吃螺絲",
            "贅詞",
            "口頭禪",
            "廢話",
            "智慧清理",
        )
    )
    if wants_ng_or_filler and not any(k in text for k in ("還原", "保留NG", "不要刪")):
        sensitivity = "aggressive" if any(k in text for k in ("嚴格", "敏感", "多剪", "徹底", "強力")) else "standard"
        # 以 auto_mark_cuts=False 重跑最新 NG v3 偵測（支援句內重講切分），避免意外改動使用者已保留/刪除的靜音
        refined, _ = refine_segments_taiwan(
            project.segments,
            custom_vocabulary=project.engine_settings.custom_vocabulary,
            auto_mark_cuts=False,
            ng_sensitivity=sensitivity,
        )
        project.segments = refined
        ordered = sorted(project.segments, key=lambda s: s.order)

        wants_filler_only = any(k in text for k in ("贅詞", "口頭禪", "廢話")) and not any(
            k in text for k in ("講錯", "說錯", "NG", "ng", "重講", "重錄", "重複", "口誤", "智慧清理")
        )
        seg_cnt = 0
        already_ng = 0
        word_cnt = 0
        for s in project.segments:
            if s.kind == "ng_take" and not wants_filler_only:
                if not s.is_deleted:
                    s.is_deleted = True
                    seg_cnt += 1
                else:
                    already_ng += 1
            elif s.kind == "filler":
                if not s.is_deleted:
                    s.is_deleted = True
                    seg_cnt += 1
                else:
                    already_ng += 1
            elif not s.is_deleted:
                for w in s.words:
                    if w.is_filler and not w.is_deleted:
                        w.is_deleted = True
                        word_cnt += 1
        if seg_cnt or word_cnt:
            mode_tag = "（嚴格模式）" if sensitivity == "aggressive" else ""
            detail = f"重新偵測並移除 {seg_cnt} 段 NG／贅詞片段{mode_tag}"
            if word_cnt:
                detail += f"與 {word_cnt} 處句中贅詞"
            actions.append(detail)
        elif already_ng:
            info_notes.append(
                f"已重新掃描全片：目前共有 {already_ng} 段 NG／贅詞片段皆已標記隱藏，無新增未剪項目。"
                "若還有漏抓的重複句，可輸入「把 NG 偵測調嚴格重新剪」或直接指定「刪掉第 X 段」"
            )
        else:
            info_notes.append(
                "已重新掃描逐字稿但未偵測到明顯重複／口誤句。"
                "可試試「把 NG 偵測調嚴格重新剪」，或直接下指令指定刪除（例如「刪掉第 2 段」或「刪掉 0:10 到 0:25」）"
            )

    # 5. 按段號刪除／還原／只保留（例：「刪掉第 3 段」「刪除第 2 到第 5 段」「還原第 2 段」「刪掉最後一段」）
    m_range_idx = re.search(
        r"(刪掉|刪除|剪掉|隱藏|移除|還原|恢復|只保留|只留|保留)[^0-9一二兩三四五六七八九十]*第\s*([0-9一二兩三四五六七八九十]+)\s*(?:段|句)?\s*(?:到|至|-|~|～)\s*第?\s*([0-9一二兩三四五六七八九十]+)\s*(?:段|句)?",
        text,
    )
    m_single_idx = re.search(
        r"(刪掉|刪除|剪掉|隱藏|移除|還原|恢復|只保留|只留|保留)[^0-9一二兩三四五六七八九十]*(?:開頭)?第\s*([0-9一二兩三四五六七八九十]+)\s*(?:段|句)",
        text,
    )
    m_last_seg = re.search(r"(刪掉|刪除|剪掉|隱藏|移除|還原|恢復).*?最後一(?:段|句)", text)
    if m_range_idx and ordered:
        verb = m_range_idx.group(1)
        i1 = _parse_int_token(m_range_idx.group(2))
        i2 = _parse_int_token(m_range_idx.group(3))
        if i1 and i2:
            lo, hi = min(i1, i2) - 1, max(i1, i2) - 1
            targets = {s.id for idx, s in enumerate(ordered) if lo <= idx <= hi}
            if targets:
                if verb in ("只保留", "只留"):
                    for s in ordered:
                        s.is_deleted = s.id not in targets
                    actions.append(f"只保留第 {lo + 1}～{min(len(ordered), hi + 1)} 段（共 {len(targets)} 段）")
                elif verb in ("還原", "恢復", "保留"):
                    for s in ordered:
                        if s.id in targets:
                            s.is_deleted = False
                    actions.append(f"已還原第 {lo + 1}～{min(len(ordered), hi + 1)} 段")
                else:
                    for s in ordered:
                        if s.id in targets:
                            s.is_deleted = True
                    actions.append(f"已刪除第 {lo + 1}～{min(len(ordered), hi + 1)} 段（共 {len(targets)} 段）")
    elif m_single_idx and ordered:
        verb = m_single_idx.group(1)
        idx_num = _parse_int_token(m_single_idx.group(2))
        if idx_num and 1 <= idx_num <= len(ordered):
            target = ordered[idx_num - 1]
            if verb in ("只保留", "只留"):
                for s in ordered:
                    s.is_deleted = s.id != target.id
                actions.append(f"只保留第 {idx_num} 段")
            elif verb in ("還原", "恢復", "保留"):
                target.is_deleted = False
                actions.append(f"已還原第 {idx_num} 段")
            else:
                target.is_deleted = True
                actions.append(f"已刪除第 {idx_num} 段（{target.start_ms / 1000:.1f}s–{target.end_ms / 1000:.1f}s）")
        elif idx_num:
            info_notes.append(f"目前專案只有 {len(ordered)} 個區段，找不到第 {idx_num} 段")
    elif m_last_seg and ordered:
        verb = m_last_seg.group(1)
        target = ordered[-1]
        if verb in ("還原", "恢復"):
            target.is_deleted = False
            actions.append(f"已還原最後一段（第 {len(ordered)} 段）")
        else:
            target.is_deleted = True
            actions.append(f"已刪除最後一段（第 {len(ordered)} 段）")

    # 6. 按時間區間刪除／保留（例：「刪掉 0:10 到 0:25」「剪掉 10 秒到 25 秒」「剪掉開頭 5 秒」「保留前 30 秒」）
    m_time_span = re.search(
        r"(刪掉|刪除|剪掉|隱藏|移除|還原|恢復|只保留|只留|保留)[^0-9]*(\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*秒)\s*(?:到|至|-|~|～)\s*(\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*秒)",
        text,
    )
    m_trim_head = re.search(r"(刪掉|刪除|剪掉|移除)\s*(?:開頭|前面|前)\s*(\d+(?:\.\d+)?)\s*秒", text)
    m_trim_tail = re.search(r"(刪掉|刪除|剪掉|移除)\s*(?:結尾|最後|尾端|後)\s*(\d+(?:\.\d+)?)\s*秒", text)
    m_keep_head = re.search(r"(?:只保留|保留)\s*(?:開頭|前)\s*(\d+(?:\.\d+)?)\s*秒", text)
    if m_time_span and ordered:
        verb = m_time_span.group(1)
        t1 = _parse_time_to_ms(m_time_span.group(2))
        t2 = _parse_time_to_ms(m_time_span.group(3))
        if t1 is not None and t2 is not None:
            lo_ms, hi_ms = min(t1, t2), max(t1, t2)
            hits = [s for s in ordered if s.end_ms > lo_ms and s.start_ms < hi_ms]
            if hits:
                if verb in ("只保留", "只留"):
                    hit_ids = {s.id for s in hits}
                    for s in ordered:
                        s.is_deleted = s.id not in hit_ids
                    actions.append(f"只保留 {lo_ms / 1000:.1f}s–{hi_ms / 1000:.1f}s 內的 {len(hits)} 個片段")
                elif verb in ("還原", "恢復", "保留"):
                    for s in hits:
                        s.is_deleted = False
                    actions.append(f"已還原 {lo_ms / 1000:.1f}s–{hi_ms / 1000:.1f}s 內的 {len(hits)} 個片段")
                else:
                    for s in hits:
                        s.is_deleted = True
                    actions.append(f"已刪除 {lo_ms / 1000:.1f}s–{hi_ms / 1000:.1f}s 內的 {len(hits)} 個片段")
    elif m_trim_head and ordered:
        cut_ms = int(round(float(m_trim_head.group(2)) * 1000))
        hits = [s for s in ordered if s.start_ms < cut_ms]
        for s in hits:
            s.is_deleted = True
        if hits:
            actions.append(f"已剪掉開頭 {cut_ms / 1000:.1f} 秒內的 {len(hits)} 個片段")
    elif m_trim_tail and ordered and project.media:
        cut_ms = max(0, project.media.duration_ms - int(round(float(m_trim_tail.group(2)) * 1000)))
        hits = [s for s in ordered if s.end_ms > cut_ms]
        for s in hits:
            s.is_deleted = True
        if hits:
            actions.append(f"已剪掉結尾 {float(m_trim_tail.group(2)):.1f} 秒內的 {len(hits)} 個片段")
    elif m_keep_head and ordered:
        keep_ms = int(round(float(m_keep_head.group(1)) * 1000))
        kept = 0
        for s in ordered:
            if s.start_ms < keep_ms:
                kept += 1
            else:
                s.is_deleted = True
        actions.append(f"已保留前 {keep_ms / 1000:.1f} 秒（共 {kept} 個片段）")

    # 7. 抓高光 / 濃縮成 N 秒（不可只因包含「短影音」三字如「換短影音字幕」就誤刪大部分影片！）
    m_sec = re.search(r"(\d+)\s*秒", text)
    wants_highlight = any(k in text for k in ("高光", "精華", "濃縮")) or (
        bool(m_sec)
        and not (m_time_span or m_trim_head or m_trim_tail or m_keep_head or m_min_sil)
        and any(k in text for k in ("剪成", "縮成", "變成", "短影音", "以內"))
    )
    if wants_highlight:
        target_ms = int(m_sec.group(1)) * 1000 if m_sec else 30_000
        speech_segs = [
            s for s in project.segments if s.kind in ("speech", "highlight") and not s.is_deleted
        ]
        if speech_segs:
            ranked = sorted(speech_segs, key=lambda s: (-s.highlight_score, s.order))
            selected_ids: set[str] = set()
            acc_ms = 0
            for s in ranked:
                dur = max(1, s.end_ms - s.start_ms)
                if acc_ms + dur <= target_ms or not selected_ids:
                    selected_ids.add(s.id)
                    acc_ms += dur
            for s in project.segments:
                s.is_deleted = s.id not in selected_ids
            actions.append(f"依高光評分精選 {len(selected_ids)} 段精華（約 {acc_ms / 1000:.1f} 秒）")

    # 8. 畫幅／畫質／轉場／字幕開關／音樂設定
    if any(k in text for k in ("9:16", "直式", "Reels", "Shorts", "TikTok", "抖音")):
        project.export_settings.aspect_ratio = "9:16"
        actions.append("切換畫幅為 9:16 直式短影音")
    elif any(k in text for k in ("16:9", "橫式", "YouTube")):
        project.export_settings.aspect_ratio = "16:9"
        actions.append("切換畫幅為 16:9 橫式影片")
    elif "1:1" in text or "方形" in text:
        project.export_settings.aspect_ratio = "1:1"
        actions.append("切換畫幅為 1:1 方形")

    if "720p" in text.lower() or "720" in text:
        project.export_settings.resolution = "720p"
        actions.append("切換輸出畫質為 720p")
    elif "1080p" in text.lower() or "1080" in text:
        project.export_settings.resolution = "1080p"
        actions.append("切換輸出畫質為 1080p")

    if any(k in text for k in ("淡入淡出", "加轉場", "柔滑轉場")):
        project.export_settings.transition = "fade"
        actions.append("切點轉場改為「柔滑微淡入淡出」")
    elif any(k in text for k in ("硬切", "取消轉場", "不要轉場", "關閉轉場")):
        project.export_settings.transition = "none"
        actions.append("切點轉場改為「俐落硬切」")

    if any(k in text for k in ("關閉字幕", "不要字幕", "隱藏字幕", "去字幕")):
        project.export_settings.subtitle_enabled = False
        actions.append("已關閉字幕燒錄")
    elif any(k in text for k in ("開啟字幕", "打開字幕", "顯示字幕", "要字幕")):
        project.export_settings.subtitle_enabled = True
        actions.append("已開啟字幕燒錄")

    if any(k in text for k in ("極簡", "Vlog", "質感", "文青")):
        project.export_settings.subtitle_template = "vlog_minimal"
        actions.append("切換字幕為「極簡 Vlog 質感」")
    elif any(k in text for k in ("重點字卡", "知識", "口播")):
        project.export_settings.subtitle_template = "talk_card"
        actions.append("切換字幕為「口播重點字卡」")
    elif any(k in text for k in ("高亮", "綜藝", "動感", "醒目", "短影音字幕", "短影音風格")):
        project.export_settings.subtitle_template = "shorts_pop"
        actions.append("切換字幕為「短影音動態高亮」")

    if project.music:
        if any(k in text for k in ("關閉配樂", "關閉音樂", "不要音樂", "不要配樂")):
            project.music.enabled = False
            actions.append("已關閉背景音樂")
        elif any(k in text for k in ("開啟配樂", "開啟音樂", "打開音樂")):
            project.music.enabled = True
            actions.append("已開啟背景音樂")
        m_duck = re.search(r"閃避[^0-9\-]*(-?\d+)\s*(?:db|dB)?", text)
        if m_duck:
            d_val = float(m_duck.group(1))
            if d_val > 0:
                d_val = -d_val
            project.music.ducking_db = max(-24.0, min(-4.0, d_val))
            project.music.ducking_enabled = True
            actions.append(f"將人聲閃避降幅設為 {project.music.ducking_db:.0f} dB")
        elif any(k in text for k in ("音樂小聲", "配樂小聲", "背景音小聲")):
            project.music.volume_db = max(-28.0, project.music.volume_db - 4.0)
            actions.append(f"將背景音樂音量調低至 {project.music.volume_db:.0f} dB")
        elif any(k in text for k in ("音樂大聲", "配樂大聲", "背景音大聲")):
            project.music.volume_db = min(-4.0, project.music.volume_db + 4.0)
            actions.append(f"將背景音樂音量調高至 {project.music.volume_db:.0f} dB")

    # 9. 加上重點字卡
    m_card = re.search(r"[「『\"]([^」』\"]{2,20})[」』\"]", text)
    if ("字卡" in text or "標題" in text) and m_card:
        card_text = m_card.group(1)
        first_active = next((s for s in project.segments if not s.is_deleted and s.kind != "silence"), None)
        if first_active:
            first_active.title_card = card_text
            actions.append(f"在開頭段落加入標題字卡「{card_text}」")

    # 10. 按關鍵字刪除／還原／只保留（同時支援引號與無引號自然說法，亦支援多子句逗號組合指令）
    _SKIP_KW_TOKENS = {"講錯", "說錯", "重講", "重錄", "重複", "ng", "NG", "靜音", "氣口", "空白", "停頓", "贅詞", "口誤", "全部", "所有"}
    m_del_quoted = re.search(r"(?:刪掉|刪除|剪掉|隱藏|移除|拿掉)[「『\"']([^」』\"']+)[」』\"']", text)
    m_del_natural = re.search(
        r"(?:把(?:包含|含有|提到|講到|說到)([^\s，。！？,.;；「」『』\"']{2,16}?)(?:的片段|那段|這段|段落|句子|的)?(?:刪掉|刪除|剪掉|移除|拿掉)"
        r"|(?:刪掉|刪除|剪掉|隱藏|移除|拿掉)(?:包含|含有|提到|講到|說到)([^\s，。！？,.;；「」『』\"']{2,16}?)(?:的片段|那段|這段|段落|句子|的)?)(?=$|[，。！？、,.;；\s])",
        text,
    )
    m_res_kw = re.search(
        r"(還原|恢復|只保留|只留)(?:包含|含有|提到|講到|說到)[「『\"']?([^\s，。！？,.;；「」『』\"']{2,16}?)[」』\"']?(?:的片段|那段|這段|段落|句子|的)?(?=$|[，。！？、,.;；\s])",
        text,
    )
    if m_del_quoted:
        kw = m_del_quoted.group(1).strip()
        hits = [s for s in project.segments if kw in s.text and not s.is_deleted]
        for s in hits:
            s.is_deleted = True
        if hits:
            actions.append(f"隱藏包含「{kw}」的 {len(hits)} 個片段")
        else:
            info_notes.append(f"逐字稿中找不到包含「{kw}」的保留片段")
    elif not (m_range_idx or m_single_idx or m_last_seg or m_time_span or m_trim_head or m_trim_tail) and m_del_natural:
        kw = (m_del_natural.group(1) or m_del_natural.group(2) or "").strip()
        kw = re.sub(r"(?:的片段|那段|這段|段落|句子|的)$", "", kw).strip()
        if kw and kw not in _SKIP_KW_TOKENS and not re.match(r"^第?[0-9一二兩三四五六七八九十]+(?:段|句|秒)", kw):
            hits = [s for s in project.segments if kw in s.text and not s.is_deleted]
            for s in hits:
                s.is_deleted = True
            if hits:
                actions.append(f"隱藏包含「{kw}」的 {len(hits)} 個片段")
            else:
                info_notes.append(f"逐字稿中找不到包含「{kw}」的保留片段")
    elif not (m_range_idx or m_single_idx or m_last_seg or m_time_span or m_keep_head) and m_res_kw:
        verb = m_res_kw.group(1)
        kw = re.sub(r"(?:的片段|那段|這段|段落|句子|的)$", "", m_res_kw.group(2).strip()).strip()
        if kw and kw not in _SKIP_KW_TOKENS:
            hits = [s for s in project.segments if kw in s.text]
            if hits:
                if verb in ("只保留", "只留"):
                    hit_ids = {s.id for s in hits}
                    for s in project.segments:
                        s.is_deleted = s.id not in hit_ids
                    actions.append(f"只保留包含「{kw}」的 {len(hits)} 個片段")
                else:
                    for s in hits:
                        s.is_deleted = False
                    actions.append(f"已還原包含「{kw}」的 {len(hits)} 個片段")
            else:
                info_notes.append(f"逐字稿中找不到包含「{kw}」的片段")

    # 11. 台灣繁中再校對
    if any(k in text for k in ("繁體", "台灣用語", "校對", "錯字")):
        refined, notes = refine_segments_taiwan(
            project.segments,
            custom_vocabulary=project.engine_settings.custom_vocabulary,
            auto_mark_cuts=False,
        )
        project.segments = refined
        actions.extend(notes or ["已完成台灣繁中用語校對"])

    after_kept_s = _kept_duration_sec(project)

    if not actions:
        if info_notes:
            return (
                "已執行檢查，但時間軸沒有需要新增變更的項目：\n• "
                + "\n• ".join(info_notes),
                [],
                "free_local_rules",
            )
        return (
            "這條指令超出「免費本機規則引擎」的固定語法範圍，因此本次未更動時間軸。\n\n"
            "✅ 免 API Key 可直接執行的常用指令：\n"
            "• 「把講錯／NG 重講刪掉」或「把 NG 偵測調嚴格重新剪」\n"
            "• 「去氣口靜音，節奏調快」或「留白調成 80ms」\n"
            "• 「刪掉第 2 段」／「刪掉 0:10 到 0:25」／「把提到熱身的刪掉」\n"
            "• 「抓 30 秒高光改成 9:16」／「換成極簡 Vlog 字幕」／「關閉字幕」\n\n"
            f"💡 若要理解任意複雜自然語言指令，可切到下方「混合精準模式」並貼上 Google AI Studio 免費層 API Key（$0 不需綁卡，取得網址：{FREE_GEMINI_KEY_URL}）。",
            [],
            "free_local_rules",
        )

    delta_str = f"（預估成片：{before_kept_s:.1f}s → {after_kept_s:.1f}s）" if before_kept_s != after_kept_s else ""
    reply = (
        f"已套用 {len(actions)} 項剪輯調整{delta_str}："
        + "；".join(actions)
        + "。不滿意隨時可點右上角復原（Undo）。"
    )
    if info_notes:
        reply += "\n補充：" + "；".join(info_notes)
    return reply, actions, "free_local_rules"
