"""可切換 AI 引擎路由器：支援免費 GPU / 本機規則模式與選配混合 Gemini API 免費層模式。

遵守最新 google-genai (>=3.8.0) Interactions API 規範，預設使用免費層可用的 gemini-4-hydrogen。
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
    - 否則 -> 走高精準台灣中文規則指令引擎（免費、零延遲、離線可用）。
    會直接就地更新 `project`，並回傳 (reply, actions_applied, engine_used)。
    """
    mode = engine_mode or project.engine_settings.mode
    api_key = _resolve_gemini_key(gemini_api_key)

    if mode == "hybrid_gemini" and api_key:
        try:
            return _execute_command_via_gemini(project, instruction, api_key)
        except Exception as exc:
            logger.warning("Gemini 對話指令降級為本機指令引擎: %s", exc)

    return _execute_command_local(project, instruction)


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


def _execute_command_local(project: ProjectState, instruction: str) -> tuple[str, list[str], str]:
    """免費本機中文自然語言剪輯指令解析器。"""
    text = instruction.strip()
    actions: list[str] = []

    # 1. 還原全部
    if any(k in text for k in ("還原全部", "全部還原", "復原全部", "都不要刪")):
        for s in project.segments:
            s.is_deleted = False
            for w in s.words:
                w.is_deleted = False
        actions.append("已還原全部時間軸片段")

    # 2. 去氣口 / 空白 / 停頓 / 快節奏
    wants_silence_cut = any(
        k in text
        for k in (
            "去氣口",
            "刪氣口",
            "剪氣口",
            "清氣口",
            "刪空白",
            "去空白",
            "清空白",
            "刪停頓",
            "去停頓",
            "清停頓",
            "快節奏",
            "緊湊",
            "智慧清理",
        )
    ) or (
        any(k in text for k in ("氣口", "空白", "停頓"))
        and any(v in text for v in ("去", "刪", "剪", "清", "拿掉", "移除"))
    )
    if wants_silence_cut:
        cnt = 0
        for s in project.segments:
            if s.kind == "silence" and not s.is_deleted:
                s.is_deleted = True
                cnt += 1
        if "緊湊" in text or "快節奏" in text:
            project.export_settings.keep_breath_padding_ms = 80
            actions.append("將呼吸留白縮緊至 80ms（快節奏）")
        if cnt:
            actions.append(f"自動切除 {cnt} 段空白停頓")

    # 2b. 贅詞與 NG 重講清理
    if any(k in text for k in ("贅詞", "口頭禪", "廢話", "NG", "ng", "重講", "口誤", "智慧清理")):
        seg_cnt = 0
        word_cnt = 0
        for s in project.segments:
            if s.kind in ("filler", "ng_take") and not s.is_deleted:
                s.is_deleted = True
                seg_cnt += 1
            elif not s.is_deleted:
                for w in s.words:
                    if w.is_filler and not w.is_deleted:
                        w.is_deleted = True
                        word_cnt += 1
        if seg_cnt or word_cnt:
            detail = f"自動移除 {seg_cnt} 段贅詞／NG 片段"
            if word_cnt:
                detail += f"與 {word_cnt} 處句中贅詞"
            actions.append(detail)

    # 3. 抓高光 / 濃縮成 N 秒（不可只因包含「短影音」三字如「換短影音字幕」就誤刪大部分影片！）
    m_sec = re.search(r"(\d+)\s*秒", text)
    wants_highlight = any(k in text for k in ("高光", "精華", "濃縮")) or (
        bool(m_sec) and any(k in text for k in ("剪成", "縮成", "變成", "短影音", "以內"))
    )
    if wants_highlight:
        target_ms = int(m_sec.group(1)) * 1000 if m_sec else 30_000
        # 尊重使用者已刪除的段落，只從目前保留中的語音挑選高光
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

    # 4. 畫幅切換
    if any(k in text for k in ("9:16", "直式", "Reels", "Shorts", "TikTok", "抖音")):
        project.export_settings.aspect_ratio = "9:16"
        actions.append("切換畫幅為 9:16 直式短影音")
    elif any(k in text for k in ("16:9", "橫式", "YouTube")):
        project.export_settings.aspect_ratio = "16:9"
        actions.append("切換畫幅為 16:9 橫式影片")
    elif "1:1" in text or "方形" in text:
        project.export_settings.aspect_ratio = "1:1"
        actions.append("切換畫幅為 1:1 方形")

    # 5. 字幕風格切換
    if any(k in text for k in ("極簡", "Vlog", "質感", "文青")):
        project.export_settings.subtitle_template = "vlog_minimal"
        actions.append("切換字幕為「極簡 Vlog 質感」")
    elif any(k in text for k in ("重點字卡", "知識", "口播")):
        project.export_settings.subtitle_template = "talk_card"
        actions.append("切換字幕為「口播重點字卡」")
    elif any(k in text for k in ("高亮", "綜藝", "動感", "醒目", "短影音字幕", "短影音風格")):
        project.export_settings.subtitle_template = "shorts_pop"
        actions.append("切換字幕為「短影音動態高亮」")

    # 6. 加上重點字卡
    m_card = re.search(r"[「『\"]([^」』\"]{2,20})[」』\"]", text)
    if ("字卡" in text or "標題" in text) and m_card:
        card_text = m_card.group(1)
        first_active = next((s for s in project.segments if not s.is_deleted and s.kind != "silence"), None)
        if first_active:
            first_active.title_card = card_text
            actions.append(f"在開頭段落加入標題字卡「{card_text}」")

    # 7. 刪掉包含某關鍵字的片段
    m_del = re.search(r"刪掉[「『\"]([^」』\"]+)[」』\"]", text)
    if m_del:
        kw = m_del.group(1)
        hits = 0
        for s in project.segments:
            if kw in s.text:
                s.is_deleted = True
                hits += 1
        if hits:
            actions.append(f"隱藏包含「{kw}」的 {hits} 個片段")

    # 8. 台灣繁中再校對
    if any(k in text for k in ("繁體", "台灣用語", "校對", "錯字")):
        refined, notes = refine_segments_taiwan(
            project.segments,
            custom_vocabulary=project.engine_settings.custom_vocabulary,
            auto_mark_cuts=False,
        )
        project.segments = refined
        actions.extend(notes or ["已完成台灣繁中用語校對"])

    if not actions:
        return (
            "我已收到你的想法！在免費本機模式下，你可以試試這些常用指令：\n"
            "• 「去氣口和 NG 重講，節奏調緊湊」\n"
            "• 「幫我抓 30 秒高光精華並改成 9:16」\n"
            "• 「換成極簡 Vlog 字幕」\n"
            "• 「在開頭加上標題字卡「台灣必學剪輯法」」\n"
            "（若切換至「混合 Gemini 模式」並填入 Google AI Studio 免費層 API Key（不需綁卡），就能理解任意複雜語意剪輯指令！）",
            [],
            "free_local_rules",
        )

    return (
        f"已為你精準執行 {len(actions)} 項剪輯調整："
        + "；".join(actions)
        + "。不滿意隨時可按右上角復原（Undo）。",
        actions,
        "free_local_rules",
    )
