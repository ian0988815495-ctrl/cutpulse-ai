"""FFmpeg 高精準度剪輯、繁體中文字幕燒錄 (ASS)、背景音樂混音與精準人聲閃避渲染引擎。

技術重點 (v2)：
1. 防重疊＋防外洩剪輯排程：
   - 支援「詞級贅詞刪除」真正切掉音訊（僅針對真實對齊詞 ≥ 80ms）。
   - 保留自然呼吸餘韻 (keep_breath_padding_ms) 時絕不侵入已刪除的 NG／贅詞禁區，也不與相鄰保留片段重疊。
   - 連續無斷點片段自動合併為單一 FFmpeg 片段，只在真正切點施加微淡入淡出，消除句中音量塌陷。
2. 零截斷繁體中文 ASS 字幕：
   - 長句自動依標點分時拆成多組雙行字幕（絕不截斷字數），並支援中英間距 (Pangu) 與合法全形跳脫。
   - shorts_pop 使用精準輸出時間軸的 `\\t(t1,t1+1,...)` 逐詞琥珀金高亮，不受留白偏移與停頓漂移影響。
   - 於暫存目錄下以相對檔名 `ass=subtitles.ass` 呼叫 FFmpeg，避免路徑跳脫錯誤。
3. 精準 `ducking_db` 人聲閃避：
   - 直接依輸出時間軸上的人聲區間以 FFmpeg `volume` 表達式平滑降至精確 `ducking_db`（0.15s 漸變），
     徹底告別 sidechaincompress 忽略 `ducking_db` 的問題。
4. iPhone HDR (HLG / Dolby Vision) 自動 SDR 色調映射與單次前置濾鏡分流。
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import detect_cjk_font
from app.engines.speech_aligner import ffmpeg_has_filter, probe_media
from app.models.edl import (
    AspectRatio,
    EditSegment,
    ExportRecord,
    ExportSettings,
    ProjectState,
    SubtitleTemplateId,
    WordToken,
)

logger = logging.getLogger(__name__)


def _target_dimensions(aspect_ratio: AspectRatio, resolution: str) -> tuple[int, int]:
    is_1080 = resolution == "1080p"
    if aspect_ratio == "9:16":
        return (1080, 1920) if is_1080 else (720, 1280)
    if aspect_ratio == "16:9":
        return (1920, 1080) if is_1080 else (1280, 720)
    return (1080, 1080) if is_1080 else (720, 720)


def _collect_forbidden_zones(segments: list[EditSegment]) -> list[tuple[int, int]]:
    """收集不可被呼吸留白滲入的「禁區」：已刪除非靜音段（NG/贅詞/手動刪）與已刪除之真實對齊詞。"""
    zones: list[tuple[int, int]] = []
    for seg in segments:
        if seg.end_ms <= seg.start_ms:
            continue
        if seg.is_deleted and seg.kind != "silence":
            zones.append((seg.start_ms, seg.end_ms))
        elif not seg.is_deleted and seg.words_aligned and seg.words:
            for w in seg.words:
                if w.is_deleted and (w.end_ms - w.start_ms) >= 80:
                    zones.append((max(seg.start_ms, w.start_ms), min(seg.end_ms, w.end_ms)))
    zones.sort()
    return zones


def _has_forbidden_between(zones: list[tuple[int, int]], left_ms: int, right_ms: int) -> bool:
    """檢查開區間或緊貼處 [left_ms, right_ms] 內是否夾著被刪除的非靜音禁區。"""
    if right_ms < left_ms:
        return True
    for zs, ze in zones:
        if ze <= left_ms:
            continue
        if zs >= right_ms:
            break
        # 禁區與 (left_ms, right_ms) 有重疊，或正好被夾在中間
        if ze > left_ms and zs < right_ms:
            return True
        if left_ms == right_ms and zs == left_ms:
            return True
    return False


def _split_segment_by_deleted_words(seg: EditSegment) -> list[tuple[int, int, list[WordToken]]]:
    """若區段具真實詞對齊且有被刪除的詞 (≥ 80ms)，將區段切為多個保留子區間，過濾掉 < 60ms 的碎片。"""
    if not seg.words_aligned or not seg.words:
        active = [w for w in seg.words if not w.is_deleted and w.text.strip()]
        return [(seg.start_ms, seg.end_ms, active)]

    cut_spans: list[tuple[int, int]] = []
    for w in sorted(seg.words, key=lambda x: x.start_ms):
        if w.is_deleted and (w.end_ms - w.start_ms) >= 80:
            ws = max(seg.start_ms, w.start_ms)
            we = min(seg.end_ms, w.end_ms)
            if we - ws >= 80:
                if cut_spans and ws <= cut_spans[-1][1] + 20:
                    cut_spans[-1] = (cut_spans[-1][0], max(cut_spans[-1][1], we))
                else:
                    cut_spans.append((ws, we))

    if not cut_spans:
        active = [w for w in seg.words if not w.is_deleted and w.text.strip()]
        return [(seg.start_ms, seg.end_ms, active)]

    ranges: list[tuple[int, int]] = []
    cursor = seg.start_ms
    for cs, ce in cut_spans:
        if cs - cursor >= 60:
            ranges.append((cursor, cs))
        cursor = max(cursor, ce)
    if seg.end_ms - cursor >= 60:
        ranges.append((cursor, seg.end_ms))

    result: list[tuple[int, int, list[WordToken]]] = []
    for rs, re_ in ranges:
        sub_words = [
            w
            for w in seg.words
            if not w.is_deleted and w.text.strip() and w.end_ms > rs and w.start_ms < re_
        ]
        result.append((rs, re_, sub_words))
    return result


def _compute_kept_timeline(
    segments: list[EditSegment],
    media_duration_ms: int,
    padding_ms: int,
) -> list[dict]:
    """
    從非破壞性 EDL 算出實際要送進 FFmpeg 拼接的來源片段 (clips) 與精準輸出時間映射：
    - 保留呼吸餘韻絕不侵入已刪除 NG/贅詞禁區
    - 連續且無禁區隔開的片段合併為單一 clip（無重疊、無多餘切點淡出淡入）
    - 每個 clip 皆附上 `entries`（來源子區段與對應的輸出時間軸）與 `segment`（主代表段）
    """
    ordered = sorted(segments, key=lambda s: s.order)
    forbidden = _collect_forbidden_zones(ordered)
    half_pad = max(0, padding_ms // 2)

    raw_ranges: list[dict] = []
    for seg in ordered:
        if seg.is_deleted or seg.end_ms <= seg.start_ms:
            continue
        for rs, re_, sub_words in _split_segment_by_deleted_words(seg):
            if re_ <= rs:
                continue
            p_start = max(0, rs - half_pad)
            p_end = min(media_duration_ms, re_ + half_pad)

            # 絕不滲入任何禁區
            for zs, ze in forbidden:
                if ze <= rs and ze > p_start:
                    p_start = ze
                elif zs < rs < ze:
                    p_start = max(p_start, ze)
                if zs >= re_ and zs < p_end:
                    p_end = zs
                elif zs < re_ < ze:
                    p_end = min(p_end, zs)

            p_start = min(p_start, rs)
            p_end = max(p_end, re_)
            if p_end <= p_start:
                continue

            raw_ranges.append(
                {
                    "segment": seg,
                    "orig_start_ms": rs,
                    "orig_end_ms": re_,
                    "pad_start_ms": p_start,
                    "pad_end_ms": p_end,
                    "words": sub_words,
                }
            )

    if not raw_ranges:
        raise ValueError("目前所有片段都被標記為刪除了，請至少保留一個片段再匯出！")

    # 合併連續且無禁區隔開、彼此重疊或間距 ≤ 30ms 的區間
    merged_clips: list[dict] = []
    for item in raw_ranges:
        if merged_clips:
            prev = merged_clips[-1]
            prev_last = prev["entries"][-1]
            monotonic = item["orig_start_ms"] >= prev_last["orig_end_ms"]
            no_forbidden = not _has_forbidden_between(
                forbidden, prev_last["orig_end_ms"], item["orig_start_ms"]
            )
            if monotonic and no_forbidden and item["pad_start_ms"] <= prev["src_end_ms"] + 30:
                prev["src_end_ms"] = max(prev["src_end_ms"], item["pad_end_ms"])
                prev["entries"].append(item)
                continue
            # 若未合併但單調遞增且 pad 重疊，將邊界切在中點避免重複音訊
            if monotonic and item["pad_start_ms"] < prev["src_end_ms"]:
                mid = (prev_last["orig_end_ms"] + item["orig_start_ms"]) // 2
                prev["src_end_ms"] = max(prev_last["orig_end_ms"], min(prev["src_end_ms"], mid))
                item["pad_start_ms"] = min(item["orig_start_ms"], max(item["pad_start_ms"], prev["src_end_ms"]))

        merged_clips.append(
            {
                "src_start_ms": item["pad_start_ms"],
                "src_end_ms": item["pad_end_ms"],
                "entries": [item],
            }
        )

    # 計算輸出時間軸
    plan: list[dict] = []
    out_cursor_ms = 0
    for clip in merged_clips:
        src_s = clip["src_start_ms"]
        src_e = clip["src_end_ms"]
        if src_e <= src_s:
            continue
        dur = src_e - src_s
        out_s = out_cursor_ms
        out_e = out_cursor_ms + dur

        mapped_entries: list[dict] = []
        for ent in clip["entries"]:
            ent_out_s = out_s + max(0, ent["orig_start_ms"] - src_s)
            ent_out_e = out_s + min(dur, max(0, ent["orig_end_ms"] - src_s))
            mapped_entries.append(
                {
                    "segment": ent["segment"],
                    "orig_start_ms": ent["orig_start_ms"],
                    "orig_end_ms": ent["orig_end_ms"],
                    "out_start_ms": ent_out_s,
                    "out_end_ms": max(ent_out_s + 20, ent_out_e),
                    "words": ent["words"],
                }
            )

        plan.append(
            {
                "segment": mapped_entries[0]["segment"],
                "entries": mapped_entries,
                "src_start_ms": src_s,
                "src_end_ms": src_e,
                "out_start_ms": out_s,
                "out_end_ms": out_e,
                "duration_ms": dur,
            }
        )
        out_cursor_ms = out_e

    return plan


def _fmt_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs = (ms // 10) % 100
    total_sec = ms // 1000
    sec = total_sec % 60
    mins = (total_sec // 60) % 60
    hrs = total_sec // 3600
    return f"{hrs}:{mins:02d}:{sec:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    """將 ASS 特殊控制字元轉為安全全形字元（libass 不支援 \\{ 跳脫）。"""
    return (
        text.replace("\\", "＼")
        .replace("{", "｛")
        .replace("}", "｝")
        .replace("\r\n", "\n")
        .replace("\n", r"\N")
    )


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_latin_or_digit(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "_+-")


def _join_tokens_pangu(texts: list[str]) -> str:
    """以台灣排版習慣拼接詞語（中英文與英文單詞間自動補空白，標點不亂加空白）。"""
    out = ""
    for raw in texts:
        t = raw.strip()
        if not t:
            continue
        if out:
            prev_ch = out[-1]
            next_ch = t[0]
            if (
                (_is_cjk(prev_ch) and _is_latin_or_digit(next_ch))
                or (_is_latin_or_digit(prev_ch) and _is_cjk(next_ch))
                or (_is_latin_or_digit(prev_ch) and _is_latin_or_digit(next_ch))
            ):
                out += " "
        out += t
    return out


def _strip_trailing_soft_punct(text: str) -> str:
    """字幕結尾移除多餘的「，。、」，保留驚嘆號與問號語氣。"""
    return re.sub(r"[，。、,]+$", "", text.strip())


def _wrap_zh_line(text: str, max_chars: int) -> str:
    """依中文與標點習慣自然換行，絕不截斷任何文字。"""
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    lines: list[str] = []
    buf = ""
    for ch in clean:
        buf += ch
        if len(buf) >= max_chars and ch in "，。！？、 ,.!?":
            lines.append(buf.strip())
            buf = ""
        elif len(buf) >= max_chars + 2:
            lines.append(buf.strip())
            buf = ""
    if buf.strip():
        lines.append(buf.strip())
    return r"\N".join(lines)


def _chunk_words_to_cues(
    words: list[tuple[str, int, int]],
    max_chars_per_line: int,
) -> list[list[tuple[str, int, int]]]:
    """將一連串已對應到輸出時間的 (text, out_start, out_end) 詞語切成每組 ≤ 2 行的字幕 cue，絕不截斷。"""
    limit = max(8, max_chars_per_line * 2)
    cues: list[list[tuple[str, int, int]]] = []
    buf: list[tuple[str, int, int]] = []
    acc_len = 0

    for item in words:
        wt = item[0]
        wlen = len(wt)
        if buf and acc_len + wlen > limit:
            cues.append(buf)
            buf = []
            acc_len = 0
        buf.append(item)
        acc_len += wlen
        # 若已達單行以上且剛好落在句讀標點，順勢換下一條 cue，視覺更俐落
        if acc_len >= max_chars_per_line and wt and wt[-1] in "。！？!?，,；;":
            cues.append(buf)
            buf = []
            acc_len = 0

    if buf:
        cues.append(buf)
    return cues


def _chunk_plain_text_to_cues(
    text: str,
    out_start_ms: int,
    out_end_ms: int,
    max_chars_per_line: int,
) -> list[tuple[int, int, str]]:
    """無詞級時間戳時，將長句依標點切為多組 ≤ 2 行的時序字幕，絕不截斷任何字元。"""
    clean = text.strip()
    if not clean:
        return []
    limit = max(8, max_chars_per_line * 2)
    if len(clean) <= limit:
        return [(out_start_ms, out_end_ms, _strip_trailing_soft_punct(clean))]

    chunks: list[str] = []
    buf = ""
    for ch in clean:
        buf += ch
        if len(buf) >= max_chars_per_line and ch in "。！？!?，,、；;":
            chunks.append(buf.strip())
            buf = ""
        elif len(buf) >= limit:
            chunks.append(buf.strip())
            buf = ""
    if buf.strip():
        chunks.append(buf.strip())

    total_chars = max(1, sum(len(c) for c in chunks))
    total_dur = max(100, out_end_ms - out_start_ms)
    cursor = out_start_ms
    res: list[tuple[int, int, str]] = []
    for i, chunk in enumerate(chunks):
        dur = int(round(total_dur * (len(chunk) / total_chars)))
        end = out_end_ms if i == len(chunks) - 1 else min(out_end_ms, cursor + max(120, dur))
        res.append((cursor, max(cursor + 80, end), _strip_trailing_soft_punct(chunk)))
        cursor = end
    return res


def _format_cue_lines_with_words(
    cue_words: list[tuple[str, int, int]],
    cue_start_ms: int,
    max_chars: int,
    karaoke: bool,
) -> str:
    """將單一 cue 的詞語組成 1~2 行 ASS 文字；shorts_pop 模式以 \\t() 精準逐詞琥珀金高亮。"""
    # 清理最末詞的尾隨「，。、」
    cleaned_words = list(cue_words)
    while cleaned_words:
        last_txt, ls, le = cleaned_words[-1]
        stripped = _strip_trailing_soft_punct(last_txt)
        if stripped:
            cleaned_words[-1] = (stripped, ls, le)
            break
        cleaned_words.pop()
    if not cleaned_words:
        return ""

    if not karaoke:
        joined = _join_tokens_pangu([w[0] for w in cleaned_words])
        return _wrap_zh_line(_escape_ass_text(joined), max_chars)

    parts: list[str] = []
    line_len = 0
    line_broken = False
    prev_raw = ""

    for raw_txt, ws_out, we_out in cleaned_words:
        t = raw_txt.strip()
        if not t:
            continue
        if not line_broken and line_len >= max_chars and parts:
            parts.append(r"\N")
            line_broken = True
            line_len = 0
            prev_raw = ""

        spacer = ""
        if prev_raw:
            p_ch = prev_raw[-1]
            n_ch = t[0]
            if (
                (_is_cjk(p_ch) and _is_latin_or_digit(n_ch))
                or (_is_latin_or_digit(p_ch) and _is_cjk(n_ch))
                or (_is_latin_or_digit(p_ch) and _is_latin_or_digit(n_ch))
            ):
                spacer = " "

        t1 = max(0, ws_out - cue_start_ms)
        t2 = max(t1 + 40, we_out - cue_start_ms)
        esc = _escape_ass_text(t)
        # 預設純白 (&HFFFFFF&) → 念到此詞瞬間切為亮琥珀金 (&H3A87E8& in BGR = #E8873A) → 念完回到純白
        parts.append(
            f"{spacer}{{\\1c&HFFFFFF&\\t({t1},{t1 + 1},\\1c&H3A87E8&)\\t({t2},{t2 + 1},\\1c&HFFFFFF&)}}{esc}"
        )
        line_len += len(spacer) + len(t)
        prev_raw = t

    return "".join(parts)


def generate_ass_subtitle(
    kept_plan: list[dict],
    width: int,
    height: int,
    template: SubtitleTemplateId,
    font_name: str,
) -> str:
    """依據三套高質感繁中模板產出 ASS 字幕檔內容（含重點標題字卡與無漂移逐詞高亮）。"""
    is_vertical = height > width
    base_size = int(width * (0.056 if is_vertical else 0.036))
    margin_v = int(height * (0.20 if is_vertical else 0.09))
    max_chars = 13 if is_vertical else 22

    # ASS 顏色格式為 &HAABBGGRR (BGR)，PrimaryColour 為一般顯示色（純白），不再反轉
    if template == "shorts_pop":
        sub_style = (
            f"Style: Default,{font_name},{int(base_size * 1.12)},&H00FFFFFF,&H00FFFFFF,"
            f"&H00121210,&H80000000,-1,0,0,0,100,100,1.5,0,1,4.5,2,2,60,60,{margin_v},1"
        )
    elif template == "vlog_minimal":
        sub_style = (
            f"Style: Default,{font_name},{int(base_size * 0.86)},&H00F4F3EE,&H00F4F3EE,"
            f"&H96141413,&H00000000,0,0,0,0,100,100,2.5,0,3,10,0,2,70,70,{int(margin_v * 0.8)},1"
        )
    else:
        sub_style = (
            f"Style: Default,{font_name},{int(base_size * 0.96)},&H00FFFFFF,&H00FFFFFF,"
            f"&H70101010,&H60000000,-1,0,0,0,100,100,1.2,0,3,8,0,2,64,64,{margin_v},1"
        )

    card_size = int(base_size * (1.22 if is_vertical else 1.05))
    card_margin_v = int(height * (0.14 if is_vertical else 0.10))
    card_style = (
        f"Style: TitleCard,{font_name},{card_size},&H00141413,&H00141413,"
        f"&H003A87E8,&H50000000,-1,0,0,0,100,100,2.0,0,3,14,0,8,60,60,{card_margin_v},1"
    )

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        sub_style,
        card_style,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    # 先收集所有字幕 cue 與字卡事件，再做短間距銜接 (< 300ms)
    card_events: list[tuple[int, int, str]] = []
    sub_cues: list[dict] = []  # {"start": int, "end": int, "body": str, "fade": int}

    for clip in kept_plan:
        clip_src_s = clip["src_start_ms"]
        clip_out_s = clip["out_start_ms"]
        clip_out_e = clip["out_end_ms"]
        entries = clip.get("entries") or [
            {
                "segment": clip["segment"],
                "orig_start_ms": clip["segment"].start_ms,
                "orig_end_ms": clip["segment"].end_ms,
                "out_start_ms": clip_out_s,
                "out_end_ms": clip_out_e,
                "words": [w for w in clip["segment"].words if not w.is_deleted and w.text.strip()],
            }
        ]

        seen_cards: set[str] = set()
        for ent in entries:
            seg: EditSegment = ent["segment"]
            if seg.kind == "silence" or not seg.text.strip():
                continue

            ent_out_s = ent["out_start_ms"]
            ent_out_e = ent["out_end_ms"]

            if seg.title_card and seg.id not in seen_cards:
                seen_cards.add(seg.id)
                card_txt = _escape_ass_text(seg.title_card.strip())
                card_events.append((ent_out_s, ent_out_e, card_txt))

            active_words: list[WordToken] = [w for w in ent["words"] if not w.is_deleted and w.text.strip()]
            if active_words:
                mapped_words: list[tuple[str, int, int]] = []
                for w in active_words:
                    ws_out = max(clip_out_s, min(clip_out_e, clip_out_s + (w.start_ms - clip_src_s)))
                    we_out = max(ws_out + 30, min(clip_out_e, clip_out_s + (w.end_ms - clip_src_s)))
                    mapped_words.append((w.text, ws_out, we_out))

                cue_groups = _chunk_words_to_cues(mapped_words, max_chars)
                for cg in cue_groups:
                    c_start = cg[0][1]
                    c_end = max(c_start + 120, cg[-1][2])
                    body = _format_cue_lines_with_words(
                        cg,
                        cue_start_ms=c_start,
                        max_chars=max_chars,
                        karaoke=(template == "shorts_pop"),
                    )
                    if body:
                        sub_cues.append(
                            {
                                "start": c_start,
                                "end": c_end,
                                "body": body,
                                "fade": 70 if template == "shorts_pop" else 90,
                            }
                        )
            else:
                for c_start, c_end, c_txt in _chunk_plain_text_to_cues(
                    seg.text, ent_out_s, ent_out_e, max_chars
                ):
                    if not c_txt:
                        continue
                    wrapped = _wrap_zh_line(_escape_ass_text(c_txt), max_chars)
                    sub_cues.append({"start": c_start, "end": c_end, "body": wrapped, "fade": 90})

    # 銜接相鄰字幕 cue（間隔 < 300ms 直接補齊，避免閃爍；並確保絕不重疊）
    for i in range(len(sub_cues) - 1):
        gap = sub_cues[i + 1]["start"] - sub_cues[i]["end"]
        if 0 < gap < 300:
            sub_cues[i]["end"] = sub_cues[i + 1]["start"]
        elif gap < 0:
            sub_cues[i]["end"] = max(sub_cues[i]["start"] + 60, sub_cues[i + 1]["start"])

    events: list[str] = []
    for cs, ce, card_txt in card_events:
        events.append(
            f"Dialogue: 2,{_fmt_ass_time(cs)},{_fmt_ass_time(ce)},TitleCard,,0,0,0,,{{\\fad(160,160)}} {card_txt} "
        )
    for cue in sub_cues:
        events.append(
            f"Dialogue: 1,{_fmt_ass_time(cue['start'])},{_fmt_ass_time(cue['end'])},Default,,0,0,0,,"
            f"{{\\fad({cue['fade']},{cue['fade']})}}{cue['body']}"
        )

    return "\n".join(header + events) + "\n"


def _build_ducking_volume_expr(
    kept_plan: list[dict],
    ducking_db: float,
    ramp_sec: float = 0.15,
    max_terms: int = 150,
) -> str | None:
    """
    依據輸出時間軸上的人聲區間建立精準 FFmpeg volume 表達式：
    有人聲時以 ramp_sec 平滑壓低至精確 ducking_db，無人聲時自動回升至 0dB。
    """
    raw_intervals: list[tuple[float, float]] = []
    for clip in kept_plan:
        entries = clip.get("entries") or []
        for ent in entries:
            seg: EditSegment = ent["segment"]
            if seg.kind == "silence":
                continue
            s_sec = max(0.0, ent["out_start_ms"] / 1000.0 - 0.08)
            e_sec = ent["out_end_ms"] / 1000.0 + 0.08
            if e_sec > s_sec:
                raw_intervals.append((s_sec, e_sec))

    if not raw_intervals:
        return None

    raw_intervals.sort()

    def _merge(intervals: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for s, e in intervals:
            if out and s <= out[-1][1] + gap:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    # 合併間隔小於 2*ramp_sec 的區間，避免淡出淡入斜坡重疊；過多區間時逐步放寬合併間距
    merge_gap = max(0.32, ramp_sec * 2.2)
    merged = _merge(raw_intervals, merge_gap)
    while len(merged) > max_terms:
        merge_gap *= 1.6
        merged = _merge(merged, merge_gap)

    # ducking_db 例如 -14.0 -> 增益係數 G ≈ 0.1995
    clamped_db = max(-40.0, min(0.0, float(ducking_db)))
    gain = 10.0 ** (clamped_db / 20.0)
    if gain >= 0.99:
        return None

    terms = [
        f"clip(min((t-{s:.3f})/{ramp_sec:.2f},({e:.3f}-t)/{ramp_sec:.2f}),0,1)"
        for s, e in merged
    ]
    sum_expr = "+".join(terms)
    return f"1-(1-{gain:.4f})*min(1,{sum_expr})"


def render_project_video(
    project: ProjectState,
    source_video: Path,
    music_file: Path | None,
    output_dir: Path,
) -> ExportRecord:
    """
    執行完整 FFmpeg 精準剪輯渲染，輸出相容 iPhone 相簿 (H.264 yuv420p + AAC + faststart) 的 MP4 成片。
    """
    if not project.media:
        raise ValueError("專案尚未上傳原始影片")

    output_dir.mkdir(parents=True, exist_ok=True)
    settings: ExportSettings = project.export_settings
    width, height = _target_dimensions(settings.aspect_ratio, settings.resolution)

    kept_plan = _compute_kept_timeline(
        segments=project.segments,
        media_duration_ms=project.media.duration_ms,
        padding_ms=settings.keep_breath_padding_ms,
    )
    total_out_ms = kept_plan[-1]["out_end_ms"]

    export_id = f"exp_{uuid.uuid4().hex[:8]}"
    out_filename = f"{project.id}_{export_id}.mp4"
    out_path = (output_dir / out_filename).resolve()
    src_abs = source_video.resolve()
    music_abs = music_file.resolve() if music_file else None

    font_name, _font_path = detect_cjk_font()
    has_audio = project.media.has_audio
    use_music = bool(music_abs and music_abs.exists() and project.music and project.music.enabled)
    use_hdr_tonemap = bool(
        project.media.is_hdr and ffmpeg_has_filter("zscale") and ffmpeg_has_filter("tonemap")
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        ass_path = tmp_path / "subtitles.ass"

        if settings.subtitle_enabled:
            ass_content = generate_ass_subtitle(
                kept_plan=kept_plan,
                width=width,
                height=height,
                template=settings.subtitle_template,
                font_name=font_name,
            )
            ass_path.write_text(ass_content, encoding="utf-8")

        filters: list[str] = []
        v_labels: list[str] = []
        a_labels: list[str] = []

        n_clips = len(kept_plan)
        fade_sec = max(0.0, settings.audio_fade_ms / 1000.0)
        # dissolve 與 fade 統一視為平滑淡入淡出轉場
        v_fade_sec = (
            (settings.transition_duration_ms / 1000.0)
            if settings.transition in ("fade", "dissolve")
            else 0.0
        )

        # 單次前置濾鏡：HDR→SDR 色調映射（如需要）+ 畫幅縮放裁切 + setsar=1，再分流至各剪輯區段
        pre_v_parts: list[str] = []
        if use_hdr_tonemap:
            pre_v_parts.append(
                "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
            )
        pre_v_parts.append(
            f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"
        )
        pre_v_chain = ",".join(pre_v_parts)

        if n_clips == 1:
            filters.append(f"[0:v]{pre_v_chain}[vpre0]")
            if has_audio:
                filters.append("[0:a]anull[apre0]")
        else:
            v_split_outs = "".join(f"[vpre{i}]" for i in range(n_clips))
            filters.append(f"[0:v]{pre_v_chain},split={n_clips}{v_split_outs}")
            if has_audio:
                a_split_outs = "".join(f"[apre{i}]" for i in range(n_clips))
                filters.append(f"[0:a]asplit={n_clips}{a_split_outs}")

        for idx, item in enumerate(kept_plan):
            s_sec = item["src_start_ms"] / 1000.0
            e_sec = item["src_end_ms"] / 1000.0
            dur_sec = max(0.05, e_sec - s_sec)

            v_chain = f"[vpre{idx}]trim=start={s_sec:.3f}:end={e_sec:.3f},setpts=PTS-STARTPTS"
            if v_fade_sec > 0 and dur_sec > v_fade_sec * 2.2:
                if idx > 0:
                    v_chain += f",fade=t=in:st=0:d={v_fade_sec:.3f}"
                if idx < n_clips - 1:
                    v_chain += f",fade=t=out:st={dur_sec - v_fade_sec:.3f}:d={v_fade_sec:.3f}"
            v_chain += f"[v{idx}]"
            filters.append(v_chain)
            v_labels.append(f"[v{idx}]")

            if has_audio:
                a_chain = f"[apre{idx}]atrim=start={s_sec:.3f}:end={e_sec:.3f},asetpts=PTS-STARTPTS"
                # 僅在真實切點（非首尾或切點處）施加微淡入淡出防爆音，相鄰無縫句已合併為單一 clip
                if fade_sec > 0 and dur_sec > fade_sec * 2.5:
                    if idx > 0:
                        a_chain += f",afade=t=in:st=0:d={fade_sec:.3f}"
                    if idx < n_clips - 1:
                        a_chain += f",afade=t=out:st={dur_sec - fade_sec:.3f}:d={fade_sec:.3f}"
                a_chain += f"[a{idx}]"
                filters.append(a_chain)
                a_labels.append(f"[a{idx}]")

        if n_clips == 1:
            if has_audio:
                filters.append("[v0]null[vcat]")
                filters.append("[a0]anull[acat]")
            else:
                filters.append("[v0]null[vcat]")
        else:
            if has_audio:
                concat_inputs = "".join(f"{v_labels[i]}{a_labels[i]}" for i in range(n_clips))
                filters.append(f"{concat_inputs}concat=n={n_clips}:v=1:a=1[vcat][acat]")
            else:
                concat_inputs = "".join(v_labels)
                filters.append(f"{concat_inputs}concat=n={n_clips}:v=1:a=0[vcat]")

        # 燒錄繁體中文 ASS 字幕（透過 cwd=tmpdir 使用相對檔名 ass=subtitles.ass 徹底免除路徑跳脫問題）
        if settings.subtitle_enabled:
            filters.append("[vcat]ass=subtitles.ass[vout]")
            final_v = "[vout]"
        else:
            final_v = "[vcat]"

        # 音軌處理：匯入本機配樂＋精準 ducking_db 人聲閃避
        inputs = ["-i", str(src_abs)]
        final_a: str | None = "[acat]" if has_audio else None

        if use_music and music_abs and project.music:
            inputs.extend(["-stream_loop", "-1", "-i", str(music_abs)])
            vol_db = project.music.volume_db
            total_sec = max(0.2, total_out_ms / 1000.0)
            music_out_fade = min(0.8, total_sec * 0.2)
            bgm_base = (
                f"[1:a]atrim=duration={total_sec:.3f},asetpts=PTS-STARTPTS,"
                f"volume={vol_db:.1f}dB,"
                f"afade=t=out:st={max(0.0, total_sec - music_out_fade):.3f}:d={music_out_fade:.3f}"
            )

            if has_audio and project.music.ducking_enabled:
                duck_expr = _build_ducking_volume_expr(kept_plan, project.music.ducking_db)
                if duck_expr:
                    # FFmpeg filter_complex 單引號內逗號須保留於引號內（不需要反斜線跳脫）
                    filters.append(f"{bgm_base},volume='{duck_expr}':eval=frame[bgm_duck]")
                else:
                    filters.append(f"{bgm_base}[bgm_duck]")
                filters.append("[acat][bgm_duck]amix=inputs=2:duration=first:normalize=0[aout]")
                final_a = "[aout]"
            elif has_audio:
                filters.append(f"{bgm_base}[bgm]")
                filters.append("[acat][bgm]amix=inputs=2:duration=first:normalize=0[aout]")
                final_a = "[aout]"
            else:
                filters.append(f"{bgm_base}[aout]")
                final_a = "[aout]"

        filter_complex = ";".join(filters)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            final_v,
        ]
        if final_a:
            cmd.extend(["-map", final_a, "-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
        else:
            cmd.append("-an")

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )

        logger.info("執行 FFmpeg 渲染指令 (%d 段合併拼接 -> %s)", n_clips, out_path.name)
        proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg 渲染失敗：{proc.stderr[-600:]}")

    out_meta = probe_media(out_path)
    return ExportRecord(
        export_id=export_id,
        filename=out_filename,
        created_at=datetime.now(timezone.utc).isoformat(),
        duration_ms=out_meta.duration_ms,
        size_bytes=out_meta.size_bytes,
        aspect_ratio=settings.aspect_ratio,
        subtitle_template=settings.subtitle_template,
    )
