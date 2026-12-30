"""台灣繁體中文口語校對、專有名詞統一、贅詞與高精度「講錯重講 (NG Take)」偵測引擎。

100% 免費離線演算法核心，專為台灣口播創作者「講錯就重講一遍」的真實習慣設計，
同時內建反誤判護欄（列點序號、常見起手式、談論剪輯本身等不會誤刪）：
1. 兩級口誤提示語（強提示可於單句內精準切分「講錯重來 + 正確句」，弱提示僅限純提示句），
   並只在提示語前無實質內容且間隔 ≤ 8 秒時回溯標記前一句。
2. 半句卡詞重開：前句講到一半中斷，後句以相同開頭完整重講 -> 自動刪前留後。
3. 連續多遍重講鏈 (Take 1 -> Take 2 -> Take 3)：跨過靜音與贅詞，自動只保留最後一遍。
4. 高相似度／字詞雙元組 (Bigram) 覆蓋率偵測，並對詞級贅詞區分「必然贅詞」與「需對齊停頓佐證的語助詞」。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from app.models.edl import EditSegment, WordToken

# 常見大陸用語／簡轉繁誤譯 -> 台灣慣用繁體對照表
TW_TERM_MAP: dict[str, str] = {
    "視頻": "影片",
    "短视频": "短影音",
    "短視頻": "短影音",
    "軟件": "軟體",
    "硬件": "硬體",
    "網絡": "網路",
    "信息": "資訊",
    "項目": "專案",
    "默認": "預設",
    "鏈接": "連結",
    "屏幕": "螢幕",
    "攝像頭": "鏡頭",
    "質量": "品質",
    "像素": "畫素",
    "文件夾": "資料夾",
    "數據": "資料",
    "博主": "創作者",
    "點讚": "按讚",
    "激光": "雷射",
    "打印": "列印",
    "程序": "程式",
    "鼠標": "滑鼠",
    "優化": "最佳化",
    "高清": "高畫質",
    "剪辑": "剪輯",
    "音频": "音訊",
    "音頻": "音訊",
    "界面": "介面",
    "內存": "記憶體",
    "硬盤": "硬碟",
    "手機端": "手機版",
}

# 必然屬於口語猶豫的詞（在詞級也安全可標記為贅詞）
HARD_FILLER_TOKENS = {
    "嗯",
    "嗯嗯",
    "呃",
    "呃呃",
    "欸",
    "uh",
    "um",
    "emm",
}

# 依上下文可能具實義的語助詞／代名詞（獨立成句算贅詞；詞級需有真實對齊且前後停頓 ≥ 180ms 或位於句首）
AMBIGUOUS_FILLER_TOKENS = {
    "啊",
    "啊啊",
    "那個",
    "那個那個",
    "就是說",
    "就是那個",
    "然後呢",
    "對啊對啊",
}

TW_FILLER_TOKENS = HARD_FILLER_TOKENS | AMBIGUOUS_FILLER_TOKENS

# 單純語氣前綴／感嘆詞（計算剩餘實質字數時會先剔除）
_INTERJECTION_RE = re.compile(
    r"^(?:哎呀|唉呀|喔|哦|啊|欸|嗯|呃|好|好了|那|算了|抱歉|不好意思|等一下|等等|對不起|[，。！？、,.!?\s…—\-])+"
)
_STRIP_INTERJECTION_TOKENS = (
    "不好意思",
    "對不起",
    "等一下",
    "算了",
    "哎呀",
    "唉呀",
    "好了",
    "抱歉",
    "等等",
    "啊",
    "喔",
    "哦",
    "欸",
    "嗯",
    "呃",
    "好",
    "那",
)

# 強口誤提示（允許將「口誤提示 + 正確重講」拆成兩段，只刪前半、保留後半）
STRONG_CUE_RE = re.compile(
    r"(?:"
    r"(?:講|說|唸|念)錯了?[，,、！!?\s]*(?:重|再)(?:來|講|錄|說)?(?:一[次遍])?"
    r"|重新(?:講|說|來|錄)(?:一[次遍])?"
    r"|重來(?:一[次遍])?"
    r"|重講(?:一[次遍])?"
    r"|重錄(?:一[次遍])?"
    r"|卡詞了?"
    r"|吃螺絲了?"
    r"|口誤了?"
    r"|不對不對"
    r"|不對[，,、！!?\s]*(?:重|再)(?:來|講|錄|說)?"
    r"|等一下[，,、！!?\s]*(?:重|再)(?:來|講|錄|說)?"
    r")"
)

# 模糊口誤提示（如「講錯了」：須為純提示句、或後接重來、或後方內容與前文重講高度相似，避免誤刪「如果你講錯了也沒關係」）
AMBIGUOUS_CUE_RE = re.compile(r"(?:講|說|唸|念)錯了?")

# 弱口誤提示（僅當整句扣除感嘆詞與提示詞後剩餘 ≤ 2 字才視為口誤，避免誤刪「我再一次提醒大家」）
WEAK_CUE_RE = re.compile(
    r"(?:"
    r"再(?:講|說|來)?一(?:次|遍)"
    r"|不對"
    r"|等一下"
    r"|(?:這段|前面)(?:剪掉|切掉)"
    r"|卡一下"
    r")"
)

# 緊接在「講錯／重講」後方若出現這些詞，代表創作者是在「討論」講錯或重講本身，而非真的重錄
_META_CONTINUATION_RE = re.compile(
    r"^(?:的時候|的話|的片段|的部分|的句子|時|也會|也沒|也不用|不用|不會|會自動|功能|偵測|模式|機制|習慣|按鈕|怎麼)"
)

# 列點序號偵測（避免「第一個技巧…／第二個技巧…」被誤判為重講）
_ORDINAL_PREFIX_RE = re.compile(
    r"^(?:"
    r"第([一二三四五六七八九十百0-9]+)"
    r"|([0-9]+)[、.．)）]"
    r"|([一二三四五六七八九十])[、.．]"
    r"|(?:步驟|技巧|方法|重點|原則|秘訣|招數)([一二三四五六七八九十0-9]+)"
    r"|(首先|其次|再來|最後|接下來|另外|第一點|第二點|第三點|第四點|第五點)"
    r")"
)

_OPENCC_INSTANCE = None
_OPENCC_INIT_DONE = False


def _try_opencc_s2twp(text: str) -> str:
    """若環境已安裝 OpenCC，先做標準簡體轉台灣正體慣用語 (s2twp)，並快取轉換器實例。"""
    global _OPENCC_INSTANCE, _OPENCC_INIT_DONE
    if not _OPENCC_INIT_DONE:
        _OPENCC_INIT_DONE = True
        try:
            from opencc import OpenCC  # type: ignore

            _OPENCC_INSTANCE = OpenCC("s2twp")
        except Exception:
            _OPENCC_INSTANCE = None
    if _OPENCC_INSTANCE is None:
        return text
    try:
        return _OPENCC_INSTANCE.convert(text)
    except Exception:
        return text


def normalize_taiwan_text(text: str, custom_vocabulary: list[str] | None = None) -> str:
    """將文字校正為台灣繁體習慣用法，並套用自訂專有名詞詞庫。"""
    if not text:
        return text

    result = _try_opencc_s2twp(text)

    for src, dst in sorted(TW_TERM_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if src in result:
            result = result.replace(src, dst)

    if custom_vocabulary:
        for term in custom_vocabulary:
            clean = term.strip()
            if not clean:
                continue
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._\-+]*", clean):
                pattern = re.compile(rf"\b{re.escape(clean)}\b", re.IGNORECASE)
                result = pattern.sub(clean, result)

    result = re.sub(r"\s{2,}", " ", result).strip()
    return result


def _strip_punct(text: str) -> str:
    return re.sub(r"[，。！？、,.!?\s「」『』（）()—\-…]+", "", text).lower()


def is_filler_text(text: str) -> bool:
    """判斷文字是否為純口語贅詞／猶豫語助詞（含複合贅詞如「嗯...那個」、「呃就是說」）。"""
    cleaned = _strip_punct(text)
    if not cleaned:
        return False
    if cleaned in TW_FILLER_TOKENS:
        return True
    # 移除所有已知贅詞片段後若無剩餘實義字，亦屬純贅詞
    remainder = cleaned
    for token in sorted(TW_FILLER_TOKENS, key=len, reverse=True):
        remainder = remainder.replace(token, "")
    return len(remainder) == 0


def _strip_interjections_and_punct(text: str) -> str:
    s = _strip_punct(text)
    for tok in _STRIP_INTERJECTION_TOKENS:
        s = s.replace(tok, "")
    return s


def _extract_ordinal_key(text: str) -> str | None:
    """抽取句首列點序號（如「第一」「2、」「首先」），用於避免列點被誤判成重講。"""
    s = re.sub(r"^[\s「『（(]+", "", text.strip())
    m = _ORDINAL_PREFIX_RE.match(s)
    if not m:
        return None
    for grp in m.groups():
        if grp:
            return grp
    return m.group(0)


def _char_bigrams(s: str) -> set[str]:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _retake_similarity(prev_text: str, next_text: str) -> tuple[bool, str]:
    """
    判斷 prev_text 是否為 next_text 的「講錯重講 NG 遍」。
    回傳: (is_ng_retake, human_readable_reason)
    """
    a = _strip_punct(prev_text)
    b = _strip_punct(next_text)
    if len(a) < 2 or len(b) < 3:
        return False, ""

    # 護欄：兩句皆為列點且序號不同（例如「第一個技巧…／第二個技巧…」、「首先…／其次…」）→ 絕非 NG 重講
    ord_a = _extract_ordinal_key(prev_text)
    ord_b = _extract_ordinal_key(next_text)
    if ord_a and ord_b and ord_a != ord_b:
        return False, ""

    common_prefix = 0
    for ca, cb in zip(a, b):
        if ca == cb:
            common_prefix += 1
        else:
            break

    # 1. 明顯半句中斷重講（前句以 ... / —— / 呃 / 啊 結尾，且開頭相同且後句更完整）
    has_abort_tail = bool(re.search(r"(\.\.\.|…|—|--|呃|啊)$", prev_text.strip()))
    if has_abort_tail and common_prefix >= 2 and len(b) >= len(a):
        return True, f"講到一半卡詞重講（保留後方完整句，前 {common_prefix} 字相同）"

    # 2. 開頭高度重複（至少 3 字相同、覆蓋前句 ≥ 60%，且後句長度 ≥ 前句 80%）
    #    避免「我覺得這個很好用」vs「我覺得那個不好用」（3/8 = 37.5% < 60%）誤判
    if common_prefix >= 3 and (common_prefix / len(a)) >= 0.60 and len(b) >= int(len(a) * 0.80):
        return True, f"偵測到重講同一句（開頭 {common_prefix} 字重複，保留最後一遍）"

    # 3. 整體序列相似度高（整句講完微調重講，且前 2 字以上相符）
    #    使用 0.78 門檻避免極短反義對句（如「我覺得這個很好用」vs「我覺得那個不好用」= 0.75）誤判
    seq_ratio = SequenceMatcher(None, a, b).ratio()
    if seq_ratio >= 0.78 and common_prefix >= 2:
        return True, f"偵測到整句重講（相似度 {int(seq_ratio * 100)}%，保留最後一遍）"

    # 4. 字詞 Bigram 覆蓋率（前句 ≥ 6 字且 ≥ 70% 內容被後句重講涵蓋）
    bg_a = _char_bigrams(a)
    bg_b = _char_bigrams(b)
    if bg_a and bg_b:
        containment = len(bg_a & bg_b) / len(bg_a)
        if len(a) >= 6 and containment >= 0.70 and len(b) >= len(a):
            return True, f"前句內容已由後句重講涵蓋（重疊率 {int(containment * 100)}%，保留最後一遍）"

    return False, ""


def _split_segment_at_char(
    seg: EditSegment,
    split_char_idx: int,
    auto_mark_cuts: bool,
    reason: str,
) -> tuple[EditSegment, EditSegment] | None:
    """將「口誤提示 + 正確重講」合併句依字元位置與詞級時間戳精準切分為 NG 段與保留段。"""
    text = seg.text
    # 吃掉提示語後方緊接的標點與空白
    while split_char_idx < len(text) and text[split_char_idx] in "，。！？、,.!? \t\n…—-":
        split_char_idx += 1

    part_a = text[:split_char_idx].strip()
    part_b = text[split_char_idx:].strip()
    if not part_a or not part_b:
        return None

    # 依詞級時間戳計算切點毫秒數；若無對齊詞或落於詞內則比例內插
    non_ws_target = len(re.sub(r"\s+", "", part_a))
    words_a: list[WordToken] = []
    words_b: list[WordToken] = []
    split_ms: int | None = None

    if seg.words:
        acc_chars = 0
        split_word_idx: int | None = None
        for idx, tok in enumerate(seg.words):
            tok_len = len(re.sub(r"\s+", "", tok.text))
            if acc_chars + tok_len >= non_ws_target:
                if acc_chars + tok_len == non_ws_target or idx == len(seg.words) - 1:
                    split_word_idx = idx + 1
                    split_ms = tok.end_ms
                else:
                    # 切點落在此 token 內部，按比例拆開時間
                    in_tok = max(1, non_ws_target - acc_chars)
                    ratio = in_tok / max(1, tok_len)
                    split_ms = tok.start_ms + int(round((tok.end_ms - tok.start_ms) * ratio))
                    # 拆成兩個子詞
                    left_t = tok.text[:in_tok]
                    right_t = tok.text[in_tok:]
                    words_a = [w.model_copy() for w in seg.words[:idx]]
                    if left_t.strip():
                        words_a.append(
                            WordToken(
                                id=f"{seg.id}_a_w{len(words_a)}",
                                text=left_t,
                                start_ms=tok.start_ms,
                                end_ms=max(tok.start_ms + 20, split_ms),
                                confidence=tok.confidence,
                            )
                        )
                    words_b = []
                    if right_t.strip():
                        words_b.append(
                            WordToken(
                                id=f"{seg.id}_b_w0",
                                text=right_t,
                                start_ms=split_ms,
                                end_ms=max(split_ms + 20, tok.end_ms),
                                confidence=tok.confidence,
                            )
                        )
                    words_b.extend(w.model_copy() for w in seg.words[idx + 1 :])
                    split_word_idx = -1
                break
            acc_chars += tok_len

        if split_word_idx is not None and split_word_idx >= 0:
            words_a = [w.model_copy() for w in seg.words[:split_word_idx]]
            words_b = [w.model_copy() for w in seg.words[split_word_idx:]]
            if words_b:
                split_ms = words_b[0].start_ms
            elif words_a:
                split_ms = words_a[-1].end_ms

    if split_ms is None or split_ms <= seg.start_ms or split_ms >= seg.end_ms:
        total_chars = max(1, len(re.sub(r"\s+", "", text)))
        ratio = max(0.08, min(0.92, non_ws_target / total_chars))
        split_ms = seg.start_ms + int(round((seg.end_ms - seg.start_ms) * ratio))

    split_ms = max(seg.start_ms + 40, min(seg.end_ms - 40, split_ms))
    if split_ms <= seg.start_ms or split_ms >= seg.end_ms:
        return None

    seg_a = EditSegment(
        id=f"{seg.id}_a",
        order=seg.order,
        start_ms=seg.start_ms,
        end_ms=split_ms,
        kind="ng_take",
        text=part_a,
        original_text=part_a,
        words=words_a,
        words_aligned=seg.words_aligned and bool(words_a),
        is_deleted=auto_mark_cuts,
        reason=reason,
    )
    seg_b = EditSegment(
        id=f"{seg.id}_b",
        order=seg.order + 1,
        start_ms=split_ms,
        end_ms=seg.end_ms,
        kind="speech",
        text=part_b,
        original_text=part_b,
        words=words_b,
        words_aligned=seg.words_aligned and bool(words_b),
        is_deleted=False,
        title_card=seg.title_card,
    )
    if not seg_a.words:
        seg_a.words = rebuild_word_tokens_for_text(seg_a)
        seg_a.words_aligned = False
    if not seg_b.words:
        seg_b.words = rebuild_word_tokens_for_text(seg_b)
        seg_b.words_aligned = False
    return seg_a, seg_b


def _mark_word_level_fillers(seg: EditSegment, auto_mark_cuts: bool) -> None:
    """標記句中詞級贅詞：必然贅詞直接標記；模糊語助詞僅在有真實對齊且停頓佐證或句首時才標記。"""
    words = seg.words
    for i, tok in enumerate(words):
        cleaned = _strip_punct(tok.text)
        if not cleaned:
            continue
        is_hard = cleaned in HARD_FILLER_TOKENS
        is_amb = cleaned in AMBIGUOUS_FILLER_TOKENS
        if is_hard:
            tok.is_filler = True
            if auto_mark_cuts:
                tok.is_deleted = True
        elif is_amb and seg.words_aligned:
            at_start = i == 0
            gap_before = (tok.start_ms - words[i - 1].end_ms) if i > 0 else 999
            gap_after = (words[i + 1].start_ms - tok.end_ms) if i + 1 < len(words) else 999
            if at_start or (gap_before >= 180 and gap_after >= 180):
                tok.is_filler = True
                if auto_mark_cuts:
                    tok.is_deleted = True


def _find_prev_speech(
    segments: list[EditSegment],
    before_idx: int,
    cur_start_ms: int,
    max_gap_ms: int = 8_000,
) -> EditSegment | None:
    """從 before_idx 往前找最近一句實質語音（跳過靜音與贅詞），且時間間隔不超過 max_gap_ms。"""
    for back in range(min(before_idx, len(segments)) - 1, -1, -1):
        cand = segments[back]
        if cand.kind in ("silence", "filler"):
            continue
        if cand.kind in ("speech", "highlight") and cand.text.strip():
            if cur_start_ms - cand.end_ms <= max_gap_ms:
                return cand
        break
    return None


def _classify_cue_segment(
    seg: EditSegment,
    prev_speech: EditSegment | None,
) -> tuple[str | None, int | None, bool, str]:
    """
    分析單一語音段是否含口誤重錄訊號。
    回傳: (mode, split_char_idx, should_backtrack, reason)
      mode: None | "whole_ng" | "split"
    """
    text = seg.text.strip()
    if not text:
        return None, None, False, ""

    # 1. 檢查強口誤提示（取最後一次出現，以處理「講錯了重來重來 + 正確句」）
    strong_matches = list(STRONG_CUE_RE.finditer(text))
    if strong_matches:
        m = strong_matches[-1]
        pre = text[: m.start()].strip()
        post = re.sub(r"^[，。！？、,.!?\s…—\-]+", "", text[m.end() :]).strip()
        pre_core = _strip_interjections_and_punct(pre)
        post_core = _strip_punct(post)

        # 護欄：若後方緊接「的時候／的話／功能…」代表在討論重講本身（如「你講錯重講的時候它會自動保留最後一遍」）
        if _META_CONTINUATION_RE.match(post):
            return None, None, False, ""

        # 純提示句或句尾口誤收尾（post 無實質內容）
        if len(post_core) <= 2:
            should_bt = len(pre_core) <= 2
            return "whole_ng", None, should_bt, "口誤重錄提示語（如：重來／講錯）"

        # 合併句：「[前句/感嘆詞] + 強口誤提示 + 正確重講句」→ 切分！
        should_bt = len(pre_core) <= 2
        return "split", m.end(), should_bt, "偵測到口誤重來，已自動切除前半並保留後方重講句"

    # 2. 檢查模糊口誤提示（「講錯了／說錯了／唸錯了」）
    amb_matches = list(AMBIGUOUS_CUE_RE.finditer(text))
    if amb_matches:
        m = amb_matches[-1]
        pre = text[: m.start()].strip()
        post = re.sub(r"^[，。！？、,.!?\s…—\-]+", "", text[m.end() :]).strip()
        pre_core = _strip_interjections_and_punct(pre)
        post_core = _strip_punct(post)

        if _META_CONTINUATION_RE.match(post):
            return None, None, False, ""

        # (a) 純口誤提示句（如「啊講錯了」）
        if len(pre_core) <= 2 and len(post_core) <= 2:
            return "whole_ng", None, True, "口誤重錄提示語（講錯了）"

        # (b) 句尾說「講錯了」（前段為講錯內容，後段為空）
        if len(post_core) <= 2 and len(pre_core) > 2:
            # 只有前文不是條件句（例如「如果講錯了」）才視為當場講錯
            if not re.search(r"(?:如果|要是|萬一|就算|即使|不小心)", pre):
                return "whole_ng", None, False, "句尾標示講錯重錄"

        # (c) 合併句：後方內容與前文或上一句構成重講相似 → 切分保留後半
        if len(post_core) >= 3:
            compare_src = pre if len(pre_core) >= 2 else (prev_speech.text if prev_speech else "")
            if compare_src:
                is_sim, _ = _retake_similarity(compare_src, post)
                if is_sim:
                    return "split", m.end(), len(pre_core) <= 2, "偵測到講錯後即時重講，保留後方正確句"

    # 3. 檢查弱口誤提示（僅限純提示句：扣除感嘆詞與所有弱提示詞後剩餘 ≤ 2 字）
    if WEAK_CUE_RE.search(text):
        stripped = WEAK_CUE_RE.sub("", text)
        rem = _strip_interjections_and_punct(stripped)
        if len(rem) <= 2:
            return "whole_ng", None, True, "口誤重錄提示語（如：不對／再一次）"

    return None, None, False, ""


def _normalize_words_taiwan(
    words: list[WordToken],
    custom_vocabulary: list[str] | None = None,
) -> list[WordToken]:
    """校正詞級 token 為台灣繁體慣用語，包含跨 token 切開的雙字詞（如 ['軟','件'] → ['軟','體']），同時保留精確毫秒時間戳。"""
    if not words:
        return words

    for tok in words:
        tok.text = normalize_taiwan_text(tok.text, custom_vocabulary)

    # 針對可能被拆成多顆 token 的對照詞（依長度由長到短）做跨 token 同步替換
    sorted_terms = sorted(TW_TERM_MAP.items(), key=lambda kv: len(kv[0]), reverse=True)
    result = list(words)
    for src, dst in sorted_terms:
        if len(src) < 2:
            continue
        while True:
            # 建立字元位置 -> (tok_idx, offset_in_tok) 映射
            joined_chars: list[str] = []
            char_map: list[int] = []
            for ti, tok in enumerate(result):
                for ch in tok.text:
                    joined_chars.append(ch)
                    char_map.append(ti)
            joined = "".join(joined_chars)
            pos = joined.find(src)
            if pos < 0:
                break
            t_start = char_map[pos]
            t_end = char_map[pos + len(src) - 1]
            span_tokens = result[t_start : t_end + 1]
            if len(src) == len(dst) and len(span_tokens) == len(src) and all(len(t.text) == 1 for t in span_tokens):
                for k, ch in enumerate(dst):
                    result[t_start + k].text = ch
            else:
                merged_text = "".join(t.text for t in span_tokens).replace(src, dst, 1)
                merged_tok = WordToken(
                    id=span_tokens[0].id,
                    text=merged_text,
                    start_ms=span_tokens[0].start_ms,
                    end_ms=span_tokens[-1].end_ms,
                    confidence=min(t.confidence for t in span_tokens),
                    is_filler=all(t.is_filler for t in span_tokens),
                    is_deleted=all(t.is_deleted for t in span_tokens),
                    is_emphasis=any(t.is_emphasis for t in span_tokens),
                )
                result = result[:t_start] + [merged_tok] + result[t_end + 1 :]
    return result


def refine_segments_taiwan(
    segments: list[EditSegment],
    custom_vocabulary: list[str] | None = None,
    auto_mark_cuts: bool = True,
) -> tuple[list[EditSegment], list[str]]:
    """
    對所有時間軸區段執行：
    1. 台灣繁體用語與專有名詞校正
    2. 詞級／句級贅詞偵測
    3. 高精度「講錯重講 (NG Take)」偵測（支援合併句切分、口誤回溯與多遍重講鏈，且防護列點／起手式／元語句誤判）
    4. 口播金句／開頭高光評分
    """
    notes: list[str] = []
    corrected_count = 0
    filler_count = 0
    ng_count = 0
    silence_count = 0

    # Phase A: 文字繁中校正、贅詞偵測、以及口誤提示處理（含合併句切分）
    processed: list[EditSegment] = []
    backtrack_targets: list[int] = []  # 記錄需要往回檢查前一句的 processed 索引

    for seg in segments:
        if seg.kind == "silence":
            silence_count += 1
            if auto_mark_cuts:
                seg.is_deleted = True
            processed.append(seg)
            continue

        # 降級模式佔位空字串片段：不做文字比對與 NG/贅詞判定，避免整部片被誤刪
        if not seg.text.strip():
            processed.append(seg)
            continue

        if not seg.original_text:
            seg.original_text = seg.text

        new_text = normalize_taiwan_text(seg.text, custom_vocabulary)
        if new_text != seg.text:
            corrected_count += 1
            seg.text = new_text

        seg.words = _normalize_words_taiwan(seg.words, custom_vocabulary)

        if is_filler_text(seg.text):
            seg.kind = "filler"
            seg.reason = "口語贅詞"
            filler_count += 1
            if auto_mark_cuts:
                seg.is_deleted = True
            processed.append(seg)
            continue

        prev_speech = _find_prev_speech(processed, len(processed), seg.start_ms) if processed else None
        cue_mode, split_idx, should_bt, cue_reason = _classify_cue_segment(seg, prev_speech)

        if cue_mode == "split" and split_idx is not None:
            split_res = _split_segment_at_char(seg, split_idx, auto_mark_cuts, cue_reason)
            if split_res is not None:
                seg_a, seg_b = split_res
                ng_count += 1
                a_idx = len(processed)
                processed.append(seg_a)
                if should_bt:
                    backtrack_targets.append(a_idx)
                _mark_word_level_fillers(seg_b, auto_mark_cuts)
                processed.append(seg_b)
                continue
            # 無法切分時退回不誤刪（避免整段正確句遺失）

        if cue_mode == "whole_ng":
            seg.kind = "ng_take"
            seg.reason = cue_reason
            ng_count += 1
            if auto_mark_cuts:
                seg.is_deleted = True
            cue_idx = len(processed)
            processed.append(seg)
            if should_bt:
                backtrack_targets.append(cue_idx)
            continue

        _mark_word_level_fillers(seg, auto_mark_cuts)
        processed.append(seg)

    # 重編 order
    for i, s in enumerate(processed):
        s.order = i

    # Phase B: 回溯處理（僅在純口誤提示／提示前無實質內容，且前一句相隔 ≤ 8 秒時才標記前一句為 NG）
    for cue_idx in backtrack_targets:
        prev_speech = _find_prev_speech(
            processed, cue_idx, processed[cue_idx].start_ms, max_gap_ms=8_000
        )
        if prev_speech and prev_speech.kind != "ng_take":
            prev_speech.kind = "ng_take"
            prev_speech.reason = "口誤重錄前一句（後方說了重來／講錯，已自動移除）"
            ng_count += 1
            if auto_mark_cuts:
                prev_speech.is_deleted = True

    # Phase C: 連續重講鏈偵測（跨過中間靜音與贅詞，支援 2~5 遍連講只留最後一遍，間隔 ≤ 20 秒）
    candidate_indices = [
        idx
        for idx, s in enumerate(processed)
        if s.kind in ("speech", "highlight") and s.text.strip()
    ]
    for pos, idx in enumerate(candidate_indices):
        curr_seg = processed[idx]
        if curr_seg.kind == "ng_take":
            continue
        for lookahead in range(pos + 1, min(len(candidate_indices), pos + 3)):
            next_seg = processed[candidate_indices[lookahead]]
            if next_seg.start_ms - curr_seg.end_ms > 20_000:
                break
            is_ng, reason = _retake_similarity(curr_seg.text, next_seg.text)
            if is_ng:
                curr_seg.kind = "ng_take"
                curr_seg.reason = reason
                ng_count += 1
                if auto_mark_cuts:
                    curr_seg.is_deleted = True
                break

    # Phase D: 基礎高光分數（開頭鉤子、數字/秘訣/關鍵字加權）
    hook_keywords = ("三個", "重點", "秘密", "千萬不要", "一定要", "關鍵", "其實", "教你", "超好用", "推薦", "免費")
    active_speech = [
        s for s in processed if s.kind in ("speech", "highlight") and not s.is_deleted and s.text.strip()
    ]
    for idx, seg in enumerate(active_speech):
        score = 0.55
        if idx == 0:
            score += 0.25
        if any(k in seg.text for k in hook_keywords):
            score += 0.20
        if "！" in seg.text or "？" in seg.text:
            score += 0.08
        seg.highlight_score = round(min(0.99, score), 2)
        if seg.highlight_score >= 0.8:
            seg.kind = "highlight"

    if corrected_count:
        notes.append(f"台灣繁中校對完成：修正 {corrected_count} 處慣用語或專有名詞")
    if silence_count:
        notes.append(f"偵測到 {silence_count} 段空白氣口")
    if filler_count:
        notes.append(f"標記 {filler_count} 處口語贅詞")
    if ng_count:
        notes.append(f"精準揪出 {ng_count} 段「講錯重講 NG 片段」，自動只保留最後最順的版本")

    return processed, notes


def rebuild_word_tokens_for_text(seg: EditSegment) -> list[WordToken]:
    """當使用手動編輯或輕量模式缺少詞級對齊時，按字元長度均勻內插詞級時間戳（僅標記必然贅詞）。"""
    text = seg.text.strip()
    if not text:
        return []
    duration = max(1, seg.end_ms - seg.start_ms)
    pieces = re.findall(r"[A-Za-z0-9_.\-+]+|[\u4e00-\u9fff]|[^\s]", text)
    if not pieces:
        return []
    total_weight = sum(max(1, len(p)) for p in pieces)
    tokens: list[WordToken] = []
    cursor = seg.start_ms
    for i, piece in enumerate(pieces):
        weight = max(1, len(piece))
        span = int(duration * (weight / total_weight))
        end = seg.end_ms if i == len(pieces) - 1 else min(seg.end_ms, cursor + max(30, span))
        cleaned = _strip_punct(piece)
        tokens.append(
            WordToken(
                id=f"{seg.id}_w{i}",
                text=piece,
                start_ms=cursor,
                end_ms=max(cursor + 20, end),
                is_filler=(cleaned in HARD_FILLER_TOKENS),
            )
        )
        cursor = end
    return tokens
