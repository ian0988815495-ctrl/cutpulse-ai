import { useState } from 'react';
import { Check, Pencil, Play, RotateCcw, Scissors, Sparkles, Trash2 } from 'lucide-react';
import type { EditSegment, ProjectState } from '../types/edl';

interface TranscriptEditorProps {
  project: ProjectState;
  currentTimeMs: number;
  busy: boolean;
  onSeek: (ms: number) => void;
  onSaveSegments: (segments: EditSegment[], label: string) => Promise<void>;
  onSmartCut: (opts: {
    remove_silence?: boolean;
    remove_fillers?: boolean;
    remove_ng_takes?: boolean;
    restore_all?: boolean;
  }) => Promise<void>;
  onReanalyze: () => Promise<void>;
}

function fmtSec(ms: number): string {
  return `${(ms / 1000).toFixed(2)}s`;
}

export function TranscriptEditor({
  project,
  currentTimeMs,
  busy,
  onSeek,
  onSaveSegments,
  onSmartCut,
  onReanalyze,
}: TranscriptEditorProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState('');
  const [draftCard, setDraftCard] = useState('');

  const ordered = [...project.segments].sort((a, b) => a.order - b.order);
  const totalMs = project.media?.duration_ms || 1;
  const keptMs = ordered
    .filter((s) => !s.is_deleted)
    .reduce((acc, s) => acc + Math.max(0, s.end_ms - s.start_ms), 0);
  const savedPct = Math.max(0, Math.round((1 - keptMs / totalMs) * 100));

  const ngCount = ordered.filter((s) => s.kind === 'ng_take').length;
  const silCount = ordered.filter((s) => s.kind === 'silence').length;

  const toggleDelete = async (segId: string) => {
    const updated = ordered.map((s) =>
      s.id === segId ? { ...s, is_deleted: !s.is_deleted } : s,
    );
    await onSaveSegments(updated, '切換片段保留狀態');
  };

  const startEdit = (seg: EditSegment) => {
    setEditingId(seg.id);
    setDraftText(seg.text);
    setDraftCard(seg.title_card || '');
  };

  const commitEdit = async (segId: string) => {
    const updated = ordered.map((s) =>
      s.id === segId
        ? {
            ...s,
            text: draftText.trim(),
            title_card: draftCard.trim() || null,
            words: [],
            words_aligned: false,
          }
        : s,
    );
    setEditingId(null);
    await onSaveSegments(updated, '修改繁中字幕文字');
  };

  return (
    <section className="panel-surface" aria-label="逐字稿文字剪輯">
      <div className="stats-strip">
        <div className="stats-numbers">
          原片 {(totalMs / 1000).toFixed(1)}s → 剪後 {(keptMs / 1000).toFixed(1)}s
        </div>
        <div className="stats-saved">精簡 {savedPct}% · NG {ngCount} 段 · 氣口 {silCount} 段</div>
      </div>

      {project.ai_notes.length > 0 && (
        <div className="notes-box">
          {project.ai_notes.map((n, i) => (
            <div key={i}>• {n}</div>
          ))}
        </div>
      )}

      <div className="quick-actions-bar">
        <button
          id="btn-smart-clean-all"
          className="pill-btn primary"
          disabled={busy || ordered.length === 0}
          onClick={() =>
            onSmartCut({ remove_silence: true, remove_fillers: true, remove_ng_takes: true })
          }
        >
          <Scissors size={14} /> 一鍵清氣口＋NG 重講
        </button>
        <button
          id="btn-smart-clean-ng"
          className="pill-btn danger-soft"
          disabled={busy || ordered.length === 0}
          onClick={() =>
            onSmartCut({ remove_silence: false, remove_fillers: true, remove_ng_takes: true })
          }
        >
          只清講錯重講
        </button>
        <button
          id="btn-restore-all"
          className="pill-btn"
          disabled={busy || ordered.length === 0}
          onClick={() => onSmartCut({ restore_all: true })}
        >
          <RotateCcw size={13} /> 全部還原
        </button>
        <button
          id="btn-reanalyze"
          className="pill-btn"
          disabled={busy || !project.media}
          onClick={onReanalyze}
        >
          <Sparkles size={13} /> 重新分析
        </button>
      </div>

      {ordered.length === 0 ? (
        <div style={{ textAlign: 'center', padding: '28px 12px', color: 'var(--text-secondary)', fontSize: 13 }}>
          影片已準備好，點上方「重新分析」即可自動偵測繁中逐字稿、氣口與 NG 重講片段。
        </div>
      ) : (
        <div className="segment-list">
          {ordered.map((seg) => {
            const isPlaying = currentTimeMs >= seg.start_ms && currentTimeMs <= seg.end_ms;
            const isEditing = editingId === seg.id;

            return (
              <article
                key={seg.id}
                className={`segment-card ${seg.is_deleted ? 'is-deleted' : ''} ${
                  isPlaying ? 'is-playing' : ''
                }`}
              >
                <div className="segment-top">
                  <div className="segment-meta">
                    <span className="seg-time">
                      {fmtSec(seg.start_ms)} – {fmtSec(seg.end_ms)}
                    </span>
                    {seg.kind === 'ng_take' && (
                      <span className="seg-badge ng">NG 重講</span>
                    )}
                    {seg.kind === 'silence' && (
                      <span className="seg-badge silence">氣口停頓</span>
                    )}
                    {seg.kind === 'filler' && (
                      <span className="seg-badge filler">口語贅詞</span>
                    )}
                    {seg.kind === 'highlight' && !seg.is_deleted && (
                      <span className="seg-badge highlight">高光金句</span>
                    )}
                    {seg.title_card && (
                      <span className="seg-badge card-tag">字卡：{seg.title_card}</span>
                    )}
                  </div>

                  <div className="segment-actions">
                    <button
                      className="mini-action-btn"
                      onClick={() => onSeek(seg.start_ms)}
                      title="跳至此段播放"
                    >
                      <Play size={11} />
                    </button>
                    {seg.kind !== 'silence' && !isEditing && (
                      <button
                        className="mini-action-btn"
                        onClick={() => startEdit(seg)}
                        title="修改文字或標題字卡"
                      >
                        <Pencil size={11} />
                      </button>
                    )}
                    <button
                      className={`mini-action-btn ${seg.is_deleted ? 'restore' : ''}`}
                      disabled={busy}
                      onClick={() => toggleDelete(seg.id)}
                    >
                      {seg.is_deleted ? (
                        <>
                          <RotateCcw size={11} /> 還原
                        </>
                      ) : (
                        <>
                          <Trash2 size={11} /> 刪除
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {isEditing ? (
                  <div className="inline-edit-wrap">
                    <textarea
                      className="studio-textarea"
                      rows={2}
                      value={draftText}
                      onChange={(e) => setDraftText(e.target.value)}
                      placeholder="輸入校正後的台灣繁體字幕..."
                    />
                    <input
                      className="studio-input"
                      value={draftCard}
                      onChange={(e) => setDraftCard(e.target.value)}
                      placeholder="選填：上方重點標題字卡（例如：3 個必學技巧）"
                    />
                    <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
                      <button className="pill-btn" onClick={() => setEditingId(null)}>
                        取消
                      </button>
                      <button className="pill-btn primary" onClick={() => commitEdit(seg.id)}>
                        <Check size={14} /> 儲存文字
                      </button>
                    </div>
                  </div>
                ) : (
                  <div
                    className="segment-text"
                    onClick={() => onSeek(seg.start_ms)}
                    title="點擊跳轉到此句畫面"
                  >
                    {seg.text.trim() ? (
                      seg.text
                    ) : (
                      <span style={{ color: 'var(--text-muted)', fontStyle: 'italic' }}>
                        （尚未辨識文字，點右上角鉛筆可手動輸入繁中字幕）
                      </span>
                    )}
                  </div>
                )}

                {seg.reason && <div className="segment-reason">AI 判斷：{seg.reason}</div>}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
