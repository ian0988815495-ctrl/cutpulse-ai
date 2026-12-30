import { useState } from 'react';
import { Music2, RotateCcw, Trash2 } from 'lucide-react';
import type { EditSegment, ProjectState } from '../types/edl';

interface TimelineViewProps {
  project: ProjectState;
  currentTimeMs: number;
  busy: boolean;
  onSeek: (ms: number) => void;
  onSaveSegments: (segments: EditSegment[], label: string) => Promise<void>;
}

export function TimelineView({
  project,
  currentTimeMs,
  busy,
  onSeek,
  onSaveSegments,
}: TimelineViewProps) {
  const ordered = [...project.segments].sort((a, b) => a.order - b.order);
  const [selectedId, setSelectedId] = useState<string | null>(ordered[0]?.id || null);

  const selected = ordered.find((s) => s.id === selectedId) || ordered[0] || null;
  const totalMs = Math.max(1, project.media?.duration_ms || 1);

  const nudgeBound = async (segId: string, edge: 'start_ms' | 'end_ms', deltaMs: number) => {
    const updated = ordered.map((s) => {
      if (s.id !== segId) return s;
      if (edge === 'start_ms') {
        const nextStart = Math.max(0, Math.min(s.end_ms - 120, s.start_ms + deltaMs));
        return { ...s, start_ms: nextStart };
      }
      const nextEnd = Math.min(totalMs, Math.max(s.start_ms + 120, s.end_ms + deltaMs));
      return { ...s, end_ms: nextEnd };
    });
    await onSaveSegments(updated, '微調剪點時間');
  };

  const toggleDelete = async (segId: string) => {
    const updated = ordered.map((s) =>
      s.id === segId ? { ...s, is_deleted: !s.is_deleted } : s,
    );
    await onSaveSegments(updated, '時間軸切換保留狀態');
  };

  return (
    <section className="panel-surface" aria-label="可視化時間軸微調">
      <div className="timeline-track-box">
        <div className="track-label-row">
          <span>影片主軌（點選區塊微調 0.1 秒剪點）</span>
          <span style={{ fontFamily: 'var(--font-mono)' }}>
            游標 {(currentTimeMs / 1000).toFixed(2)}s
          </span>
        </div>

        <div className="timeline-bar">
          {ordered.map((seg) => {
            const dur = Math.max(150, seg.end_ms - seg.start_ms);
            const widthPct = Math.max(7, (dur / totalMs) * 100);
            const isSelected = selected?.id === seg.id;

            return (
              <button
                key={seg.id}
                className={`tl-clip ${seg.kind} ${seg.is_deleted ? 'deleted' : ''} ${
                  isSelected ? 'selected' : ''
                }`}
                style={{ flex: `0 0 ${widthPct}%` }}
                onClick={() => {
                  setSelectedId(seg.id);
                  onSeek(seg.start_ms);
                }}
              >
                <span className="tl-clip-text">
                  {seg.kind === 'silence' ? '氣口' : seg.text.trim() || '人聲片段'}
                </span>
                <span className="tl-clip-dur">{(dur / 1000).toFixed(1)}s</span>
              </button>
            );
          })}
        </div>

        <div className="music-track-bar">
          <Music2 size={14} />
          {project.music ? (
            <span>
              配樂軌：{project.music.filename}
              {project.music.bpm ? ` · 約 ${Math.round(project.music.bpm)} BPM` : ''} ·{' '}
              {project.music.ducking_enabled
                ? `人聲閃避 ${project.music.ducking_db} dB`
                : '固定音量'}
            </span>
          ) : (
            <span style={{ color: 'var(--text-muted)' }}>
              尚未匯入背景音樂（可於「風格匯出」頁籤加入本機音樂）
            </span>
          )}
        </div>
      </div>

      {selected && (
        <div className="nudge-inspector">
          <div className="nudge-row">
            <strong style={{ fontSize: 13 }}>選中片段微調</strong>
            <button
              className={`pill-btn ${selected.is_deleted ? 'kept-soft' : 'danger-soft'}`}
              disabled={busy}
              onClick={() => toggleDelete(selected.id)}
            >
              {selected.is_deleted ? (
                <>
                  <RotateCcw size={13} /> 還原保留
                </>
              ) : (
                <>
                  <Trash2 size={13} /> 刪除此段
                </>
              )}
            </button>
          </div>

          <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            {selected.text.trim() || '（尚未辨識文字，可於逐字稿頁籤手動輸入字幕）'}
          </div>

          <div className="nudge-row">
            <span>入點（開頭）：{(selected.start_ms / 1000).toFixed(2)}s</span>
            <div className="nudge-btns">
              <button
                className="pill-btn"
                disabled={busy}
                onClick={() => nudgeBound(selected.id, 'start_ms', -100)}
              >
                -0.1s
              </button>
              <button
                className="pill-btn"
                disabled={busy}
                onClick={() => nudgeBound(selected.id, 'start_ms', 100)}
              >
                +0.1s
              </button>
            </div>
          </div>

          <div className="nudge-row">
            <span>出點（結尾）：{(selected.end_ms / 1000).toFixed(2)}s</span>
            <div className="nudge-btns">
              <button
                className="pill-btn"
                disabled={busy}
                onClick={() => nudgeBound(selected.id, 'end_ms', -100)}
              >
                -0.1s
              </button>
              <button
                className="pill-btn"
                disabled={busy}
                onClick={() => nudgeBound(selected.id, 'end_ms', 100)}
              >
                +0.1s
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
