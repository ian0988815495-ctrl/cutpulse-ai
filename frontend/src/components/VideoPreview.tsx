import { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, Scissors } from 'lucide-react';
import { api } from '../api/client';
import type { EditSegment, ProjectState } from '../types/edl';

interface VideoPreviewProps {
  project: ProjectState;
  currentTimeMs: number;
  seekTargetMs: number | null;
  onTimeUpdateMs: (ms: number) => void;
  onSeekConsumed: () => void;
}

interface SkipRange {
  start: number;
  end: number;
}

function fmtTime(ms: number): string {
  const s = Math.max(0, ms / 1000);
  const mins = Math.floor(s / 60);
  const secs = (s % 60).toFixed(1).padStart(4, '0');
  return `${mins}:${secs}`;
}

export function VideoPreview({
  project,
  currentTimeMs,
  seekTargetMs,
  onTimeUpdateMs,
  onSeekConsumed,
}: VideoPreviewProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [skipDeleted, setSkipDeleted] = useState(true);

  const orderedSegments = useMemo(
    () => [...project.segments].sort((a, b) => a.order - b.order),
    [project.segments],
  );

  // 建立合併後的「跳過區間」：包含所有已刪除段落，以及已刪除的真實對齊詞 (≥80ms)
  const skipRanges: SkipRange[] = useMemo(() => {
    const raw: SkipRange[] = [];
    for (const seg of orderedSegments) {
      if (seg.end_ms <= seg.start_ms) continue;
      if (seg.is_deleted) {
        raw.push({ start: seg.start_ms, end: seg.end_ms });
      } else if (seg.words_aligned && seg.words.length > 0) {
        for (const w of seg.words) {
          if (w.is_deleted && w.end_ms - w.start_ms >= 80) {
            raw.push({
              start: Math.max(seg.start_ms, w.start_ms),
              end: Math.min(seg.end_ms, w.end_ms),
            });
          }
        }
      }
    }
    raw.sort((a, b) => a.start - b.start);
    const merged: SkipRange[] = [];
    for (const r of raw) {
      const last = merged[merged.length - 1];
      if (last && r.start <= last.end + 30) {
        last.end = Math.max(last.end, r.end);
      } else {
        merged.push({ ...r });
      }
    }
    return merged;
  }, [orderedSegments]);

  const keptDurationMs = useMemo(() => {
    const total = project.media?.duration_ms || 0;
    if (total <= 0) return 0;
    const skipped = skipRanges.reduce((acc, r) => acc + Math.max(0, r.end - r.start), 0);
    return Math.max(0, total - skipped);
  }, [project.media?.duration_ms, skipRanges]);

  const activeSegment: EditSegment | undefined = useMemo(
    () =>
      orderedSegments.find(
        (s) => currentTimeMs >= s.start_ms && currentTimeMs <= s.end_ms,
      ),
    [orderedSegments, currentTimeMs],
  );

  useEffect(() => {
    if (seekTargetMs !== null && videoRef.current) {
      videoRef.current.currentTime = seekTargetMs / 1000;
      onTimeUpdateMs(seekTargetMs);
      onSeekConsumed();
    }
  }, [seekTargetMs, onSeekConsumed, onTimeUpdateMs]);

  // 使用 requestAnimationFrame 達成 60fps 精準跳段（解決 iOS Safari timeupdate 僅 ~4Hz 造成的延遲）
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let lastEmit = 0;
    const durationMs = project.media?.duration_ms || 0;

    const tick = (now: number) => {
      const vid = videoRef.current;
      if (!vid || vid.paused) return;

      const ms = Math.round(vid.currentTime * 1000);
      if (skipDeleted && skipRanges.length > 0) {
        const hit = skipRanges.find((r) => ms >= r.start - 25 && ms < r.end - 25);
        if (hit) {
          if (durationMs > 0 && hit.end >= durationMs - 60) {
            vid.pause();
            setIsPlaying(false);
            onTimeUpdateMs(hit.end);
            return;
          }
          vid.currentTime = hit.end / 1000;
          onTimeUpdateMs(hit.end);
          lastEmit = now;
          rafId = window.requestAnimationFrame(tick);
          return;
        }
      }

      if (now - lastEmit >= 45) {
        onTimeUpdateMs(ms);
        lastEmit = now;
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, skipDeleted, skipRanges, project.media?.duration_ms, onTimeUpdateMs]);

  const handleTimeUpdate = () => {
    const vid = videoRef.current;
    if (!vid || isPlaying) return;
    onTimeUpdateMs(Math.round(vid.currentTime * 1000));
  };

  const togglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      if (skipDeleted && skipRanges.length > 0) {
        const curMs = Math.round(vid.currentTime * 1000);
        const inside = skipRanges.find((r) => curMs >= r.start && curMs < r.end);
        if (inside) {
          const durationMs = project.media?.duration_ms || 0;
          if (durationMs > 0 && inside.end >= durationMs - 60) {
            vid.currentTime = 0;
          } else {
            vid.currentTime = inside.end / 1000;
          }
        }
      }
      void vid.play();
      setIsPlaying(true);
    } else {
      vid.pause();
      setIsPlaying(false);
    }
  };

  const ratioClass =
    project.export_settings.aspect_ratio === '16:9'
      ? 'ratio-16-9'
      : project.export_settings.aspect_ratio === '1:1'
        ? 'ratio-1-1'
        : 'ratio-9-16';

  const tpl = project.export_settings.subtitle_template;
  const showSubtitle =
    project.export_settings.subtitle_enabled &&
    activeSegment &&
    !activeSegment.is_deleted &&
    activeSegment.kind !== 'silence' &&
    activeSegment.text.trim().length > 0;

  return (
    <div className="preview-card">
      <div className={`video-stage ${ratioClass}`}>
        {project.media ? (
          <video
            ref={videoRef}
            src={api.mediaStreamUrl(project.id, project.media.has_preview_proxy)}
            playsInline
            preload="metadata"
            onTimeUpdate={handleTimeUpdate}
            onEnded={() => setIsPlaying(false)}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onClick={togglePlay}
          />
        ) : (
          <div style={{ padding: 24, color: 'var(--text-muted)', fontSize: 13 }}>
            尚未匯入原始影片
          </div>
        )}

        {showSubtitle && activeSegment.title_card && (
          <div className="live-title-card">{activeSegment.title_card}</div>
        )}

        {showSubtitle && (
          <div className={`live-subtitle-overlay tpl-${tpl}`}>
            {tpl === 'shorts_pop' && activeSegment.words.length > 0 ? (
              activeSegment.words
                .filter((w) => !w.is_deleted)
                .map((w) => {
                  const isActive = currentTimeMs >= w.start_ms && currentTimeMs <= w.end_ms + 60;
                  return (
                    <span key={w.id} className={isActive ? 'word-active' : undefined}>
                      {w.text}
                    </span>
                  );
                })
            ) : (
              <span>{activeSegment.text}</span>
            )}
          </div>
        )}
      </div>

      <div className="preview-transport">
        <div className="transport-left">
          <button
            id="btn-play-toggle"
            className="play-circle-btn"
            onClick={togglePlay}
            disabled={!project.media}
            aria-label={isPlaying ? '暫停預覽' : '播放預覽'}
          >
            {isPlaying ? <Pause size={18} /> : <Play size={18} style={{ marginLeft: 2 }} />}
          </button>
          <div>
            <div className="timecode-readout">
              {fmtTime(currentTimeMs)} / {fmtTime(project.media?.duration_ms || 0)}
            </div>
            <div className="timecode-sub">
              剪輯後片長：{fmtTime(keptDurationMs)} · {project.export_settings.aspect_ratio}
              {project.media?.is_hdr ? ' · HDR→SDR' : ''}
            </div>
          </div>
        </div>

        <button
          id="btn-skip-deleted-toggle"
          className={`skip-toggle ${skipDeleted ? 'active' : ''}`}
          onClick={() => setSkipDeleted((v) => !v)}
          title="開啟後播放時自動跳過已刪除的氣口、贅詞與 NG 片段"
        >
          <Scissors size={12} style={{ verticalAlign: -2, marginRight: 4 }} />
          {skipDeleted ? '即時跳過刪段' : '播完整原片'}
        </button>
      </div>
    </div>
  );
}
