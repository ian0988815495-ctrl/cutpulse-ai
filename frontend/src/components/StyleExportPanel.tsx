import { useEffect, useRef, useState } from 'react';
import { Download, Film, Music, Sparkles, Upload } from 'lucide-react';
import { api } from '../api/client';
import type {
  AspectRatio,
  ExportSettings,
  MusicTrack,
  ProjectState,
  SubtitleTemplateId,
  TransitionType,
} from '../types/edl';

interface StyleExportPanelProps {
  project: ProjectState;
  busy: boolean;
  exporting: boolean;
  onUpdateExport: (settings: ExportSettings) => Promise<void>;
  onUploadMusic: (file: File) => Promise<void>;
  onUpdateMusic: (track: MusicTrack) => Promise<void>;
  onExportVideo: () => Promise<void>;
}

const TEMPLATES: { id: SubtitleTemplateId; name: string; desc: string }[] = [
  { id: 'shorts_pop', name: '短影音高亮', desc: '粗體白字黑邊＋逐詞琥珀高亮' },
  { id: 'vlog_minimal', name: '極簡 Vlog', desc: '質感炭黑底框＋優雅寬字距' },
  { id: 'talk_card', name: '口播字卡', desc: '清晰底線字幕＋醒目上方字卡' },
];

const RATIOS: { id: AspectRatio; label: string }[] = [
  { id: '9:16', label: '9:16 直式短影音' },
  { id: '16:9', label: '16:9 YouTube 橫式' },
  { id: '1:1', label: '1:1 方形' },
];

export function StyleExportPanel({
  project,
  busy,
  exporting,
  onUpdateExport,
  onUploadMusic,
  onUpdateMusic,
  onExportVideo,
}: StyleExportPanelProps) {
  const musicInputRef = useRef<HTMLInputElement | null>(null);
  const s = project.export_settings;

  // 本地拖曳暫存狀態：放開滑桿時才送出 PATCH，避免拖曳過程洗版 Undo 紀錄與 API 請求
  const [breathDraft, setBreathDraft] = useState(s.keep_breath_padding_ms);
  const [volDraft, setVolDraft] = useState(project.music?.volume_db ?? -12);
  const [duckDraft, setDuckDraft] = useState(project.music?.ducking_db ?? -14);

  useEffect(() => {
    setBreathDraft(s.keep_breath_padding_ms);
  }, [s.keep_breath_padding_ms]);

  useEffect(() => {
    if (project.music) {
      setVolDraft(project.music.volume_db);
      setDuckDraft(project.music.ducking_db);
    }
  }, [project.music]);

  const patch = (partial: Partial<ExportSettings>) =>
    void onUpdateExport({ ...s, ...partial });

  const commitBreath = () => {
    if (breathDraft !== s.keep_breath_padding_ms) {
      patch({ keep_breath_padding_ms: breathDraft });
    }
  };

  const commitMusicVol = () => {
    if (project.music && volDraft !== project.music.volume_db) {
      void onUpdateMusic({ ...project.music, volume_db: volDraft });
    }
  };

  const commitMusicDuck = () => {
    if (project.music && duckDraft !== project.music.ducking_db) {
      void onUpdateMusic({ ...project.music, ducking_db: duckDraft });
    }
  };

  return (
    <section className="panel-surface" aria-label="字幕模板、配樂與匯出設定">
      <div className="field-group">
        <div className="field-label">
          <span>台灣繁中字幕模板</span>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={s.subtitle_enabled}
              onChange={(e) => patch({ subtitle_enabled: e.target.checked })}
            />
            燒錄字幕
          </label>
        </div>

        <div className="template-grid">
          {TEMPLATES.map((t) => (
            <button
              key={t.id}
              className={`choice-card ${s.subtitle_template === t.id ? 'active' : ''}`}
              onClick={() => patch({ subtitle_template: t.id })}
            >
              <div className="choice-title">{t.name}</div>
              <div className="choice-desc">{t.desc}</div>
            </button>
          ))}
        </div>
      </div>

      <div className="field-group">
        <div className="field-label">
          <span>輸出畫幅與畫質</span>
          <div style={{ display: 'flex', gap: 6 }}>
            {(['720p', '1080p'] as const).map((res) => (
              <button
                key={res}
                className={`mini-action-btn ${s.resolution === res ? 'restore' : ''}`}
                onClick={() => patch({ resolution: res })}
              >
                {res}
              </button>
            ))}
          </div>
        </div>
        <div className="ratio-row">
          {RATIOS.map((r) => (
            <button
              key={r.id}
              className={`choice-card ${s.aspect_ratio === r.id ? 'active' : ''}`}
              onClick={() => patch({ aspect_ratio: r.id })}
            >
              <div className="choice-title">{r.label}</div>
            </button>
          ))}
        </div>
      </div>

      <div className="engine-grid">
        <div className="field-group">
          <label className="field-label" htmlFor="select-transition">
            <span>切點轉場風格</span>
          </label>
          <select
            id="select-transition"
            className="studio-select"
            value={s.transition === 'fade' ? 'fade' : 'none'}
            onChange={(e) => patch({ transition: e.target.value as TransitionType })}
          >
            <option value="none">俐落硬切（口播／短影音推薦）</option>
            <option value="fade">柔滑微淡入淡出（Vlog 質感）</option>
          </select>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="range-breath">
            <span>自然呼吸餘韻留白</span>
            <span style={{ fontFamily: 'var(--font-mono)' }}>{breathDraft}ms</span>
          </label>
          <input
            id="range-breath"
            type="range"
            min={0}
            max={300}
            step={20}
            value={breathDraft}
            onChange={(e) => setBreathDraft(Number(e.target.value))}
            onPointerUp={commitBreath}
            onKeyUp={commitBreath}
            onBlur={commitBreath}
          />
        </div>
      </div>

      <div className="section-divider" />

      <div className="field-group">
        <div className="field-label">
          <span>
            <Music size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
            匯入自備背景音樂（支援 MP3 / WAV / M4A）
          </span>
          <button
            className="mini-action-btn"
            disabled={busy}
            onClick={() => musicInputRef.current?.click()}
          >
            <Upload size={12} /> 選擇音樂檔
          </button>
          <input
            ref={musicInputRef}
            type="file"
            accept="audio/*,.mp3,.wav,.m4a"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void onUploadMusic(f);
              e.target.value = '';
            }}
          />
        </div>

        {project.music ? (
          <div className="nudge-inspector">
            <div className="nudge-row">
              <strong>{project.music.filename}</strong>
              <span className="seg-badge highlight">
                {project.music.bpm ? `約 ${Math.round(project.music.bpm)} BPM` : '已載入音軌'}
              </span>
            </div>
            <div className="nudge-row">
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={project.music.ducking_enabled}
                  onChange={(e) =>
                    void onUpdateMusic({
                      ...project.music!,
                      ducking_enabled: e.target.checked,
                    })
                  }
                />
                說話時自動壓低音樂（Audio Ducking）
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={project.music.enabled}
                  onChange={(e) =>
                    void onUpdateMusic({ ...project.music!, enabled: e.target.checked })
                  }
                />
                啟用
              </label>
            </div>
            <div className="field-group">
              <div className="field-label">
                <span>音樂基礎音量</span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{volDraft} dB</span>
              </div>
              <input
                type="range"
                min={-28}
                max={-4}
                step={1}
                value={volDraft}
                onChange={(e) => setVolDraft(Number(e.target.value))}
                onPointerUp={commitMusicVol}
                onKeyUp={commitMusicVol}
                onBlur={commitMusicVol}
              />
            </div>
            {project.music.ducking_enabled && (
              <div className="field-group">
                <div className="field-label">
                  <span>說話時自動閃避降幅</span>
                  <span style={{ fontFamily: 'var(--font-mono)' }}>{duckDraft} dB</span>
                </div>
                <input
                  id="range-ducking-db"
                  type="range"
                  min={-24}
                  max={-4}
                  step={1}
                  value={duckDraft}
                  onChange={(e) => setDuckDraft(Number(e.target.value))}
                  onPointerUp={commitMusicDuck}
                  onKeyUp={commitMusicDuck}
                  onBlur={commitMusicDuck}
                />
              </div>
            )}
          </div>
        ) : (
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            尚未加入配樂。點右上角「選擇音樂檔」匯入你的免版權音樂，系統會自動偵測 BPM 並在講話時精準壓低背景音。
          </div>
        )}
      </div>

      <div className="section-divider" />

      <button
        id="btn-render-export"
        className="launcher-big-btn primary"
        disabled={exporting || busy || !project.media}
        onClick={() => void onExportVideo()}
      >
        {exporting ? (
          <>
            <Sparkles size={16} /> FFmpeg 精準剪輯與燒錄繁中字幕中...
          </>
        ) : (
          <>
            <Film size={16} /> 一鍵精準渲染 MP4 成片
          </>
        )}
      </button>

      {project.exports.length > 0 && (
        <div className="field-group">
          <div className="field-label">
            <span>已完成匯出（點擊直接下載存回 iPhone 相簿）</span>
          </div>
          {project.exports.map((exp) => (
            <div key={exp.export_id} className="export-item">
              <div>
                <div style={{ fontSize: 13, fontWeight: 600 }}>
                  {exp.aspect_ratio} · {(exp.duration_ms / 1000).toFixed(1)} 秒
                </div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                  {(exp.size_bytes / (1024 * 1024)).toFixed(2)} MB · {exp.filename}
                </div>
              </div>
              <a
                className="export-link"
                href={api.exportDownloadUrl(project.id, exp.filename)}
                download={exp.filename}
              >
                <Download size={14} /> 下載 MP4
              </a>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
