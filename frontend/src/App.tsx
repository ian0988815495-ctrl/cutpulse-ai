import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bot,
  ChevronLeft,
  FileText,
  Film,
  FolderOpen,
  Redo2,
  SlidersHorizontal,
  Sparkles,
  Undo2,
  Upload,
  Wand2,
} from 'lucide-react';
import { api } from './api/client';
import { AiAssistantPanel } from './components/AiAssistantPanel';
import { StyleExportPanel } from './components/StyleExportPanel';
import { TimelineView } from './components/TimelineView';
import { TranscriptEditor } from './components/TranscriptEditor';
import { VideoPreview } from './components/VideoPreview';
import type {
  EditSegment,
  EngineSettings,
  ExportSettings,
  HardwareCapabilities,
  MusicTrack,
  ProjectState,
} from './types/edl';

type TabId = 'transcript' | 'timeline' | 'ai' | 'export';

export default function App() {
  const [capabilities, setCapabilities] = useState<HardwareCapabilities | null>(null);
  const [projects, setProjects] = useState<ProjectState[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectState | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('transcript');
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [seekTargetMs, setSeekTargetMs] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [geminiKey, setGeminiKey] = useState('');
  const [toast, setToast] = useState<{ msg: string; isError?: boolean } | null>(null);

  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  const showToast = useCallback((msg: string, isError = false) => {
    setToast({ msg, isError });
    window.setTimeout(() => {
      setToast((curr) => (curr?.msg === msg ? null : curr));
    }, 4200);
  }, []);

  const refreshServerState = useCallback(async () => {
    try {
      const [h, list] = await Promise.all([api.health(), api.listProjects()]);
      setCapabilities(h.capabilities);
      setProjects(list);
    } catch (err) {
      showToast(
        `尚未連上後端剪輯引擎（${err instanceof Error ? err.message : '連線失敗'}）`,
        true,
      );
    }
  }, [showToast]);

  useEffect(() => {
    void refreshServerState();
  }, [refreshServerState]);

  const syncProject = (proj: ProjectState) => {
    setActiveProject(proj);
    setProjects((prev) => {
      const exists = prev.some((p) => p.id === proj.id);
      return exists ? prev.map((p) => (p.id === proj.id ? proj : p)) : [proj, ...prev];
    });
  };

  const handleUploadNewVideo = async (file: File) => {
    setBusy(true);
    try {
      const baseTitle = file.name.replace(/\.[^.]+$/, '') || '新影片專案';
      const created = await api.createProject(baseTitle, 'shorts');
      setToast({ msg: '正在分塊上傳影片... 0%' });
      const uploadRes = await api.uploadVideoChunked(created.id, file, (pct) => {
        setToast({ msg: `正在分塊上傳影片... ${pct}%` });
      });
      const uploaded = uploadRes.project!;
      syncProject(uploaded);

      // 若背景正在產生輕量預覽代理檔，靜默追蹤完成後刷新專案狀態
      if (uploadRes.proxy_job_id) {
        void api
          .pollJob(uploadRes.proxy_job_id, undefined, 1500)
          .then(() => api.getProject(uploaded.id))
          .then((fresh) => {
            setActiveProject((curr) => (curr?.id === fresh.id ? fresh : curr));
          })
          .catch(() => {
            // 代理失敗不影響原片播放與匯出
          });
      }

      setToast({ msg: '正在進行免費高精度語音對齊與 NG 重講分析...' });
      const job = await api.analyze(uploaded.id, {
        engine_mode: uploaded.engine_settings.mode,
        gemini_api_key: geminiKey || undefined,
        auto_mark_cuts: true,
      });
      const finished = await api.pollJob(job.job_id, (j) => {
        setToast({ msg: `AI 分析中 (${j.progress}%) · ${j.message}` });
      });
      const analyzed = finished.result?.project || (await api.getProject(uploaded.id));
      syncProject(analyzed);
      setActiveTab('transcript');
      showToast('分析完成！已自動標記氣口停頓與講錯重講 NG 片段');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '影片上傳失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleCreateDemo = async () => {
    setBusy(true);
    try {
      showToast('正在生成台灣口播示範影片與免費配樂...');
      const demo = await api.createDemoProject();
      syncProject(demo);
      setActiveTab('transcript');
      showToast('示範專案已載入！點播放即可即時體驗自動跳過氣口與 NG 重講');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '建立示範專案失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSegments = async (segments: EditSegment[], label: string) => {
    if (!activeProject) return;
    setBusy(true);
    try {
      const updated = await api.patchSegments(activeProject.id, segments, label);
      syncProject(updated);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '儲存失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleSmartCut = async (opts: {
    remove_silence?: boolean;
    remove_fillers?: boolean;
    remove_ng_takes?: boolean;
    restore_all?: boolean;
  }) => {
    if (!activeProject) return;
    setBusy(true);
    try {
      const updated = await api.smartCut(activeProject.id, opts);
      syncProject(updated);
      showToast(opts.restore_all ? '已還原所有片段' : '已完成智慧清理！');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '操作失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleReanalyze = async () => {
    if (!activeProject) return;
    setBusy(true);
    try {
      setToast({ msg: '正在重新執行繁中校對與 NG 重講偵測...' });
      const job = await api.analyze(activeProject.id, {
        engine_mode: activeProject.engine_settings.mode,
        gemini_api_key: geminiKey || undefined,
        custom_vocabulary: activeProject.engine_settings.custom_vocabulary,
        auto_mark_cuts: true,
      });
      const finished = await api.pollJob(job.job_id, (j) => {
        setToast({ msg: `重新分析中 (${j.progress}%) · ${j.message}` });
      });
      const updated = finished.result?.project || (await api.getProject(activeProject.id));
      syncProject(updated);
      showToast('重新分析完成！');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '分析失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateExport = async (settings: ExportSettings) => {
    if (!activeProject) return;
    try {
      const updated = await api.updateExportSettings(activeProject.id, settings);
      syncProject(updated);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '更新設定失敗', true);
    }
  };

  const handleUpdateEngine = async (settings: EngineSettings) => {
    if (!activeProject) return;
    setBusy(true);
    try {
      const updated = await api.updateEngineSettings(activeProject.id, settings);
      syncProject(updated);
      showToast('已更新引擎與詞庫設定');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '更新失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadMusic = async (file: File) => {
    if (!activeProject) return;
    setBusy(true);
    try {
      showToast('正在分析音樂 BPM 與節拍...');
      const updated = await api.uploadMusic(activeProject.id, file);
      syncProject(updated);
      showToast('音樂匯入完成，已自動啟用說話壓低背景音！');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '音樂上傳失敗', true);
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateMusic = async (track: MusicTrack) => {
    if (!activeProject) return;
    try {
      const updated = await api.updateMusic(activeProject.id, track);
      syncProject(updated);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '音樂設定更新失敗', true);
    }
  };

  const handleRunCommand = async (instruction: string) => {
    if (!activeProject) {
      return {
        reply: '請先開啟一個專案',
        actions_applied: [],
        engine_used: 'none',
        project: activeProject as unknown as ProjectState,
      };
    }
    setBusy(true);
    try {
      const res = await api.runAiCommand(
        activeProject.id,
        instruction,
        activeProject.engine_settings.mode,
        geminiKey || undefined,
      );
      syncProject(res.project);
      if (res.actions_applied.length > 0) {
        showToast(`AI 指令已生效：${res.actions_applied[0]}`);
      } else {
        showToast('已回覆說明（未更動時間軸，請查看對話框）');
      }
      return res;
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = async () => {
    if (!activeProject) return;
    setBusy(true);
    try {
      const updated = await api.undo(activeProject.id);
      syncProject(updated);
      showToast('已復原上一步');
    } finally {
      setBusy(false);
    }
  };

  const handleRedo = async () => {
    if (!activeProject) return;
    setBusy(true);
    try {
      const updated = await api.redo(activeProject.id);
      syncProject(updated);
      showToast('已重做步驟');
    } finally {
      setBusy(false);
    }
  };

  const handleExportVideo = async () => {
    if (!activeProject) return;
    setExporting(true);
    try {
      setToast({ msg: '已送出渲染任務，準備啟動 FFmpeg...' });
      const job = await api.exportVideo(activeProject.id);
      const finished = await api.pollJob(job.job_id, (j) => {
        setToast({ msg: `渲染中 (${j.progress}%) · ${j.message}` });
      });
      const fresh = finished.result?.project || (await api.getProject(activeProject.id));
      syncProject(fresh);
      showToast('成片匯出完成！點擊「下載 MP4」即可存入 iPhone 相簿');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '匯出失敗', true);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="studio-shell">
      <header className="studio-header">
        <div className="brand-group">
          {activeProject ? (
            <button
              id="btn-back-projects"
              className="icon-btn"
              onClick={() => setActiveProject(null)}
              aria-label="返回專案清單"
            >
              <ChevronLeft size={18} />
            </button>
          ) : (
            <div className="brand-mark">
              <Wand2 size={16} />
            </div>
          )}
          <div className="brand-title-wrap">
            <h1 className="brand-title">
              {activeProject ? activeProject.title : '精剪 AI Studio'}
            </h1>
            <div className="brand-sub">
              <span className="free-tag">● $0 免費引擎</span>
              <span>
                {capabilities?.has_cuda ? `Colab GPU (${capabilities.gpu_name})` : '本機／輕量引擎就緒'}
              </span>
            </div>
          </div>
        </div>

        <div className="header-actions">
          {activeProject && (
            <>
              <button
                id="btn-undo"
                className="icon-btn"
                disabled={!activeProject.can_undo || busy}
                onClick={() => void handleUndo()}
                title="復原 (Undo)"
              >
                <Undo2 size={16} />
              </button>
              <button
                id="btn-redo"
                className="icon-btn"
                disabled={!activeProject.can_redo || busy}
                onClick={() => void handleRedo()}
                title="重做 (Redo)"
              >
                <Redo2 size={16} />
              </button>
              <button
                id="btn-header-export"
                className="pill-btn primary"
                onClick={() => setActiveTab('export')}
              >
                <Film size={14} /> 匯出
              </button>
            </>
          )}
        </div>
      </header>

      {toast && (
        <div className={`toast-banner ${toast.isError ? 'error' : ''}`} role="status">
          <Sparkles size={14} />
          <span>{toast.msg}</span>
        </div>
      )}

      <input
        ref={uploadInputRef}
        type="file"
        accept="video/*,.mp4,.mov,.m4v"
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleUploadNewVideo(f);
          e.target.value = '';
        }}
      />

      {!activeProject ? (
        <main className="launcher-view">
          <section className="launcher-hero">
            <div className="launcher-kicker">CutPulse AI · iPhone 專屬免費剪輯台</div>
            <h1>講錯直接重講，AI 精準幫你留最順的那一遍</h1>
            <p>
              免電腦、免付費 API，搭配 Google 免費 GPU 就能在 iPhone 完成毫秒級去氣口、自動剔除講錯重講
              NG 段落、台灣繁體動態字幕與本機配樂閃避。
            </p>
            <div className="launcher-cta-row">
              <button
                id="btn-upload-video"
                className="launcher-big-btn primary"
                disabled={busy}
                onClick={() => uploadInputRef.current?.click()}
              >
                <Upload size={17} /> 從 iPhone 相簿匯入影片
              </button>
              <button
                id="btn-try-demo"
                className="launcher-big-btn secondary"
                disabled={busy}
                onClick={() => void handleCreateDemo()}
              >
                <Sparkles size={17} /> 一鍵體驗台灣口播示範片
              </button>
            </div>
          </section>

          <section className="project-list-section">
            <h2>
              <FolderOpen size={14} style={{ verticalAlign: -2, marginRight: 6 }} />
              近期剪輯專案（{projects.length}）
            </h2>
            {projects.length === 0 ? (
              <div className="panel-surface" style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                目前還沒有專案，點上方按鈕匯入影片，或先跑一次示範片體驗完整剪輯與匯出流程！
              </div>
            ) : (
              <div className="project-list">
                {projects.map((p) => (
                  <button
                    key={p.id}
                    className="project-row"
                    onClick={() => {
                      setActiveProject(p);
                      setCurrentTimeMs(0);
                    }}
                  >
                    <div>
                      <div className="project-row-title">{p.title}</div>
                      <div className="project-row-meta">
                        {p.export_settings.aspect_ratio} ·{' '}
                        {p.media ? `${(p.media.duration_ms / 1000).toFixed(1)}s` : '未上傳'} ·{' '}
                        {p.segments.length} 個區段 · {p.exports.length} 個成品
                      </div>
                    </div>
                    <span className="seg-badge highlight">開啟</span>
                  </button>
                ))}
              </div>
            )}
          </section>
        </main>
      ) : (
        <main className="workspace-main">
          <div className="preview-column">
            <VideoPreview
              project={activeProject}
              currentTimeMs={currentTimeMs}
              seekTargetMs={seekTargetMs}
              onTimeUpdateMs={setCurrentTimeMs}
              onSeekConsumed={() => setSeekTargetMs(null)}
            />
          </div>

          <div className="panels-column">
            <nav className="desktop-tab-bar" aria-label="工作台分頁">
              <button
                className={`desktop-tab-btn ${activeTab === 'transcript' ? 'active' : ''}`}
                onClick={() => setActiveTab('transcript')}
              >
                <FileText size={15} /> 逐字稿剪輯
              </button>
              <button
                className={`desktop-tab-btn ${activeTab === 'timeline' ? 'active' : ''}`}
                onClick={() => setActiveTab('timeline')}
              >
                <SlidersHorizontal size={15} /> 時間軸微調
              </button>
              <button
                className={`desktop-tab-btn ${activeTab === 'ai' ? 'active' : ''}`}
                onClick={() => setActiveTab('ai')}
              >
                <Bot size={15} /> AI 助理與引擎
              </button>
              <button
                className={`desktop-tab-btn ${activeTab === 'export' ? 'active' : ''}`}
                onClick={() => setActiveTab('export')}
              >
                <Film size={15} /> 風格與匯出
              </button>
            </nav>

            {activeTab === 'transcript' && (
              <TranscriptEditor
                project={activeProject}
                currentTimeMs={currentTimeMs}
                busy={busy}
                onSeek={(ms) => setSeekTargetMs(ms)}
                onSaveSegments={handleSaveSegments}
                onSmartCut={handleSmartCut}
                onReanalyze={handleReanalyze}
              />
            )}

            {activeTab === 'timeline' && (
              <TimelineView
                project={activeProject}
                currentTimeMs={currentTimeMs}
                busy={busy}
                onSeek={(ms) => setSeekTargetMs(ms)}
                onSaveSegments={handleSaveSegments}
              />
            )}

            {activeTab === 'ai' && (
              <AiAssistantPanel
                project={activeProject}
                capabilities={capabilities}
                geminiKey={geminiKey}
                busy={busy}
                onGeminiKeyChange={setGeminiKey}
                onRunCommand={handleRunCommand}
                onUpdateEngine={handleUpdateEngine}
                onGoTranscript={() => setActiveTab('transcript')}
                onBackendUrlSaved={() => {
                  showToast('已套用後端連線位址，重新檢測連線中...');
                  void refreshServerState();
                }}
              />
            )}

            {activeTab === 'export' && (
              <StyleExportPanel
                project={activeProject}
                busy={busy}
                exporting={exporting}
                onUpdateExport={handleUpdateExport}
                onUploadMusic={handleUploadMusic}
                onUpdateMusic={handleUpdateMusic}
                onExportVideo={handleExportVideo}
              />
            )}
          </div>
        </main>
      )}

      {activeProject && (
        <nav className="mobile-dock" aria-label="手機底部導覽列">
          <button
            className={`dock-btn ${activeTab === 'transcript' ? 'active' : ''}`}
            onClick={() => setActiveTab('transcript')}
          >
            <FileText size={18} />
            <span>逐字稿</span>
          </button>
          <button
            className={`dock-btn ${activeTab === 'timeline' ? 'active' : ''}`}
            onClick={() => setActiveTab('timeline')}
          >
            <SlidersHorizontal size={18} />
            <span>時間軸</span>
          </button>
          <button
            className={`dock-btn ${activeTab === 'ai' ? 'active' : ''}`}
            onClick={() => setActiveTab('ai')}
          >
            <Bot size={18} />
            <span>AI 助理</span>
          </button>
          <button
            className={`dock-btn ${activeTab === 'export' ? 'active' : ''}`}
            onClick={() => setActiveTab('export')}
          >
            <Film size={18} />
            <span>匯出</span>
          </button>
        </nav>
      )}
    </div>
  );
}
