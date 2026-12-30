import { useEffect, useRef, useState } from 'react';
import { Bot, CheckCircle2, Cpu, FileText, Info, Link2, Send, Sparkles } from 'lucide-react';
import { getBackendBaseUrl, setBackendBaseUrl } from '../api/client';
import type {
  AiCommandResponse,
  EngineMode,
  EngineSettings,
  HardwareCapabilities,
  ProjectState,
} from '../types/edl';

interface ChatMsg {
  role: 'user' | 'ai';
  text: string;
  actions?: string[];
  engineUsed?: string;
}

interface AiAssistantPanelProps {
  project: ProjectState;
  capabilities: HardwareCapabilities | null;
  geminiKey: string;
  busy: boolean;
  onGeminiKeyChange: (k: string) => void;
  onRunCommand: (instruction: string) => Promise<AiCommandResponse>;
  onUpdateEngine: (settings: EngineSettings) => Promise<void>;
  onGoTranscript: () => void;
  onBackendUrlSaved: () => void;
}

const QUICK_PROMPTS = [
  '把講錯的 NG 重講刪掉，節奏調快',
  '把 NG 偵測調嚴格重新剪',
  '去靜音氣口，留白調成 80ms',
  '幫我抓 30 秒高光精華並改成 9:16',
  '換成極簡 Vlog 字幕',
  '全部還原',
];

export function AiAssistantPanel({
  project,
  capabilities,
  geminiKey,
  busy,
  onGeminiKeyChange,
  onRunCommand,
  onUpdateEngine,
  onGoTranscript,
  onBackendUrlSaved,
}: AiAssistantPanelProps) {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      role: 'ai',
      text:
        '嗨！不用 API Key 就能免費直接用中文下指令，例如：\n' +
        '• 「把講錯的刪掉，節奏調快」／「把 NG 偵測調嚴格重新剪」\n' +
        '• 「刪掉第 2 段」／「刪掉 0:10 到 0:25」／「把提到熱身的刪掉」\n' +
        '• 「抓 30 秒高光改成 9:16」／「關閉字幕」／「全部還原」',
    },
  ]);
  const [vocabInput, setVocabInput] = useState(
    project.engine_settings.custom_vocabulary.join(', '),
  );
  const [backendUrl, setBackendUrl] = useState(getBackendBaseUrl());
  const chatLogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = chatLogRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  const totalSec = (project.media?.duration_ms || 0) / 1000;
  const keptSec =
    project.segments
      .filter((s) => !s.is_deleted)
      .reduce((acc, s) => acc + Math.max(0, s.end_ms - s.start_ms), 0) / 1000;
  const hiddenCount = project.segments.filter((s) => s.is_deleted).length;
  const ngCount = project.segments.filter((s) => s.kind === 'ng_take').length;

  const missingHybridKey =
    project.engine_settings.mode === 'hybrid_gemini' &&
    !geminiKey.trim() &&
    !capabilities?.gemini_env_configured;

  const sendPrompt = async (text: string) => {
    const clean = text.trim();
    if (!clean || busy) return;
    setMessages((prev) => [...prev, { role: 'user', text: clean }]);
    setInput('');
    try {
      const res = await onRunCommand(clean);
      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          text: res.reply,
          actions: res.actions_applied,
          engineUsed: res.engine_used,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          text: `指令送出失敗：${err instanceof Error ? err.message : String(err)}`,
          actions: [],
        },
      ]);
    }
  };

  const switchMode = async (mode: EngineMode) => {
    await onUpdateEngine({ ...project.engine_settings, mode });
  };

  const saveVocab = async () => {
    const list = vocabInput
      .split(/[,，、\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    await onUpdateEngine({ ...project.engine_settings, custom_vocabulary: list });
  };

  return (
    <section className="panel-surface" aria-label="AI 對話剪輯與免費引擎設定">
      <div className="field-group">
        <div className="field-label">
          <span>
            <Bot size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
            AI 對話式剪輯（中文直接下指令）
          </span>
          <span style={{ color: 'var(--status-kept)' }}>
            {project.engine_settings.mode === 'hybrid_gemini' && !missingHybridKey
              ? '混合 Gemini 免費層'
              : '100% 免費本機規則'}
          </span>
        </div>

        {/* 即時狀態列：在 AI 頁籤就能直接看到剪後時長與刪除段數變化 */}
        <div className="stats-strip" style={{ marginBottom: 4 }}>
          <div style={{ fontSize: 12 }}>
            原片 {totalSec.toFixed(1)}s → 剪後 <strong>{keptSec.toFixed(1)}s</strong> · 已隱藏{' '}
            {hiddenCount} 段（NG {ngCount}）
          </div>
          <button className="mini-action-btn" onClick={onGoTranscript}>
            <FileText size={11} /> 查看逐字稿
          </button>
        </div>

        {missingHybridKey && (
          <div
            className="notes-box"
            style={{
              borderColor: 'var(--accent-amber)',
              fontSize: 12,
              marginBottom: 4,
            }}
          >
            <Info size={12} style={{ verticalAlign: -2, marginRight: 5 }} />
            目前選了「混合精準模式」但尚未填 API Key：基本指令仍可免費執行；若要解析任意複雜語意指令，請至{' '}
            <a
              href="https://aistudio.google.com/apikey"
              target="_blank"
              rel="noreferrer"
              style={{ color: 'var(--accent-amber)' }}
            >
              aistudio.google.com/apikey
            </a>{' '}
            免費申請免綁卡 Key 並貼在下方。
          </div>
        )}

        <div ref={chatLogRef} className="chat-log">
          {messages.map((m, i) => (
            <div key={i} className={`chat-bubble ${m.role}`}>
              <div>{m.text}</div>
              {m.role === 'ai' && m.actions && m.actions.length > 0 && (
                <div
                  style={{
                    marginTop: 6,
                    display: 'flex',
                    flexWrap: 'wrap',
                    gap: 4,
                    alignItems: 'center',
                  }}
                >
                  {m.actions.map((act, idx) => (
                    <span
                      key={idx}
                      className="seg-badge highlight"
                      style={{ fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 3 }}
                    >
                      <CheckCircle2 size={10} /> {act}
                    </span>
                  ))}
                </div>
              )}
              {m.role === 'ai' && m.actions && m.actions.length === 0 && (
                <div style={{ marginTop: 4, fontSize: 11, color: 'var(--accent-amber)' }}>
                  尚未更動時間軸（請調整指令語法或填入免費 Gemini API Key）
                </div>
              )}
            </div>
          ))}
        </div>

        <div className="chip-row">
          {QUICK_PROMPTS.map((q) => (
            <button
              key={q}
              className="prompt-chip"
              disabled={busy}
              onClick={() => void sendPrompt(q)}
            >
              {q}
            </button>
          ))}
        </div>

        <form
          className="chat-input-row"
          onSubmit={(e) => {
            e.preventDefault();
            void sendPrompt(input);
          }}
        >
          <input
            id="input-ai-command"
            className="studio-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="例如：把講錯的刪掉、節奏調快、刪掉第 2 段、刪掉 0:10 到 0:20..."
          />
          <button
            id="btn-send-ai-command"
            type="submit"
            className="pill-btn primary"
            disabled={busy || !input.trim()}
          >
            <Send size={14} />
          </button>
        </form>
      </div>

      <div className="section-divider" />

      <div className="field-group">
        <div className="field-label">
          <span>
            <Cpu size={14} style={{ verticalAlign: -2, marginRight: 5 }} />
            AI 運算引擎切換（免費底線優先）
          </span>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11 }}>
            {capabilities?.has_cuda
              ? `GPU: ${capabilities.gpu_name || 'CUDA'}`
              : 'CPU / 輕量模式'}
          </span>
        </div>

        <div className="engine-grid">
          <button
            className={`choice-card ${project.engine_settings.mode !== 'hybrid_gemini' ? 'active' : ''}`}
            onClick={() => void switchMode('free_gpu')}
          >
            <div className="choice-title">
              <span>100% 免費開源 GPU 模式</span>
              <span className="free-tag">$0 免費</span>
            </div>
            <div className="choice-desc">
              使用 Google Colab 免費 T4 GPU 跑 Faster-Whisper 繁中對齊、台灣用語校對、NG 重講自動剔除與規則指令，完全免 API Key。
            </div>
          </button>

          <button
            className={`choice-card ${project.engine_settings.mode === 'hybrid_gemini' ? 'active' : ''}`}
            onClick={() => void switchMode('hybrid_gemini')}
          >
            <div className="choice-title">
              <span>混合精準模式（選配）</span>
              <span style={{ color: 'var(--accent-amber)', fontSize: 11 }}>不需綁卡免費層</span>
            </div>
            <div className="choice-desc">
              語音與剪輯走免費 GPU，搭配 Google AI Studio 免費層 API Key（不需綁卡，預設 gemini-4-hydrogen）強化深層 NG 語意判斷與任意複雜對話剪輯。
            </div>
          </button>
        </div>

        {project.engine_settings.mode === 'hybrid_gemini' && (
          <div className="field-group" style={{ marginTop: 6 }}>
            <label className="field-label" htmlFor="input-gemini-key">
              <span>Google AI Studio 免費層 API Key（不需綁卡；僅暫存本次記憶體）</span>
            </label>
            <input
              id="input-gemini-key"
              type="password"
              className="studio-input"
              value={geminiKey}
              onChange={(e) => onGeminiKeyChange(e.target.value)}
              placeholder="選填：貼上 aistudio.google.com/apikey 免費 Key（留空仍可免費執行規則指令）"
            />
          </div>
        )}
      </div>

      <div className="section-divider" />

      <div className="field-group">
        <label className="field-label" htmlFor="input-custom-vocab">
          <span>
            <Sparkles size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
            台灣專有名詞詞庫（用逗號分隔，確保英文或品牌名零錯字）
          </span>
        </label>
        <div className="chat-input-row">
          <input
            id="input-custom-vocab"
            className="studio-input"
            value={vocabInput}
            onChange={(e) => setVocabInput(e.target.value)}
            placeholder="例如：iPhone, Reels, 排球, 墊球, 扣球, 攔網"
          />
          <button className="pill-btn" disabled={busy} onClick={() => void saveVocab()}>
            儲存
          </button>
        </div>
      </div>

      <div className="field-group">
        <label className="field-label" htmlFor="input-backend-url">
          <span>
            <Link2 size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
            Google Colab GPU 後端網址（留空代表自動連接目前網址）
          </span>
        </label>
        <div className="chat-input-row">
          <input
            id="input-backend-url"
            className="studio-input"
            value={backendUrl}
            onChange={(e) => setBackendUrl(e.target.value)}
            placeholder="預設自動連線；若分開開啟可貼上 https://xxx.run.pinggy-free.link"
          />
          <button
            className="pill-btn"
            onClick={() => {
              setBackendBaseUrl(backendUrl);
              onBackendUrlSaved();
            }}
          >
            套用
          </button>
        </div>
      </div>
    </section>
  );
}
