import { useState } from 'react';
import { Bot, Cpu, Link2, Send, Sparkles } from 'lucide-react';
import { getBackendBaseUrl, setBackendBaseUrl } from '../api/client';
import type { EngineMode, EngineSettings, HardwareCapabilities, ProjectState } from '../types/edl';

interface ChatMsg {
  role: 'user' | 'ai';
  text: string;
}

interface AiAssistantPanelProps {
  project: ProjectState;
  capabilities: HardwareCapabilities | null;
  geminiKey: string;
  busy: boolean;
  onGeminiKeyChange: (k: string) => void;
  onRunCommand: (instruction: string) => Promise<string>;
  onUpdateEngine: (settings: EngineSettings) => Promise<void>;
  onBackendUrlSaved: () => void;
}

const QUICK_PROMPTS = [
  '去氣口和 NG 重講，節奏調緊湊',
  '幫我抓 30 秒高光精華並改成 9:16',
  '換成極簡 Vlog 字幕',
  '在開頭加上標題字卡「免費 AI 神器」',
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
  onBackendUrlSaved,
}: AiAssistantPanelProps) {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      role: 'ai',
      text: '嗨！直接用中文告訴我你想怎麼改這支片，例如「去氣口和講錯重講」、「濃縮成 30 秒高光」、「換極簡 Vlog 字幕」。目前預設 100% 免費模式執行！',
    },
  ]);
  const [vocabInput, setVocabInput] = useState(
    project.engine_settings.custom_vocabulary.join(', '),
  );
  const [backendUrl, setBackendUrl] = useState(getBackendBaseUrl());

  const sendPrompt = async (text: string) => {
    const clean = text.trim();
    if (!clean || busy) return;
    setMessages((prev) => [...prev, { role: 'user', text: clean }]);
    setInput('');
    try {
      const reply = await onRunCommand(clean);
      setMessages((prev) => [...prev, { role: 'ai', text: reply }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'ai', text: `執行遇到問題：${err instanceof Error ? err.message : String(err)}` },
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
            {project.engine_settings.mode === 'hybrid_gemini' ? '混合精準模式' : '100% 免費離線模式'}
          </span>
        </div>

        <div className="chat-log">
          {messages.map((m, i) => (
            <div key={i} className={`chat-bubble ${m.role}`}>
              {m.text}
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
            placeholder="輸入剪輯指令，例如：把講錯的刪掉、節奏調快..."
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
              使用 Google Colab 免費 T4 GPU 跑 Faster-Whisper 繁中對齊、台灣用語校對、NG 重講自動剔除與規則指令，完全免 API 費。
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
              語音與剪輯走免費 GPU，搭配 Google AI Studio 免費層 API Key（不需綁卡，預設 gemini-4-hydrogen）強化深層 NG 語意判斷與複雜對話剪輯。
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
              placeholder="選填：貼上 Google AI Studio 免費層 API Key（不需綁卡；留空會自動走免費本機模式）"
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
            placeholder="例如：iPhone, Reels, Premiere, 品牌名稱"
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
            placeholder="預設自動連線；若分開開啟可貼上 https://xxx.trycloudflare.com"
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
