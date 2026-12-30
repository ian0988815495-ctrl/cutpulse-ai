import type {
  AiCommandResponse,
  ChunkUploadResponse,
  EditSegment,
  EngineMode,
  EngineSettings,
  ExportSettings,
  HealthResponse,
  JobStatus,
  MusicTrack,
  ProjectState,
} from '../types/edl';

const BACKEND_STORAGE_KEY = 'cutpulse_backend_url';
const CHUNK_SIZE_BYTES = 8 * 1024 * 1024; // 8 MB，安全低於免費 Cloudflare Tunnel 100 MB 請求上限

export function getBackendBaseUrl(): string {
  const custom = localStorage.getItem(BACKEND_STORAGE_KEY)?.trim() || '';
  return custom.replace(/\/+$/, '');
}

export function setBackendBaseUrl(url: string): void {
  const clean = url.trim().replace(/\/+$/, '');
  if (clean) {
    localStorage.setItem(BACKEND_STORAGE_KEY, clean);
  } else {
    localStorage.removeItem(BACKEND_STORAGE_KEY);
  }
}

export function apiUrl(path: string): string {
  const base = getBackendBaseUrl();
  return `${base}${path}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  headers.set('X-Pinggy-No-Screen', '1');
  const res = await fetch(apiUrl(path), { ...init, headers });
  if (!res.ok) {
    let detail = `連線失敗 (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export const api = {
  health: () => requestJson<HealthResponse>('/api/health'),

  getJob: (jobId: string) => requestJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`),

  pollJob: async (
    jobId: string,
    onProgress?: (job: JobStatus) => void,
    intervalMs = 900,
  ): Promise<JobStatus> => {
    let consecutiveErrors = 0;
    while (true) {
      try {
        const job = await api.getJob(jobId);
        consecutiveErrors = 0;
        onProgress?.(job);
        if (job.status === 'done') return job;
        if (job.status === 'error') {
          throw new Error(job.error || job.message || '背景作業執行失敗');
        }
      } catch (err) {
        consecutiveErrors += 1;
        // 若後端回報明確作業錯誤直接拋出；暫時網路抖動最多重試 5 次
        if (err instanceof Error && !err.message.startsWith('連線失敗') && consecutiveErrors === 1) {
          if (err.message.includes('找不到此背景作業') || !err.message.includes('fetch')) {
            throw err;
          }
        }
        if (consecutiveErrors >= 5) throw err;
      }
      await sleep(intervalMs);
    }
  },

  listProjects: () => requestJson<ProjectState[]>('/api/projects'),

  createProject: (title: string, video_type: 'shorts' | 'talking_head' | 'vlog') =>
    requestJson<ProjectState>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, video_type }),
    }),

  createDemoProject: () =>
    requestJson<ProjectState>('/api/projects/demo', { method: 'POST' }),

  getProject: (id: string) => requestJson<ProjectState>(`/api/projects/${id}`),

  uploadVideoChunked: async (
    projectId: string,
    file: File,
    onProgress?: (pct: number) => void,
  ): Promise<ChunkUploadResponse> => {
    const total = Math.max(1, Math.ceil(file.size / CHUNK_SIZE_BYTES));
    const uploadId = `u_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    let lastRes: ChunkUploadResponse | null = null;

    for (let index = 0; index < total; index += 1) {
      const start = index * CHUNK_SIZE_BYTES;
      const end = Math.min(file.size, start + CHUNK_SIZE_BYTES);
      const blob = file.slice(start, end);
      const fd = new FormData();
      fd.append('upload_id', uploadId);
      fd.append('index', String(index));
      fd.append('total', String(total));
      fd.append('filename', file.name || 'input.mp4');
      fd.append('file', blob, `${file.name}.part${index}`);

      lastRes = await requestJson<ChunkUploadResponse>(`/api/projects/${projectId}/upload-chunk`, {
        method: 'POST',
        body: fd,
      });
      onProgress?.(Math.min(100, Math.round(((index + 1) / total) * 100)));
    }

    if (!lastRes || !lastRes.completed || !lastRes.project) {
      throw new Error('影片分塊上傳未完成，請重新嘗試');
    }
    return lastRes;
  },

  uploadMusic: (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return requestJson<ProjectState>(`/api/projects/${projectId}/music`, {
      method: 'POST',
      body: fd,
    });
  },

  updateMusic: (projectId: string, track: MusicTrack) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/music`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(track),
    }),

  analyze: (
    projectId: string,
    payload: {
      engine_mode?: EngineMode;
      gemini_api_key?: string;
      custom_vocabulary?: string[];
      auto_mark_cuts?: boolean;
    },
  ) =>
    requestJson<JobStatus>(`/api/projects/${projectId}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  patchSegments: (projectId: string, segments: EditSegment[], actionLabel = '編輯逐字稿') =>
    requestJson<ProjectState>(`/api/projects/${projectId}/segments`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments, action_label: actionLabel }),
    }),

  smartCut: (
    projectId: string,
    opts: {
      remove_silence?: boolean;
      remove_fillers?: boolean;
      remove_ng_takes?: boolean;
      restore_all?: boolean;
    },
  ) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/smart-cut`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts),
    }),

  updateExportSettings: (projectId: string, settings: ExportSettings) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/settings/export`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),

  updateEngineSettings: (projectId: string, settings: EngineSettings) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/settings/engine`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),

  runAiCommand: (
    projectId: string,
    instruction: string,
    engineMode?: EngineMode,
    geminiApiKey?: string,
  ) =>
    requestJson<AiCommandResponse>(`/api/projects/${projectId}/ai-command`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        instruction,
        engine_mode: engineMode,
        gemini_api_key: geminiApiKey || undefined,
      }),
    }),

  undo: (projectId: string) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/undo`, { method: 'POST' }),

  redo: (projectId: string) =>
    requestJson<ProjectState>(`/api/projects/${projectId}/redo`, { method: 'POST' }),

  exportVideo: (projectId: string) =>
    requestJson<JobStatus>(`/api/projects/${projectId}/export`, { method: 'POST' }),

  mediaStreamUrl: (projectId: string, hasProxy?: boolean) =>
    apiUrl(`/api/projects/${projectId}/media?v=${hasProxy ? 'proxy' : 'raw'}`),
  exportDownloadUrl: (projectId: string, filename: string) =>
    apiUrl(`/api/projects/${projectId}/exports/${encodeURIComponent(filename)}`),
};
