export type EngineMode = 'free_gpu' | 'hybrid_gemini' | 'local_fast';
export type SegmentKind = 'speech' | 'silence' | 'filler' | 'ng_take' | 'highlight';
export type AspectRatio = '9:16' | '16:9' | '1:1';
export type SubtitleTemplateId = 'shorts_pop' | 'vlog_minimal' | 'talk_card';
export type TransitionType = 'none' | 'fade';

export interface WordToken {
  id: string;
  text: string;
  start_ms: number;
  end_ms: number;
  confidence: number;
  is_filler: boolean;
  is_deleted: boolean;
  is_emphasis: boolean;
}

export interface EditSegment {
  id: string;
  order: number;
  start_ms: number;
  end_ms: number;
  kind: SegmentKind;
  text: string;
  original_text: string;
  words: WordToken[];
  words_aligned?: boolean;
  is_deleted: boolean;
  reason?: string | null;
  highlight_score: number;
  title_card?: string | null;
}

export interface MusicTrack {
  filename: string;
  duration_ms: number;
  bpm?: number | null;
  beat_times_ms: number[];
  volume_db: number;
  ducking_enabled: boolean;
  ducking_db: number;
  enabled: boolean;
}

export interface ExportSettings {
  aspect_ratio: AspectRatio;
  resolution: '720p' | '1080p';
  subtitle_enabled: boolean;
  subtitle_template: SubtitleTemplateId;
  transition: TransitionType;
  transition_duration_ms: number;
  keep_breath_padding_ms: number;
  audio_fade_ms: number;
}

export interface EngineSettings {
  mode: EngineMode;
  whisper_model: 'small' | 'medium' | 'large-v3-turbo';
  gemini_model: string;
  custom_vocabulary: string[];
  silence_threshold_db: number;
  min_silence_ms: number;
}

export interface MediaMetadata {
  filename: string;
  duration_ms: number;
  width: number;
  height: number;
  fps: number;
  has_audio: boolean;
  size_bytes: number;
  is_hdr?: boolean;
  has_preview_proxy?: boolean;
}

export interface ExportRecord {
  export_id: string;
  filename: string;
  created_at: string;
  duration_ms: number;
  size_bytes: number;
  aspect_ratio: AspectRatio;
  subtitle_template: SubtitleTemplateId;
}

export interface ProjectState {
  id: string;
  title: string;
  video_type: 'shorts' | 'talking_head' | 'vlog';
  created_at: string;
  updated_at: string;
  status: 'empty' | 'uploaded' | 'analyzed' | 'rendering' | 'ready';
  media?: MediaMetadata | null;
  music?: MusicTrack | null;
  segments: EditSegment[];
  export_settings: ExportSettings;
  engine_settings: EngineSettings;
  exports: ExportRecord[];
  ai_notes: string[];
  can_undo: boolean;
  can_redo: boolean;
}

export interface HardwareCapabilities {
  ffmpeg_available: boolean;
  ffmpeg_version: string;
  cjk_font_name: string;
  has_cuda: boolean;
  gpu_name?: string | null;
  has_faster_whisper: boolean;
  has_opencc: boolean;
  has_librosa: boolean;
  gemini_env_configured: boolean;
}

export interface HealthResponse {
  ok: boolean;
  service: string;
  capabilities: HardwareCapabilities;
}

export interface AiCommandResponse {
  reply: string;
  actions_applied: string[];
  engine_used: string;
  project: ProjectState;
}

export interface JobStatus {
  job_id: string;
  project_id: string;
  kind: 'analyze' | 'export' | 'proxy';
  status: 'queued' | 'running' | 'done' | 'error';
  progress: number;
  message: string;
  result?: {
    project?: ProjectState;
    export?: ExportRecord;
    has_preview_proxy?: boolean;
  } | null;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChunkUploadResponse {
  completed: boolean;
  received_chunks: number;
  total_chunks: number;
  project?: ProjectState | null;
  proxy_job_id?: string | null;
}
