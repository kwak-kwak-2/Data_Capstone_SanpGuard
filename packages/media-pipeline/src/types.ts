/** Seconds on the media presentation timeline, never wall-clock time. */
export interface TimeRange { start: number; end: number }
export type TrackKind = 'video' | 'audio';
export interface EncodedSample extends TimeRange {
  dts: number;
  key: boolean;
  data: Uint8Array;
  /** Decoder configuration from the init segment this sample followed (a quality switch brings a new one). */
  config?: TrackConfig;
}
export interface TrackConfig {
  kind: TrackKind;
  container: 'mp4' | 'webm';
  codec: string;
  width?: number;
  height?: number;
  sampleRate?: number;
  channels?: number;
  description?: Uint8Array;
  codecDelay?: number;
  seekPreRoll?: number;
}
export interface DemuxResult { config?: TrackConfig; samples: EncodedSample[] }
export interface Demuxer {
  push(data: Uint8Array): DemuxResult;
  /** Discard incomplete bytes after loss; configuration may be retained. */
  reset(keepConfig?: boolean): void;
  readonly pendingBytes: number;
}
export interface VideoFrameData {
  timestamp: number;
  duration: number;
  width: number;
  height: number;
  /** Packed RGBA, owned by the callback; no VideoFrame resource to close. */
  rgba: Uint8ClampedArray;
}
export interface PCMData {
  start: number;
  sampleRate: number;
  channels: number;
  /** Planar float PCM, samples in channel order, no volume normalization. */
  planes: Float32Array[];
}
export interface AnalysisWindow extends TimeRange {
  videoId: string;
  windowId: string;
  epoch: number;
  frames: VideoFrameData[];
  audio: PCMData;
  playbackTime: number;
  leadSeconds: number;
  processingMs: number;
  codecs: { video: string; audio: string };
}
export type PipelineState = 'stopped' | 'waiting' | 'decoding' | 'delivering' | 'insufficient' | 'gap' | 'unsupported' | 'error';
export interface PipelineStatus {
  state: PipelineState;
  /** Stable diagnostic code only: never raw native errors or media URLs. */
  code: string;
  epoch: number;
  leadSeconds: number;
  retainedBytes: number;
}
export interface PlaybackSnapshot {
  /** Opaque identifier (e.g. a YouTube video ID), not a signed media URL. */
  videoId: string;
  time: number;
  seeking?: boolean;
  drm?: boolean;
  mediaSourceId?: string;
}
export interface PipelineOptions {
  getPlayback: () => PlaybackSnapshot | null;
  /** Abort signal is invalidated on seek, navigation, loss or stop. */
  onWindow: (window: AnalysisWindow, signal: AbortSignal) => void | Promise<void>;
  onStatus?: (status: PipelineStatus) => void;
  windowSeconds?: number;
  intervalSeconds?: number;
  minLeadSeconds?: number;
  pollMs?: number;
  maxEncodedBytes?: number;
  maxPendingBytes?: number;
  maxOutputBytes?: number;
  maxDecodeSeconds?: number;
  decodeTimeoutMs?: number;
  /** Omit to preserve dimensions/rate; max dimension preserves aspect ratio. */
  maxWidth?: number;
  maxHeight?: number;
  fps?: number;
  sampleRate?: number;
}
export class MediaPipelineError extends Error {
  constructor(public readonly code: string) { super(code); this.name = 'MediaPipelineError'; }
}
