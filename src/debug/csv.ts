import type { FeatureTick } from '../features/extractor.js';

/**
 * 확장이 계산한 피처를 학습 CSV와 같은 형식(video_id,timestamp_sec,<피처…>)으로 모아 둔다.
 * 파이썬 ETL과 값이 같은지(parity) 비교하는 데 쓴다. 영상·소리 원본은 저장하지 않는다.
 */
export class FeatureLog {
  private rows = new Map<number, { values: Float64Array; score: number; warm: boolean }>();
  private videoId: string | null = null;
  private static readonly MAX_ROWS = 20000; // 약 2.8시간

  constructor(private readonly names: readonly string[]) {}

  setVideo(videoId: string): void {
    if (videoId !== this.videoId) {
      this.videoId = videoId;
      this.rows.clear();
    }
  }

  add(tick: FeatureTick, score: number): void {
    if (this.rows.size >= FeatureLog.MAX_ROWS) return;
    this.rows.set(tick.t, { values: tick.values, score, warm: tick.warm });
  }

  toCSV(): string {
    const id = this.videoId ? `yt_${this.videoId}` : 'unknown';
    const lines = [['video_id', 'timestamp_sec', ...this.names, 'score', 'warm'].join(',')];
    for (const t of [...this.rows.keys()].sort((a, b) => a - b)) {
      const r = this.rows.get(t)!;
      lines.push([id, t.toFixed(1), ...Array.from(r.values, (v) => String(v)), r.score.toFixed(6), r.warm ? 1 : 0].join(','));
    }
    return lines.join('\n') + '\n';
  }

  get size(): number {
    return this.rows.size;
  }

  get video(): string | null {
    return this.videoId;
  }
}
