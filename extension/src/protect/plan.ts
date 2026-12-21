export interface Interval {
  start: number;
  end: number;
  /** 구간 안에서 가장 높은 점수와 그 시각 */
  peak: number;
  peakTime: number;
}

/**
 * 영상 시간축 위의 차단 구간 목록. 점수가 임계값을 넘은 틱 t마다 [t-pre, t+post]를 넣고 겹치면 합친다.
 * 같은 영상 안에서는 탐색해도 유지한다 (되감아 다시 볼 때도 보호).
 */
export class ProtectionPlan {
  private videoId: string | null = null;
  private intervals: Interval[] = [];

  setVideo(videoId: string): void {
    if (videoId !== this.videoId) {
      this.videoId = videoId;
      this.intervals = [];
    }
  }

  clear(): void {
    this.intervals = [];
  }

  add(t: number, score: number, pre: number, post: number): void {
    const next: Interval = { start: t - pre, end: t + post, peak: score, peakTime: t };
    const out: Interval[] = [];
    for (const iv of this.intervals) {
      if (iv.end < next.start || iv.start > next.end) out.push(iv);
      else {
        next.start = Math.min(next.start, iv.start);
        next.end = Math.max(next.end, iv.end);
        if (iv.peak > next.peak) {
          next.peak = iv.peak;
          next.peakTime = iv.peakTime;
        }
      }
    }
    out.push(next);
    out.sort((a, b) => a.start - b.start);
    this.intervals = out;
  }

  activeAt(time: number): Interval | null {
    for (const iv of this.intervals) if (time >= iv.start && time < iv.end) return iv;
    return null;
  }

  /** time 이후 가장 가까운 구간 */
  nextAfter(time: number): Interval | null {
    for (const iv of this.intervals) if (iv.start >= time) return iv;
    return null;
  }

  get size(): number {
    return this.intervals.length;
  }

  list(): readonly Interval[] {
    return this.intervals;
  }
}
