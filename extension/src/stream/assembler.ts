import { FRAME_PICK_OFFSET, SAMPLES_PER_TICK, SAMPLE_RATE, TICK_SECONDS } from '../shared/constants.js';
import { toGray } from '../features/video.js';

/** media-pipeline AnalysisWindow 중 여기서 쓰는 부분 */
export interface WindowInput {
  epoch: number;
  start: number;
  end: number;
  frames: { timestamp: number; width: number; height: number; rgba: Uint8ClampedArray }[];
  audio: { start: number; sampleRate: number; channels: number; planes: Float32Array[] };
}

export interface GridTick {
  /** 격자 시각 (초) */
  t: number;
  /** 모노·클리핑된 [t, t+0.5) 오디오 11,025샘플 */
  audio: Float64Array;
  /** 학습 때 ffmpeg fps=2가 골랐을 프레임의 160x90 그레이 */
  gray: Float64Array;
  /** 고른 프레임의 실제 타임스탬프 (디버그용) */
  frameTime: number;
  /** 고른 프레임 원본 (캡처 크기 RGBA). 로컬 서버로 보낼 때 쓴다 */
  frame: { width: number; height: number; rgba: Uint8ClampedArray };
}

const EPS = 1e-6;
/** 프레임 사이 간격이 이보다 크면 끊긴 것으로 본다 */
const MAX_FRAME_GAP = 0.5;

/**
 * media-pipeline이 주는 구간(시작 시각이 격자와 무관, 조금씩 겹침)을
 * 학습 데이터와 같은 0.5초 격자 틱으로 바꾼다.
 */
export class GridAssembler {
  private epoch = -1;
  /** 오디오 버퍼: 절대 샘플 번호 bufStart부터 */
  private buf = new Float64Array(0);
  private bufStart = 0;
  private bufLen = 0;
  private frames: { ts: number; width: number; height: number; rgba: Uint8ClampedArray }[] = [];
  /** 프레임이 확인된 마지막 시각 (구간 end) */
  private frameCover = -Infinity;
  private nextTick = -1;
  /** 끊김 등으로 이어서 처리할 수 없어 다시 시작했는지 */
  discontinuities = 0;

  reset(epoch = -1): void {
    this.epoch = epoch;
    this.buf = new Float64Array(0);
    this.bufLen = 0;
    this.frames = [];
    this.frameCover = -Infinity;
    this.nextTick = -1;
  }

  /** 새 구간을 넣고, 이번에 완성된 틱들을 순서대로 돌려준다. restarted=true면 피처 기록도 리셋해야 한다. */
  push(w: WindowInput): { ticks: GridTick[]; restarted: boolean } {
    let restarted = false;
    if (w.epoch !== this.epoch) {
      this.reset(w.epoch);
      restarted = true;
    }
    if (w.audio.sampleRate !== SAMPLE_RATE) throw new Error('assembler-sample-rate');

    // 1) 오디오: 모노 평균 → 클리핑 → 절대 샘플 위치에 이어 붙이기
    const n = w.audio.planes[0]?.length ?? 0;
    const s0 = Math.round(w.audio.start * SAMPLE_RATE);
    if (this.bufLen > 0 && s0 > this.bufStart + this.bufLen + 1) {
      // 앞 구간과 이어지지 않음 → 처음부터 다시
      this.reset(w.epoch);
      restarted = true;
      this.discontinuities++;
    }
    if (this.bufLen === 0) this.bufStart = s0;
    const skip = Math.max(0, this.bufStart + this.bufLen - s0);
    if (n > skip) {
      this.ensure(this.bufLen + n - skip);
      const ch = w.audio.planes.length;
      for (let i = skip; i < n; i++) {
        let v = 0;
        for (let c = 0; c < ch; c++) v += w.audio.planes[c][i];
        v /= ch;
        this.buf[this.bufLen++] = v > 1 ? 1 : v < -1 ? -1 : v;
      }
    }

    // 2) 프레임
    for (const f of w.frames) {
      const last = this.frames.at(-1);
      if (last && f.timestamp <= last.ts + EPS) continue; // 겹친 부분
      if (last && f.timestamp - last.ts > MAX_FRAME_GAP) {
        this.discontinuities++;
      }
      this.frames.push({ ts: f.timestamp, width: f.width, height: f.height, rgba: f.rgba });
    }
    this.frameCover = Math.max(this.frameCover, w.end);

    // 3) 완성된 틱 꺼내기
    if (this.nextTick < 0) this.nextTick = Math.ceil(this.bufStart / SAMPLES_PER_TICK - EPS);
    const ticks: GridTick[] = [];
    for (;;) {
      const k = this.nextTick;
      const g = k * TICK_SECONDS;
      const a0 = k * SAMPLES_PER_TICK - this.bufStart;
      if (a0 + SAMPLES_PER_TICK > this.bufLen) break; // 오디오 부족
      if (this.frameCover < g + FRAME_PICK_OFFSET - EPS) break; // 이 틱에 쓸 프레임이 아직 확정 안 됨
      const frame = this.pickFrame(g);
      if (!frame) {
        this.nextTick++;
        continue;
      }
      ticks.push({
        t: g,
        audio: this.buf.slice(a0, a0 + SAMPLES_PER_TICK),
        gray: toGray(frame.rgba, frame.width, frame.height),
        frameTime: frame.ts,
        frame: { width: frame.width, height: frame.height, rgba: frame.rgba },
      });
      this.nextTick++;
    }
    this.trim();
    return { ticks, restarted };
  }

  /** g+0.25초보다 앞선 마지막 프레임 (ffmpeg fps=2, round=near) */
  private pickFrame(g: number) {
    let pick: (typeof this.frames)[number] | undefined;
    for (const f of this.frames) {
      if (f.ts < g + FRAME_PICK_OFFSET - EPS) pick = f;
      else break;
    }
    return pick;
  }

  private ensure(len: number): void {
    if (len <= this.buf.length) return;
    const next = new Float64Array(Math.max(len, this.buf.length * 2, SAMPLES_PER_TICK * 4));
    next.set(this.buf.subarray(0, this.bufLen));
    this.buf = next;
  }

  /** 다음 틱 이전 데이터는 버린다 (메모리 유지) */
  private trim(): void {
    const keepFrom = this.nextTick * SAMPLES_PER_TICK - this.bufStart;
    if (keepFrom > SAMPLES_PER_TICK * 2) {
      this.buf.copyWithin(0, keepFrom, this.bufLen);
      this.bufLen -= keepFrom;
      this.bufStart += keepFrom;
    }
    const g = this.nextTick * TICK_SECONDS;
    // 다음 틱이 고를 수 있는 프레임 중 가장 이른 것 하나는 남긴다
    let firstNeeded = 0;
    for (let i = 0; i < this.frames.length; i++) if (this.frames[i].ts < g - EPS) firstNeeded = i;
    if (firstNeeded > 0) this.frames.splice(0, firstNeeded);
  }
}
