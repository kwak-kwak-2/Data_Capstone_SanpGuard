import { ETL_V1_NAMES, NOISE_GATE_RMS } from '../shared/constants.js';
import { analyzeAudioChunk, spectralFlux } from './audio.js';
import { darkness, flowMag, visualShock } from './video.js';

/** 틱 하나에서 피처 계산에 쓸 수 있는 원재료 */
export interface TickInput {
  /** 격자 시각 (초) */
  t: number;
  /** 모노, [-1,1] 클리핑, 22,050Hz, [t, t+0.5) 11,025샘플 */
  audio: Float64Array;
  /** 160x90 BT.601 그레이 [0,1] (ffmpeg fps=2가 고르는 프레임) */
  gray: Float64Array;
}

/**
 * 피처 묶음. 새 피처를 넣으려면 이 인터페이스로 묶음을 하나 만들어 DEFAULT_GROUPS에 추가한다.
 * - names: 이 묶음이 내는 피처 이름 (학습 CSV 컬럼명과 같게)
 * - push: out[offset + i] 에 names[i] 값을 쓴다. 직전 틱 기록은 묶음이 직접 들고 있는다
 * - reset: 탐색·영상 변경 시 기록 초기화
 */
export interface FeatureGroup {
  readonly names: readonly string[];
  reset(): void;
  push(input: TickInput, out: Float64Array, offset: number): void;
}

const EWMA_FAST = 0.6;
const EWMA_SLOW = 0.15;
const SURGE_WINDOW = 10;

/**
 * data_ETL.md 18D 피처 (train_dataset_250.csv와 같은 정의).
 * pandas의 diff().fillna(0), shift(1).rolling(10,min_periods=1).mean(), ewm(adjust=False)를 틱 단위로 재현한다.
 */
export class EtlV1Group implements FeatureGroup {
  readonly names = ETL_V1_NAMES;
  private first = true;
  private rmsHist: number[] = [];
  private prevRms = 0;
  private prevRmsDeriv = 0;
  private fastRms = 0;
  private slowRms = 0;
  private prevSpec: Float64Array | null = null;
  private prevCentroid = 0;
  private prevGray: Float64Array | null = null;
  private prevFlow = 0;
  private prevDark = 0;
  private fastFlow = 0;
  private slowFlow = 0;

  reset(): void {
    this.first = true;
    this.rmsHist = [];
    this.prevSpec = null;
    this.prevGray = null;
  }

  push({ audio, gray }: TickInput, out: Float64Array, o: number): void {
    const a = analyzeAudioChunk(audio);
    const first = this.first;
    const rms = a.rms;
    const rmsDeriv = first ? 0 : rms - this.prevRms;
    const attack = first ? 0 : rmsDeriv - this.prevRmsDeriv;
    const surge = first ? 0 : Math.max(0, rms - this.rmsHist.reduce((s, x) => s + x, 0) / this.rmsHist.length);
    this.fastRms = first ? rms : EWMA_FAST * rms + (1 - EWMA_FAST) * this.fastRms;
    this.slowRms = first ? rms : EWMA_SLOW * rms + (1 - EWMA_SLOW) * this.slowRms;
    const flux = first || !this.prevSpec ? 0 : spectralFlux(a.specNorm, this.prevSpec);
    const slope = !first && rms >= NOISE_GATE_RMS && this.prevRms >= NOISE_GATE_RMS ? a.centroid - this.prevCentroid : 0;

    const dark = darkness(gray);
    const flow = first || !this.prevGray ? 0 : flowMag(gray, this.prevGray);
    const shock = first || !this.prevGray ? 0 : visualShock(gray, this.prevGray);
    this.fastFlow = first ? flow : EWMA_FAST * flow + (1 - EWMA_FAST) * this.fastFlow;
    this.slowFlow = first ? flow : EWMA_SLOW * flow + (1 - EWMA_SLOW) * this.slowFlow;

    // ETL_V1_NAMES 순서
    const v = [
      rms, surge, rmsDeriv, attack,
      a.sub_bass_ratio, a.bass_punch, a.hf_scream, a.hf_ratio,
      flux, a.spectral_flatness, slope, this.fastRms - this.slowRms,
      flow, first ? 0 : flow - this.prevFlow, shock, dark, first ? 0 : dark - this.prevDark, this.fastFlow - this.slowFlow,
    ];
    for (let i = 0; i < v.length; i++) out[o + i] = v[i];

    this.rmsHist.push(rms);
    if (this.rmsHist.length > SURGE_WINDOW) this.rmsHist.shift();
    this.prevRms = rms;
    this.prevRmsDeriv = rmsDeriv;
    this.prevSpec = a.specNorm;
    this.prevCentroid = a.centroid;
    this.prevGray = gray;
    this.prevFlow = flow;
    this.prevDark = dark;
    this.first = false;
  }
}

/**
 * 확장이 계산할 피처 묶음 목록. 피처가 확정되면 여기만 바꾼다.
 * 예) new EtlV1Group(), new MyColorGroup(), new SpectralBandsGroup([...])
 * 모델 파일의 features 이름은 이 묶음들이 낸 이름(+ expr.ts 파생 문법)에서 골라 쓴다.
 */
export const DEFAULT_GROUPS = (): FeatureGroup[] => [new EtlV1Group()];
