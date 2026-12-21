import { BANDS, HOP_LENGTH, NOISE_GATE_RMS, N_FFT, N_SUBFRAMES, SAMPLES_PER_TICK, SAMPLE_RATE } from '../shared/constants.js';
import { RealFFT } from './fft.js';

const BINS = N_FFT / 2 + 1;
/** 주기적 Hann (np.hanning 아님) */
const HANN = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 * (1 - Math.cos((2 * Math.PI * i) / N_FFT)));
/** np.fft.rfftfreq(2048, 1/22050) */
const FREQS = Float64Array.from({ length: BINS }, (_, k) => (k * SAMPLE_RATE) / N_FFT);
const bandBins = ([lo, hi]: readonly [number, number]) => {
  const bins: number[] = [];
  for (let k = 0; k < BINS; k++) if (FREQS[k] >= lo && FREQS[k] <= hi) bins.push(k);
  return Uint16Array.from(bins);
};
const SUB = bandBins(BANDS.subBass);
const BASS = bandBins(BANDS.bass);
const HF = bandBins(BANDS.hf);
const fft = new RealFFT(N_FFT);

/** 0.5초 청크 하나에서 바로 계산되는 값 (직전 청크가 필요 없는 것). */
export interface AudioChunkResult {
  rms: number;
  sub_bass_ratio: number;
  bass_punch: number;
  hf_scream: number;
  hf_ratio: number;
  spectral_flatness: number;
  centroid: number;
  /** spectral_flux 계산용: 정규화된 magnitude 스펙트럼 (무음이면 0 벡터) */
  specNorm: Float64Array;
}

const sumBins = (p: Float64Array, bins: Uint16Array) => {
  let s = 0;
  for (let i = 0; i < bins.length; i++) s += p[bins[i]];
  return s;
};

/** chunk: 모노, [-1,1]로 클리핑된 float64 11,025샘플 */
export function analyzeAudioChunk(chunk: Float64Array): AudioChunkResult {
  if (chunk.length !== SAMPLES_PER_TICK) throw new Error('audio-chunk-length');
  const power = new Float64Array(BINS);
  const powerMean = new Float64Array(BINS);
  let rms = 0;
  let subRatioSum = 0;
  let hfRatioSum = 0;
  let bassMax = 0;
  let hfMax = 0;
  for (let t = 0; t < N_SUBFRAMES; t++) {
    const start = t * HOP_LENGTH;
    let sq = 0;
    for (let i = 0; i < N_FFT; i++) sq += chunk[start + i] * chunk[start + i];
    const subRms = Math.sqrt(sq / N_FFT);
    if (subRms > rms) rms = subRms;

    fft.power(chunk, start, HANN, power);
    let total = 0;
    for (let k = 0; k < BINS; k++) {
      power[k] /= N_FFT;
      total += power[k];
      powerMean[k] += power[k];
    }
    const gated = subRms >= NOISE_GATE_RMS && total > 0;
    if (gated) {
      subRatioSum += sumBins(power, SUB) / (total + 1e-12);
      hfRatioSum += sumBins(power, HF) / (total + 1e-12);
    }
    const bassMean = sumBins(power, BASS) / BASS.length;
    const hfMean = sumBins(power, HF) / HF.length;
    if (t === 0 || bassMean > bassMax) bassMax = bassMean;
    if (t === 0 || hfMean > hfMax) hfMax = hfMean;
  }

  let logSum = 0;
  let pmSum = 0;
  let normSq = 0;
  let magSum = 0;
  let weighted = 0;
  const mag = new Float64Array(BINS);
  for (let k = 0; k < BINS; k++) {
    powerMean[k] /= N_SUBFRAMES;
    logSum += Math.log(powerMean[k] + 1e-12);
    pmSum += powerMean[k];
    mag[k] = Math.sqrt(powerMean[k]);
    normSq += mag[k] * mag[k];
    magSum += mag[k];
    weighted += FREQS[k] * mag[k];
  }
  const norm = Math.sqrt(normSq);
  const specNorm = new Float64Array(BINS);
  if (!(rms < NOISE_GATE_RMS || norm <= 0)) for (let k = 0; k < BINS; k++) specNorm[k] = mag[k] / (norm + 1e-12);
  const centroid = rms < NOISE_GATE_RMS || magSum <= 0 ? 0 : weighted / (magSum + 1e-12) / (SAMPLE_RATE / 2);

  return {
    rms,
    sub_bass_ratio: subRatioSum / N_SUBFRAMES,
    bass_punch: Math.sqrt(bassMax),
    hf_scream: Math.sqrt(hfMax),
    hf_ratio: hfRatioSum / N_SUBFRAMES,
    spectral_flatness: Math.exp(logSum / BINS) / (pmSum / BINS + 1e-8),
    centroid,
    specNorm,
  };
}

/** 양의 변화량 L2 norm: ||max(0, cur - prev)|| */
export function spectralFlux(cur: Float64Array, prev: Float64Array): number {
  let s = 0;
  for (let k = 0; k < cur.length; k++) {
    const d = cur[k] - prev[k];
    if (d > 0) s += d * d;
  }
  return Math.sqrt(s);
}
