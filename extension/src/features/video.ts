import { BLOCK_SAD_THRESHOLD, BLOCK_SIZE, FRAME_HEIGHT, FRAME_WIDTH, SEARCH_RANGE } from '../shared/constants.js';

const W = FRAME_WIDTH;
const H = FRAME_HEIGHT;

/**
 * RGBA(또는 RGB) → 160x90 BT.601 그레이 [0,1].
 * 입력이 160x90이 아니면(16:9가 아닌 영상) ffmpeg scale=160:90 처럼 늘려서 bilinear로 맞춘다.
 */
export function toGray(pixels: ArrayLike<number>, width: number, height: number, channels = 4): Float64Array {
  const gray = new Float64Array(W * H);
  const lum = (i: number) => (0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]) / 255;
  if (width === W && height === H) {
    for (let p = 0; p < W * H; p++) gray[p] = lum(p * channels);
    return gray;
  }
  const sx = width / W;
  const sy = height / H;
  for (let y = 0; y < H; y++) {
    const fy = Math.min(height - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy), y1 = Math.min(height - 1, y0 + 1), wy = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(width - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx), x1 = Math.min(width - 1, x0 + 1), wx = fx - x0;
      const at = (yy: number, xx: number) => lum((yy * width + xx) * channels);
      gray[y * W + x] =
        (1 - wy) * ((1 - wx) * at(y0, x0) + wx * at(y0, x1)) + wy * ((1 - wx) * at(y1, x0) + wx * at(y1, x1));
    }
  }
  return gray;
}

export function darkness(gray: Float64Array): number {
  let s = 0;
  for (let i = 0; i < gray.length; i++) s += gray[i];
  return 1 - s / gray.length;
}

export function visualShock(cur: Float64Array, prev: Float64Array): number {
  let s = 0;
  for (let i = 0; i < cur.length; i++) s += Math.abs(cur[i] - prev[i]);
  return s / cur.length;
}

/** (sqrt(dy²+dx²), dy, dx) 오름차순, (0,0) 제외 */
const OFFSETS: [number, number, number][] = [];
for (let dy = -SEARCH_RANGE; dy <= SEARCH_RANGE; dy++)
  for (let dx = -SEARCH_RANGE; dx <= SEARCH_RANGE; dx++)
    if (dy !== 0 || dx !== 0) OFFSETS.push([Math.sqrt(dy * dy + dx * dx), dy, dx]);
OFFSETS.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);

const Y0S: number[] = [];
for (let y = SEARCH_RANGE; y + BLOCK_SIZE + SEARCH_RANGE <= H; y += BLOCK_SIZE) Y0S.push(y); // 4..76 → 10개
const X0S: number[] = [];
for (let x = SEARCH_RANGE; x + BLOCK_SIZE + SEARCH_RANGE <= W; x += BLOCK_SIZE) X0S.push(x); // 4..148 → 19개

function sad(cur: Float64Array, prev: Float64Array, y0: number, x0: number, dy: number, dx: number): number {
  let s = 0;
  for (let y = 0; y < BLOCK_SIZE; y++) {
    const c = (y0 + y) * W + x0;
    const p = (y0 + y + dy) * W + x0 + dx;
    for (let x = 0; x < BLOCK_SIZE; x++) s += Math.abs(cur[c + x] - prev[p + x]);
  }
  return s;
}

/** 블록 매칭 평균 이동량. 정지 대비 SAD가 0.32 이상 줄어야 이동으로 인정. */
export function flowMag(cur: Float64Array, prev: Float64Array): number {
  let total = 0;
  for (const y0 of Y0S) {
    for (const x0 of X0S) {
      let bestSad = sad(cur, prev, y0, x0, 0, 0) - BLOCK_SAD_THRESHOLD;
      let bestMag = 0;
      for (const [mag, dy, dx] of OFFSETS) {
        const s = sad(cur, prev, y0, x0, dy, dx);
        if (s < bestSad - 1e-9) {
          bestSad = s;
          bestMag = mag;
        }
      }
      total += bestMag;
    }
  }
  return total / (Y0S.length * X0S.length);
}

export const BLOCK_COUNT = Y0S.length * X0S.length;
