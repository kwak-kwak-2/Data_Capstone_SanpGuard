import type { FeatureTick } from '../features/extractor.js';

/**
 * 모델 입력 피처 이름 문법. 기본 18개 외에 파생 피처를 모델 파일에 이름으로 적을 수 있다.
 *
 *   rms                       기본 피처 (현재 틱)
 *   rms@-2                    2틱(1초) 전 값.  @+1 은 1틱 뒤 값 (lookahead 필요)
 *   abs(darkness_deriv)       절댓값
 *   rms_surge*visual_shock    곱
 *   contrast(rms,3,5)         현재 값 − (3~5틱 전 평균)   = 직전 1.5~2.5초 대비
 *   mean(rms,-4,0)            -4~0틱 평균
 *   max(visual_shock,-2,2)    -2~+2틱 최댓값
 *
 * 지원하지 않는 이름이 있으면 모델 로드 시점에 오류를 낸다 (조용히 0을 넣지 않음).
 */
export type Getter = (h: readonly FeatureTick[], at: number) => number;
export interface Compiled {
  get: Getter;
  /** 필요한 가장 먼 과거 틱 수 */
  past: number;
  /** 필요한 가장 먼 미래 틱 수 */
  future: number;
}

const val = (h: readonly FeatureTick[], i: number, f: number) => (i >= 0 && i < h.length ? h[i].values[f] : 0);

/** index: 확장이 계산하는 피처 이름 → 위치 (FeatureExtractor.index) */
export function compileFeature(expr: string, index: Readonly<Record<string, number>>): Compiled {
  const base = (name: string): number => {
    const f = index[name];
    if (f === undefined) throw new Error(`unknown-feature:${name}`);
    return f;
  };
  const s = expr.replace(/\s+/g, '');
  let m: RegExpMatchArray | null;
  if ((m = s.match(/^abs\((.+)\)$/))) {
    const inner = compileFeature(m[1], index);
    return { ...inner, get: (h, at) => Math.abs(inner.get(h, at)) };
  }
  if ((m = s.match(/^contrast\(([a-z_]+),(\d+),(\d+)\)$/))) {
    const f = base(m[1]), a = +m[2], b = +m[3];
    if (a > b || a < 1) throw new Error(`bad-contrast:${expr}`);
    return {
      past: b,
      future: 0,
      get: (h, at) => {
        let s2 = 0;
        for (let k = a; k <= b; k++) s2 += val(h, at - k, f);
        return val(h, at, f) - s2 / (b - a + 1);
      },
    };
  }
  if ((m = s.match(/^(mean|max|min)\(([a-z_]+),(-?\d+),(-?\d+)\)$/))) {
    const op = m[1], f = base(m[2]), a = +m[3], b = +m[4];
    if (a > b) throw new Error(`bad-range:${expr}`);
    return {
      past: Math.max(0, -a),
      future: Math.max(0, b),
      get: (h, at) => {
        let acc = op === 'max' ? -Infinity : op === 'min' ? Infinity : 0;
        for (let k = a; k <= b; k++) {
          const v = val(h, at + k, f);
          acc = op === 'max' ? Math.max(acc, v) : op === 'min' ? Math.min(acc, v) : acc + v;
        }
        return op === 'mean' ? acc / (b - a + 1) : acc;
      },
    };
  }
  if (s.includes('*')) {
    const parts = s.split('*').map((p) => compileFeature(p, index));
    return {
      past: Math.max(...parts.map((p) => p.past)),
      future: Math.max(...parts.map((p) => p.future)),
      get: (h, at) => parts.reduce((p, c) => p * c.get(h, at), 1),
    };
  }
  if ((m = s.match(/^([a-z_]+)@([+-]\d+)$/))) {
    const f = base(m[1]), off = +m[2];
    return { past: Math.max(0, -off), future: Math.max(0, off), get: (h, at) => val(h, at + off, f) };
  }
  const f = base(s);
  return { past: 0, future: 0, get: (h, at) => val(h, at, f) };
}
