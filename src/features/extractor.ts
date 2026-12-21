import { WARMUP_TICKS } from '../shared/constants.js';
import { DEFAULT_GROUPS, type FeatureGroup, type TickInput } from './groups.js';

export interface FeatureTick {
  /** 격자 시각 (초, 0.5의 배수) */
  t: number;
  /** 이번 세션(탐색·영상 변경 후 리셋)에서 몇 번째 틱인지 */
  index: number;
  /** extractor.names 순서의 값 */
  values: Float64Array;
  /** 직전 기록이 다 쌓였는지. false면 학습 데이터와 값이 다를 수 있다 */
  warm: boolean;
}

/**
 * 피처 묶음(FeatureGroup)들을 차례로 돌려 틱 하나의 피처 벡터를 만든다.
 * 피처가 확정되지 않았으므로 묶음 단위로 추가·교체할 수 있게 했다. (src/features/groups.ts)
 */
export class FeatureExtractor {
  readonly names: readonly string[];
  readonly index: Readonly<Record<string, number>>;
  private count = 0;

  constructor(private readonly groups: readonly FeatureGroup[] = DEFAULT_GROUPS()) {
    const names = groups.flatMap((g) => g.names);
    const dup = names.find((n, i) => names.indexOf(n) !== i);
    if (dup) throw new Error(`duplicate-feature:${dup}`);
    this.names = names;
    this.index = Object.fromEntries(names.map((n, i) => [n, i]));
  }

  reset(): void {
    this.count = 0;
    for (const g of this.groups) g.reset();
  }

  push(input: TickInput): FeatureTick {
    const values = new Float64Array(this.names.length);
    let offset = 0;
    for (const g of this.groups) {
      g.push(input, values, offset);
      offset += g.names.length;
    }
    for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) values[i] = 0; // NaN·inf 금지
    const tick = { t: input.t, index: this.count, values, warm: this.count >= WARMUP_TICKS };
    this.count++;
    return tick;
  }
}
