import type { FeatureTick } from '../features/extractor.js';
import type { Detector } from './types.js';

/**
 * 임시 판정기. 민재 모델이 오기 전까지 확장 전체 흐름(버퍼 → 피처 → 판정 → 차단)을 확인하는 용도.
 * "소리가 직전 5초보다 갑자기 커짐" AND "화면이 급변(컷·움직임·밝기)" 이면 점수가 오른다.
 * 성능은 기대하지 않는다. ETL v1 묶음의 피처가 있어야 동작한다.
 */
export class RuleDetector implements Detector {
  readonly name = 'rule-v0 (임시)';
  readonly lookaheadTicks = 0;
  readonly historyTicks = 1;
  readonly defaultThreshold = 0.5;
  private readonly f: Record<'rms_surge' | 'visual_shock' | 'darkness_deriv' | 'flow_deriv', number>;

  constructor(index: Readonly<Record<string, number>>) {
    const need = ['rms_surge', 'visual_shock', 'darkness_deriv', 'flow_deriv'] as const;
    for (const n of need) if (index[n] === undefined) throw new Error(`rule-needs:${n}`);
    this.f = Object.fromEntries(need.map((n) => [n, index[n]])) as RuleDetector['f'];
  }

  score(history: readonly FeatureTick[]): number {
    const v = history[history.length - 1].values;
    const f = this.f;
    const audio = Math.min(1, v[f.rms_surge] / 0.12);
    const visual = Math.min(1, Math.max(v[f.visual_shock] / 0.15, Math.abs(v[f.darkness_deriv]) / 0.12, v[f.flow_deriv] / 2.5));
    return Math.sqrt(audio * visual);
  }
}
