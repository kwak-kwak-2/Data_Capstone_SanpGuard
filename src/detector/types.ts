import type { FeatureTick } from '../features/extractor.js';

/**
 * 점프스케어 판정기. 민재 모델(보고 판정)은 이 인터페이스 뒤에 들어간다.
 *
 * - 틱(0.5초)마다 history 끝에 새 틱이 붙은 뒤 score()가 불린다.
 * - lookaheadTicks = L 이면 history[history.length-1-L] 틱의 점수를 낸다.
 *   (그 틱 이후 L틱(=L*0.5초)의 피처도 쓸 수 있다는 뜻. 대신 판정이 L*0.5초 늦어진다.)
 * - 반환값: 0~1 점수. 확장은 threshold 이상인 틱을 점프스케어 시점으로 본다.
 */
export interface Detector {
  readonly name: string;
  readonly lookaheadTicks: number;
  /** 판정에 필요한 과거 틱 수 (history는 최소 이만큼 유지됨) */
  readonly historyTicks: number;
  /** 모델이 권장하는 기본 임계값 */
  readonly defaultThreshold: number;
  score(history: readonly FeatureTick[]): number;
}
