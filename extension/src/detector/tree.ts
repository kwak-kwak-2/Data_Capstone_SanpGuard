import type { FeatureTick } from '../features/extractor.js';
import { compileFeature, type Compiled } from './expr.js';
import type { Detector } from './types.js';

/**
 * 트리 앙상블 모델 파일 형식 (tools/export_model.py 가 만든다).
 * sklearn HistGradientBoostingClassifier / GradientBoosting 계열을 그대로 옮길 수 있다.
 */
export interface TreeModelFile {
  format: 'snapguard-tree-ensemble/v1';
  name: string;
  /** 입력 피처 이름 (src/detector/expr.ts 문법). 학습 때 X 컬럼 순서와 같아야 한다 */
  features: string[];
  /** 원시 점수 = baseline + Σ tree leaf value */
  baseline: number;
  /** logistic이면 sigmoid(원시 점수), identity면 그대로 */
  link: 'logistic' | 'identity';
  /** 권장 임계값 (검증 데이터에서 고른 값) */
  threshold: number;
  /** 0이 기본. 1 이상이면 그만큼 뒤 틱의 피처까지 쓴다 */
  lookahead_ticks?: number;
  trees: {
    feature: number[];
    threshold: number[];
    left: number[];
    right: number[];
    value: number[];
    is_leaf: (0 | 1)[];
    missing_left: (0 | 1)[];
  }[];
  meta?: Record<string, unknown>;
}

export class TreeEnsembleDetector implements Detector {
  readonly name: string;
  readonly lookaheadTicks: number;
  readonly historyTicks: number;
  readonly defaultThreshold: number;
  private readonly getters: Compiled[];
  private readonly x: Float64Array;

  constructor(
    private readonly model: TreeModelFile,
    index: Readonly<Record<string, number>>,
  ) {
    if (model.format !== 'snapguard-tree-ensemble/v1') throw new Error('model-format');
    this.name = model.name;
    this.getters = model.features.map((f) => compileFeature(f, index));
    const future = Math.max(0, ...this.getters.map((g) => g.future));
    this.lookaheadTicks = Math.max(model.lookahead_ticks ?? 0, future);
    this.historyTicks = Math.max(1, ...this.getters.map((g) => g.past)) + this.lookaheadTicks + 1;
    this.defaultThreshold = model.threshold;
    this.x = new Float64Array(model.features.length);
    for (const t of model.trees) {
      if (t.feature.some((f, i) => !t.is_leaf[i] && (f < 0 || f >= model.features.length))) throw new Error('model-feature-index');
    }
  }

  score(history: readonly FeatureTick[]): number {
    const at = history.length - 1 - this.lookaheadTicks;
    for (let i = 0; i < this.getters.length; i++) this.x[i] = this.getters[i].get(history, at);
    return this.predict(this.x);
  }

  /** 테스트에서 sklearn predict_proba 와 비교할 때도 쓴다 */
  predict(x: ArrayLike<number>): number {
    let raw = this.model.baseline;
    for (const t of this.model.trees) {
      let node = 0;
      while (!t.is_leaf[node]) {
        const v = x[t.feature[node]];
        node = Number.isNaN(v) ? (t.missing_left[node] ? t.left[node] : t.right[node]) : v <= t.threshold[node] ? t.left[node] : t.right[node];
      }
      raw += t.value[node];
    }
    return this.model.link === 'logistic' ? 1 / (1 + Math.exp(-raw)) : raw;
  }
}
