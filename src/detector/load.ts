import { RuleDetector } from './rule.js';
import { TreeEnsembleDetector, type TreeModelFile } from './tree.js';
import type { Detector } from './types.js';

/**
 * static/models/model.json 내용 → 판정기. 파일이 없으면 임시 판정기.
 * 모델이 요구하는 피처를 확장이 계산하지 않으면 오류를 돌려준다 (조용히 0을 넣지 않음).
 * index: FeatureExtractor.index
 */
export function loadDetector(
  json: string | null,
  index: Readonly<Record<string, number>>,
): { detector: Detector; error: string | null } {
  const fallback = () => new RuleDetector(index);
  if (!json) return { detector: fallback(), error: null };
  try {
    const file = JSON.parse(json) as { format?: string };
    if (file.format === 'snapguard-rule/v0') return { detector: fallback(), error: null };
    return { detector: new TreeEnsembleDetector(file as TreeModelFile, index), error: null };
  } catch (e) {
    return { detector: fallback(), error: e instanceof Error ? e.message : 'model-load-failed' };
  }
}
