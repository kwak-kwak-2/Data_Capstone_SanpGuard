// 확장의 JS 피처 계산 == data_ETL.md 수식 파이썬 기준 구현(tools/reference_features.py)
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { FIX, f32, py, pythonHas, readCsv } from './helpers.mjs';
import { FeatureExtractor, toGray, SAMPLES_PER_TICK } from '../build/lib.mjs';

const ok = pythonHas('numpy', 'pandas');

test('ETL v1 18개 피처가 파이썬 기준 구현과 1e-9 이내로 같다', { skip: !ok && 'PYTHON에 numpy/pandas 필요' }, () => {
  const n = Number(py(['tests/make_fixtures.py', FIX]).trim());
  py(['tools/reference_features.py', '--audio', `${FIX}/audio.f32`, '--frames', `${FIX}/frames.rgb`, '--n', String(n), '--out', `${FIX}/ref.csv`]);
  const ref = readCsv(`${FIX}/ref.csv`);
  const audio = f32(`${FIX}/audio.f32`);
  const rgb = readFileSync(`${FIX}/frames.rgb`);
  const ex = new FeatureExtractor();
  let worst = { d: 0, name: '', t: 0 };
  for (let k = 0; k < n; k++) {
    const chunk = Float64Array.from(audio.subarray(k * SAMPLES_PER_TICK, (k + 1) * SAMPLES_PER_TICK), (v) => Math.max(-1, Math.min(1, v)));
    const gray = toGray(rgb.subarray(k * 160 * 90 * 3, (k + 1) * 160 * 90 * 3), 160, 90, 3);
    const tick = ex.push({ t: k * 0.5, audio: chunk, gray });
    ex.names.forEach((name, i) => {
      const a = tick.values[i], b = ref[k][name];
      const d = Math.abs(a - b) / Math.max(1, Math.abs(b));
      if (d > worst.d) worst = { d, name, t: k * 0.5 };
    });
  }
  assert.ok(worst.d < 1e-9, `최대 차이 ${worst.d} (${worst.name} @ ${worst.t}s)`);
  // 합성 데이터가 실제로 값을 움직였는지 (전부 0이면 테스트가 무의미)
  for (const name of ex.names) assert.ok(ref.some((r) => Math.abs(r[name]) > 1e-6), `${name} 가 합성 데이터에서 항상 0`);
});
