// tools/export_model.py 로 내보낸 sklearn 모델을 확장(JS)에서 계산하면 predict_proba 와 같은가
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { FIX, py, pythonHas } from './helpers.mjs';
import { TreeEnsembleDetector, compileFeature, loadDetector, ProtectionPlan, ETL_V1_NAMES } from '../build/lib.mjs';

const ok = pythonHas('numpy', 'sklearn');
const INDEX = Object.fromEntries(ETL_V1_NAMES.map((n, i) => [n, i]));

const script = `
import sys, json, numpy as np
sys.path.insert(0, 'tools')
import export_model
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier, RandomForestClassifier
rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 18)); X[rng.random(X.shape) < 0.02] = np.nan
y = ((np.nan_to_num(X[:, 1]) * 2 + np.nan_to_num(X[:, 14]) - np.nan_to_num(X[:, 3]) ** 2 + rng.normal(0, .5, 3000)) > 1).astype(int)
Xt = rng.normal(size=(400, 18)); Xt[rng.random(Xt.shape) < 0.05] = np.nan
names = ${JSON.stringify(ETL_V1_NAMES)}
out = {}
for name, m in [('hgb', HistGradientBoostingClassifier(max_iter=60, random_state=0)),
                ('gb', GradientBoostingClassifier(n_estimators=40, random_state=0)),
                ('rf', RandomForestClassifier(n_estimators=20, max_depth=8, random_state=0))]:
    Xf, Xtf = (X, Xt) if name == 'hgb' else (np.nan_to_num(X), np.nan_to_num(Xt))
    m.fit(Xf, y)
    export_model.export(m, names, 0.5, name, '${FIX}/model_' + name + '.json')
    out[name] = dict(X=np.where(np.isnan(Xtf), None, Xtf).tolist(), p=m.predict_proba(Xtf)[:, 1].tolist())
json.dump(out, open('${FIX}/model_expect.json', 'w'))
`;

test('HGB / GradientBoosting / RandomForest 내보내기 → JS 예측이 sklearn과 같다', { skip: !ok && 'PYTHON에 sklearn 필요' }, () => {
  writeFileSync(`${FIX}/make_models.py`, script);
  py([`${FIX}/make_models.py`]);
  const expect = JSON.parse(readFileSync(`${FIX}/model_expect.json`, 'utf8'));
  for (const name of ['hgb', 'gb', 'rf']) {
    const det = new TreeEnsembleDetector(JSON.parse(readFileSync(`${FIX}/model_${name}.json`, 'utf8')), INDEX);
    let worst = 0;
    expect[name].X.forEach((row, i) => {
      const x = row.map((v) => (v === null ? NaN : v));
      worst = Math.max(worst, Math.abs(det.predict(x) - expect[name].p[i]));
    });
    assert.ok(worst < 1e-9, `${name} 최대 차이 ${worst}`);
  }
});

test('파생 피처 문법', () => {
  const h = [0, 1, 2, 3, 4, 5, 6].map((t) => ({ t: t * 0.5, index: t, warm: true, values: Float64Array.from(ETL_V1_NAMES, (_, i) => (i === 0 ? t * 10 : i === 16 ? -t : 1)) }));
  const at = 6;
  assert.equal(compileFeature('rms', INDEX).get(h, at), 60);
  assert.equal(compileFeature('rms@-2', INDEX).get(h, at), 40);
  assert.equal(compileFeature('abs(darkness_deriv)', INDEX).get(h, at), 6);
  assert.equal(compileFeature('rms*darkness_deriv', INDEX).get(h, at), -360);
  assert.equal(compileFeature('contrast(rms,3,5)', INDEX).get(h, at), 60 - 20);
  assert.equal(compileFeature('mean(rms,-2,0)', INDEX).get(h, at), 50);
  assert.equal(compileFeature('max(rms,-1,1)', INDEX).future, 1);
  assert.throws(() => compileFeature('yamnet_scream', INDEX), /unknown-feature/);
});

test('모델이 확장에 없는 피처를 요구하면 오류를 내고 임시 판정기로 돌아간다', () => {
  const bad = JSON.stringify({ format: 'snapguard-tree-ensemble/v1', name: 'x', features: ['clap_scream'], baseline: 0, link: 'logistic', threshold: 0.5, trees: [] });
  const r = loadDetector(bad, INDEX);
  assert.match(r.error, /unknown-feature:clap_scream/);
  assert.match(r.detector.name, /rule/);
});

test('차단 구간은 겹치면 합치고, 다른 영상이면 비운다', () => {
  const p = new ProtectionPlan();
  p.setVideo('a');
  p.add(10, 0.6, 1, 1.5);
  p.add(11, 0.9, 1, 1.5);
  p.add(20, 0.7, 1, 1.5);
  assert.equal(p.size, 2);
  assert.deepEqual([p.list()[0].start, p.list()[0].end, p.list()[0].peakTime], [9, 12.5, 11]);
  assert.ok(p.activeAt(9.2) && !p.activeAt(8.9) && !p.activeAt(12.6));
  p.setVideo('b');
  assert.equal(p.size, 0);
});
