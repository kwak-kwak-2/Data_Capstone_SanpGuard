import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync } from 'node:fs';

export const FIX = 'tests/.fixtures';
mkdirSync(FIX, { recursive: true });

/** numpy+pandas(+sklearn)가 있는 파이썬. PYTHON=/path/to/python 으로 지정 */
export const PY = process.env.PYTHON ?? 'python3';
export function pythonHas(...mods) {
  return spawnSync(PY, ['-c', mods.map((m) => `import ${m}`).join(';')]).status === 0;
}
export const py = (args) => execFileSync(PY, args, { encoding: 'utf8', maxBuffer: 1 << 28 });

export function readCsv(path) {
  const [head, ...rows] = readFileSync(path, 'utf8').trim().split('\n');
  const cols = head.split(',');
  return rows.map((r) => Object.fromEntries(r.split(',').map((v, i) => [cols[i], Number(v)])));
}

export function f32(path) {
  const b = readFileSync(path);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
