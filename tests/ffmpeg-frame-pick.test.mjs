// 학습 ETL의 ffmpeg fps=2 가 격자 시각 g에 어떤 원본 프레임을 고르는지 실제 ffmpeg로 확인한다.
// 확장(GridAssembler)은 "g+0.25초보다 앞선 마지막 프레임" 규칙을 쓴다 (FRAME_PICK_OFFSET).
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { FIX } from './helpers.mjs';
import { FRAME_PICK_OFFSET } from '../build/lib.mjs';

const hasFfmpeg = spawnSync('ffmpeg', ['-version']).status === 0;

for (const fps of ['24', '30000/1001', '25', '60']) {
  test(`ffmpeg fps=2 프레임 선택 규칙 (원본 ${fps}fps)`, { skip: !hasFfmpeg && 'ffmpeg 없음' }, () => {
    const rate = eval(fps);
    const n = Math.round(rate * 12);
    // 프레임 i의 밝기 = i % 250 인 무손실 영상 (합성)
    const raw = Buffer.alloc(n * 16 * 16 * 3);
    for (let i = 0; i < n; i++) raw.fill(i % 250, i * 768, (i + 1) * 768);
    const file = `${FIX}/pick_${fps.replace('/', '_')}.nut`;
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '16x16', '-r', fps, '-i', 'pipe:0', '-c:v', 'rawvideo', file], { input: raw });
    const out = execFileSync('ffmpeg', ['-nostdin', '-loglevel', 'error', '-i', file, '-an', '-vf', 'fps=2', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'], { maxBuffer: 1 << 26 });
    const picked = [];
    for (let k = 0; k < out.length / 768; k++) picked.push(out[k * 768]);
    let mismatch = 0;
    picked.forEach((v, k) => {
      const g = k * 0.5;
      const expect = (Math.ceil((g + FRAME_PICK_OFFSET) * rate - 1e-6) - 1) % 250;
      if (v !== expect) mismatch++;
    });
    assert.equal(mismatch, 0, `격자 ${picked.length}개 중 ${mismatch}개 불일치: ${picked.slice(0, 8)}`);
  });
}
