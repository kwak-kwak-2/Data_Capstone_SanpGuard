// media-pipeline 구간(격자와 무관한 시작, 0.1초 겹침, 48k→22.05k 리샘플 후) → 0.5초 격자 틱
import test from 'node:test';
import assert from 'node:assert/strict';
import { GridAssembler, SAMPLE_RATE, SAMPLES_PER_TICK } from '../build/lib.mjs';

const FPS = 29.97;
const SIG_SECONDS = 30;
// 시각 x(초)의 오디오 값: 위치를 알 수 있는 결정적 신호
const signal = Float32Array.from({ length: SIG_SECONDS * SAMPLE_RATE }, (_, i) => Math.sin(i * 0.013) * 0.5 + ((i % 97) - 48) / 400);
const frameValue = (i) => i % 256;

function windowAt(start, len, epoch = 1, channels = 2) {
  const s0 = Math.round(start * SAMPLE_RATE);
  const n = Math.round(len * SAMPLE_RATE);
  const mono = signal.subarray(s0, s0 + n);
  const planes = Array.from({ length: channels }, () => Float32Array.from(mono));
  const frames = [];
  for (let i = Math.ceil(start * FPS - 1e-9); i / FPS < start + len - 1e-9; i++) {
    frames.push({ timestamp: i / FPS, width: 160, height: 90, rgba: new Uint8ClampedArray(160 * 90 * 4).fill(frameValue(i)) });
  }
  return { epoch, start: frames[0].timestamp, end: start + len, frames, audio: { start, sampleRate: SAMPLE_RATE, channels, planes } };
}

test('겹치는 구간들을 이어 붙여 격자 틱 오디오가 원본과 같다', () => {
  const asm = new GridAssembler();
  const ticks = [];
  for (let s = 3.137; s < 25; s += 1.9) {
    const w = windowAt(s, 2.0);
    ticks.push(...asm.push(w).ticks);
  }
  assert.ok(ticks.length >= 40, `틱 ${ticks.length}개`);
  for (let i = 0; i < ticks.length; i++) {
    const tk = ticks[i];
    assert.equal(tk.t * 2, Math.round(tk.t * 2), '격자 시각');
    if (i) assert.equal(tk.t, ticks[i - 1].t + 0.5, '빠진 틱 없음');
    const s0 = Math.round(tk.t * SAMPLE_RATE);
    for (const j of [0, 1, 5000, SAMPLES_PER_TICK - 1]) assert.ok(Math.abs(tk.audio[j] - signal[s0 + j]) < 1e-6, `오디오 위치 t=${tk.t} j=${j}`);
    // 프레임 규칙: g+0.25초보다 앞선 마지막 프레임
    const expect = Math.ceil((tk.t + 0.25) * FPS - 1e-6) - 1;
    assert.ok(Math.abs(tk.frameTime - expect / FPS) < 1e-6, `프레임 t=${tk.t}: ${tk.frameTime} vs ${expect / FPS}`);
  }
  assert.ok(ticks[0].t >= 3.5 - 1e-9);
});

test('epoch가 바뀌거나(탐색) 구간이 끊기면 restarted=true', () => {
  const asm = new GridAssembler();
  assert.equal(asm.push(windowAt(1.0, 2.0, 1)).restarted, true);
  assert.equal(asm.push(windowAt(2.9, 2.0, 1)).restarted, false);
  assert.equal(asm.push(windowAt(10.0, 2.0, 1)).restarted, true, '끊김');
  assert.equal(asm.push(windowAt(11.9, 2.0, 2)).restarted, true, 'epoch 변경');
});

test('스테레오는 평균, [-1,1] 클리핑', () => {
  const asm = new GridAssembler();
  const w = windowAt(0, 2.0, 1, 2);
  w.audio.planes[0].fill(1.5);
  w.audio.planes[1].fill(0.1);
  const { ticks } = asm.push(w);
  assert.ok(Math.abs(ticks[0].audio[10] - 0.8) < 1e-6);
  w.audio.planes[1].fill(1.5);
  const asm2 = new GridAssembler();
  assert.equal(asm2.push(w).ticks[0].audio[10], 1);
});
