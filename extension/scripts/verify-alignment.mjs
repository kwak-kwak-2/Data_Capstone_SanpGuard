// 선행 버퍼에서 미리 꺼낸 장면·소리가 "재생이 그 시각에 왔을 때 실제로 나오는 것"과 같은지 검증한다.
//
//   영상: 확장이 미리 디코딩한 프레임(타임스탬프 ts)  vs  <video>가 실제로 화면에 낸 프레임
//         (requestVideoFrameCallback의 mediaTime, 캔버스로 같은 160x90 흑백으로 축소)
//         → 같은 시각끼리 픽셀 상관계수, 시간 어긋남(offset) 탐색, "보이기 전에 꺼냈는지" 확인
//   소리: 확장이 미리 꺼낸 PCM의 10ms 크기 곡선  vs  video.captureStream()으로 들은 실제 재생 소리
//         → 상호상관으로 시간 어긋남 추정
//
// 모든 데이터는 페이지 메모리 안에서만 비교하고 숫자 결과만 출력한다. 영상·소리는 저장하지 않는다.
// 사용: npm run build && node scripts/verify-alignment.mjs [videoId] [첫 재생 초] [탐색 위치 초] [탐색 후 재생 초]
import { chromium } from 'playwright';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const videoId = process.argv[2] ?? 'Y-rmzh0PI3c';
const firstSeconds = Number(process.argv[3] ?? 40);
const seekTo = Number(process.argv[4] ?? 150);
const afterSeekSeconds = Number(process.argv[5] ?? 40);
const extension = resolve('dist');
const noExt = process.env.NOEXT === '1'; // 비교용: 확장 없이 같은 동작 (재생 오류가 확장 때문인지 확인)
const profile = await mkdtemp(join(tmpdir(), 'snapguard-verify-'));

// 페이지(MAIN world)에서 실행되는 수집기
function collector() {
  let W = 0, H = 0; // 확장이 꺼낸 프레임 크기에 맞춘다 (화면비를 지키므로 160x90이 아닐 수 있다)
  const S = (window.__sgv = { cap: [], real: [], capEnv: new Map(), realEnv: new Map(), windows: 0, errors: [] });
  const gray = (rgba, n) => {
    const g = new Uint8Array(n);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]) | 0;
    return g;
  };
  const video = () => document.querySelector('video.html5-main-video') ?? document.querySelector('video');

  // ① 확장이 선행 버퍼에서 꺼낸 것
  window.__snapguardVerify = (w) => {
    S.windows++;
    const v = video();
    const at = { media: v?.currentTime ?? NaN, wall: performance.now() };
    for (const f of w.frames) {
      if (!W) { W = f.width; H = f.height; S.size = `${W}x${H}`; }
      if (f.width !== W || f.height !== H) { S.errors.push(`frame-size-changed ${f.width}x${f.height}`); continue; }
      S.cap.push({ ts: f.timestamp, g: gray(f.rgba, W * H), capMedia: at.media, capWall: at.wall });
    }
    const a = w.audio, n = a.planes[0].length, bin = Math.round(a.sampleRate / 100);
    for (let b = 0; b + bin <= n; b += bin) {
      const key = Math.round((a.start + b / a.sampleRate) * 100);
      let s = 0;
      for (let c = 0; c < a.channels; c++) for (let k = b; k < b + bin; k++) s += a.planes[c][k] ** 2;
      S.capEnv.set(key, Math.sqrt(s / (bin * a.channels)));
    }
  };

  // ② 실제로 화면에 나온 프레임
  let canvas = null, ctx = null;
  let hooked = null;
  const onFrame = (now, meta) => {
    const v = video();
    try {
      if (W && !canvas) { canvas = new OffscreenCanvas(W, H); ctx = canvas.getContext('2d', { willReadFrequently: true }); }
      if (ctx) {
        ctx.drawImage(v, 0, 0, W, H);
        S.real.push({ mt: meta.mediaTime, g: gray(ctx.getImageData(0, 0, W, H).data, W * H), wall: performance.now() });
      }
    } catch (e) { S.errors.push('real-draw ' + e.message); }
    v.requestVideoFrameCallback(onFrame);
  };

  // ③ 실제로 재생된 소리 (captureStream은 원래 출력 경로를 바꾸지 않는다)
  const startAudio = (v) => {
    try {
      const stream = v.captureStream();
      if (!stream.getAudioTracks().length) { setTimeout(() => startAudio(v), 500); return; }
      const ac = new AudioContext();
      const src = ac.createMediaStreamSource(stream);
      const sp = ac.createScriptProcessor(1024, 2, 2);
      const sink = ac.createGain(); sink.gain.value = 0;
      src.connect(sp); sp.connect(sink); sink.connect(ac.destination);
      sp.onaudioprocess = (e) => {
        const b = e.inputBuffer, sr = b.sampleRate, bin = Math.round(sr / 100);
        if (v.paused || v.seeking) return;
        // 이 버퍼의 끝 ≈ 지금 재생 위치
        const endMedia = v.currentTime, startMedia = endMedia - b.length / sr;
        for (let k = 0; k + bin <= b.length; k += bin) {
          let s = 0;
          for (let c = 0; c < b.numberOfChannels; c++) { const d = b.getChannelData(c); for (let i = k; i < k + bin; i++) s += d[i] ** 2; }
          S.realEnv.set(Math.round((startMedia + k / sr) * 100), Math.sqrt(s / (bin * b.numberOfChannels)));
        }
      };
      S.audioRate = ac.sampleRate;
    } catch (e) { S.errors.push('audio ' + e.message); }
  };

  const wait = setInterval(() => {
    const v = video();
    if (!v || hooked === v) return;
    hooked = v;
    v.requestVideoFrameCallback(onFrame);
    startAudio(v);
    clearInterval(wait);
  }, 50);
}

// 페이지에서 실행되는 분석기 (숫자만 돌려준다)
function analyze() {
  const S = window.__sgv;
  const cap = [...S.cap].sort((a, b) => a.ts - b.ts);
  const corr = (x, y) => {
    let mx = 0, my = 0; const n = x.length;
    for (let i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < n; i++) { const a = x[i] - mx, b = y[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
    return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN;
  };
  const nearest = (t) => {
    let lo = 0, hi = cap.length - 1;
    if (hi < 0) return null;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cap[m].ts < t) lo = m + 1; else hi = m; }
    const c = [cap[lo], cap[lo - 1]].filter(Boolean).sort((a, b) => Math.abs(a.ts - t) - Math.abs(b.ts - t));
    return c[0];
  };
  const q = (arr, p) => { if (!arr.length) return null; const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

  // 같은 타임스탬프 짝짓기
  const pairs = [];
  for (const r of S.real) {
    const c = nearest(r.mt);
    if (!c || Math.abs(c.ts - r.mt) > 0.002) continue;
    // 화면이 거의 단색이면 상관계수가 의미 없으므로 뺀다
    let mn = 255, mx = 0; for (const v of r.g) { if (v < mn) mn = v; if (v > mx) mx = v; }
    pairs.push({ mt: r.mt, r: corr(r.g, c.g), flat: mx - mn < 12, leadMedia: r.mt - c.capMedia, leadWall: (r.wall - c.capWall) / 1000, mad: r.g.reduce((s, v, i) => s + Math.abs(v - c.g[i]), 0) / r.g.length });
  }
  const valid = pairs.filter((p) => !p.flat && Number.isFinite(p.r));
  const rs = valid.map((p) => p.r);

  // 시간 어긋남 탐색: 실제 프레임 mt 와 캡처 프레임 mt+d 의 평균 상관
  const sample = S.real.filter((_, i) => i % 4 === 0);
  const scan = [];
  for (let d = -1.0; d <= 1.0001; d += 1 / 30) {
    const v = [];
    for (const r of sample) { const c = nearest(r.mt + d); if (c && Math.abs(c.ts - (r.mt + d)) < 0.03) { const x = corr(r.g, c.g); if (Number.isFinite(x)) v.push(x); } }
    if (v.length > 20) scan.push({ d: +d.toFixed(4), r: v.reduce((a, b) => a + b, 0) / v.length, n: v.length });
  }
  const best = scan.reduce((a, b) => (b.r > a.r ? b : a), scan[0] ?? { d: NaN, r: NaN });
  const at0 = scan.find((s) => Math.abs(s.d) < 1e-6);
  const second = scan.filter((s) => Math.abs(s.d) >= 0.2).reduce((a, b) => (b.r > a.r ? b : a), { r: -1 });

  // 소리: 10ms 크기 곡선 상호상관
  const keys = [...S.realEnv.keys()].filter((k) => S.capEnv.has(k));
  const audioScan = [];
  for (let lag = -100; lag <= 100; lag++) {
    const x = [], y = [];
    for (const k of S.realEnv.keys()) { const c = S.capEnv.get(k + lag); if (c !== undefined) { x.push(Math.log(S.realEnv.get(k) + 1e-4)); y.push(Math.log(c + 1e-4)); } }
    if (x.length > 500) audioScan.push({ lagSec: lag / 100, r: corr(x, y), n: x.length });
  }
  const aBest = audioScan.reduce((a, b) => (b.r > a.r ? b : a), audioScan[0] ?? { lagSec: NaN, r: NaN });
  const a0 = audioScan.find((s) => s.lagSec === 0);

  return {
    windows: S.windows,
    frameSize: S.size ?? null,
    capturedFrames: cap.length,
    realFrames: S.real.length,
    errors: [...new Set(S.errors)].slice(0, 5),
    video: {
      exactTimestampPairs: pairs.length,
      contentPairs: valid.length,
      flatSkipped: pairs.length - valid.length,
      corrMin: q(rs, 0), corrP01: q(rs, 0.01), corrP50: q(rs, 0.5),
      below095: rs.filter((x) => x < 0.95).length,
      meanAbsDiffP50: q(valid.map((p) => p.mad), 0.5), meanAbsDiffMax: q(valid.map((p) => p.mad), 1),
      leadMediaMin: q(pairs.map((p) => p.leadMedia), 0), leadMediaP50: q(pairs.map((p) => p.leadMedia), 0.5),
      leadWallMin: q(pairs.map((p) => p.leadWall), 0), shownBeforeCaptured: pairs.filter((p) => p.leadWall <= 0).length,
      bestOffsetSec: best.d, bestOffsetCorr: best.r, corrAtZero: at0?.r ?? null, bestCorrAwayFromZero: second.r,
      mediaRanges: (() => { const t = valid.map((p) => p.mt); return t.length ? [Math.min(...t), Math.max(...t)].map((x) => +x.toFixed(2)) : null; })(),
    },
    audio: { overlapBins: keys.length, bestLagSec: aBest.lagSec, bestLagCorr: aBest.r, corrAtZero: a0?.r ?? null, rate: S.audioRate ?? null },
  };
}

let context;
try {
  context = await chromium.launchPersistentContext(profile, {
    headless: process.env.HEADED !== '1',
    channel: 'chromium',
    ignoreDefaultArgs: ['--disable-extensions'],
    args: [...(noExt ? [] : [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`]), '--autoplay-policy=no-user-gesture-required'],
  });
  const worker = noExt ? null : (context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker', { timeout: 15000 })));
  // 차단은 끄지 않되(본 흐름 그대로), 블러가 비교를 흐리지 않도록 기준을 아주 높게 둔다
  if (worker) await worker.evaluate(() => chrome.storage.local.set({ settings: { enabled: true, action: 'mute', threshold: 1e9, preSeconds: 1, postSeconds: 1.5, debugOverlay: false } }));
  const page = await context.newPage();
  await page.addInitScript(collector);
  await page.goto(`https://www.youtube.com/watch?v=${videoId}`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  const reject = page.getByRole('button', { name: /Reject all|모두 거부/i }).first();
  if (await reject.count()) await reject.click();
  await page.waitForSelector('video', { timeout: 20000 });
  await page.evaluate(() => { const v = document.querySelector('video'); v.muted = false; v.volume = 1; void v.play().catch(() => {}); });

  const watch = async (sec, label) => {
    const t0 = Date.now(); let last;
    while (Date.now() - t0 < sec * 1000) {
      last = await page.evaluate(() => ({ t: document.querySelector('video')?.currentTime, err: document.querySelector('.ytp-error')?.textContent?.trim().slice(0, 60) || null, s: window.__snapguard?.status() }));
      if (last.err) break;
      await page.waitForTimeout(1000);
    }
    console.error(`[${label}] t=${last?.t?.toFixed(1)} state=${last?.s?.state} lead=${last?.s?.leadSeconds?.toFixed(1)} codecs? err=${last?.err}`);
    return last;
  };
  const a = await watch(firstSeconds, 'play');
  let b = null;
  if (afterSeekSeconds > 0 && !a?.err) {
    await page.evaluate((t) => { document.querySelector('video').currentTime = t; }, seekTo);
    b = await watch(afterSeekSeconds, `after seek ${seekTo}s`);
  }
  const result = await page.evaluate(analyze);
  result.videoId = videoId;
  result.playerError = a?.err ?? b?.err ?? null;
  console.log(JSON.stringify(result, null, 1));
  const v = result.video, au = result.audio;
  const checks = {
    'no player error': !result.playerError,
    'enough exact-timestamp pairs (>300)': v.exactTimestampPairs > 300,
    'every pair captured before shown': v.shownBeforeCaptured === 0,
    'content match p01 corr >= 0.95': v.corrP01 >= 0.95,
    'best video offset == 0 (±1 frame)': Math.abs(v.bestOffsetSec) <= 0.04,
    'audio offset within ±0.1s': Math.abs(au.bestLagSec) <= 0.1,
  };
  for (const [k, ok] of Object.entries(checks)) console.log(`${ok ? 'PASS' : 'FAIL'}  ${k}`);
  if (!Object.values(checks).every(Boolean)) process.exitCode = 1;
} finally {
  await context?.close();
  await rm(profile, { recursive: true, force: true });
}
