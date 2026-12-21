// 실제 YouTube에서 확장 전체 흐름 확인: 선행 버퍼 → 0.5초 틱 피처 → 판정 → 차단(음소거·블러) → 해제
// 사용: npm run build && node scripts/e2e-youtube.mjs [videoId] [초]
// 임시 프로필(로그인·쿠키 없음)을 쓰고 끝나면 지운다. 영상·소리는 저장하지 않는다.
// 판정은 임시 규칙 판정기 + 낮은 기준(0.05)으로 일부러 자주 차단되게 해서 차단·해제 동작을 확인한다.
import { chromium } from 'playwright';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const videoId = process.argv[2] ?? 'Y-rmzh0PI3c'; // Blender Foundation 공개 영상 (media-pipeline 검증과 같은 영상)
const seconds = Number(process.argv[3] ?? 45);
const shot = process.env.SHOT; // 스크린샷 저장 경로 (선택)
// START=초 : 그 위치로 이동해서 재생 (실제 점프스케어 구간 확인용)
// THRESHOLD=model : 판정기(서버) 기본 기준을 씀 (M4 = 0.275). 기본은 0.05 (차단·해제 동작만 확인)
const startAt = Number(process.env.START ?? 0);
const threshold = process.env.THRESHOLD === 'model' ? null : Number(process.env.THRESHOLD ?? 0.05);
const extension = resolve('dist');
const profile = await mkdtemp(join(tmpdir(), 'snapguard-e2e-'));
let context;
try {
  context = await chromium.launchPersistentContext(profile, {
    headless: process.env.HEADED !== '1', // HEADED=1 : 창을 띄워 실행 (headless 에서 YouTube 재생 오류가 날 때)
    channel: 'chromium', // 확장 로드는 headless shell이 아니라 전체 Chromium이 필요
    ignoreDefaultArgs: ['--disable-extensions'],
    args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`, '--autoplay-policy=no-user-gesture-required'],
  });
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker', { timeout: 15000 }));
  await worker.evaluate(([e, th]) => chrome.storage.local.set({ settings: { enabled: true, action: 'both', threshold: th, preSeconds: 1, postSeconds: 1.5, debugOverlay: true, engine: e } }), [process.env.ENGINE ?? 'builtin', threshold]);
  const page = await context.newPage();
  await page.goto(`https://www.youtube.com/watch?v=${videoId}`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  const reject = page.getByRole('button', { name: /Reject all|모두 거부/i }).first();
  if (await reject.count()) await reject.click();
  await page.waitForSelector('video', { timeout: 20000 });
  // UNMUTED=1 이면 소리를 켠 채 재생 (음소거 동작까지 확인). 기본은 음소거 재생 (블러만 확인)
  const unmuted = process.env.UNMUTED === '1';
  // STABLE_VOLUME=off : 플레이어 설정의 '안정적인 볼륨'(DRC 오디오)을 끈다. 모델은 DRC 아닌 소리로 학습됐다
  if (process.env.STABLE_VOLUME === 'off') {
    await page.locator('.ytp-settings-button').first().click({ timeout: 10000 });
    const item = page.locator('.ytp-menuitem', { hasText: /안정적인 볼륨|Stable Volume/i }).first();
    const before = await item.getAttribute('aria-checked').catch(() => null);
    if (before === 'true') await item.click();
    console.log(`stable volume: ${before} -> ${await item.getAttribute('aria-checked').catch(() => null)}`);
    await page.keyboard.press('Escape');
  }
  await page.evaluate(([u, st]) => { const v = document.querySelector('video'); v.muted = !u; if (st > 0) v.currentTime = st; void v.play().catch(() => {}); }, [unmuted, startAt]);

  const samples = [];
  const t0 = Date.now();
  // QUALITY="tiny@6,hd720@14" : 그 초(실행 시작 기준)에 화질을 강제로 바꿔 ABR 전환 중에도 캡처가 이어지는지 확인
  const switches = (process.env.QUALITY ?? '').split(',').filter(Boolean).map((x) => { const [q, at] = x.split('@'); return { q, at: Number(at) }; });
  while (Date.now() - t0 < seconds * 1000) {
    while (switches.length && Date.now() - t0 >= switches[0].at * 1000) {
      const { q } = switches.shift();
      await page.evaluate((qq) => { const p = document.getElementById('movie_player'); p?.setPlaybackQualityRange?.(qq, qq); p?.setPlaybackQuality?.(qq); }, q);
    }
    samples.push(
      await page.evaluate(() => {
        const v = document.querySelector('video.html5-main-video') ?? document.querySelector('video');
        const s = window.__snapguard?.status();
        const plan = window.__snapguard?.plan() ?? [];
        const t = v?.currentTime ?? 0;
        const err = document.querySelector('.ytp-error')?.textContent?.trim().slice(0, 60) || null;
        return { t, muted: v?.muted, blur: (v?.style.filter ?? '').includes('blur'), inPlan: plan.some((iv) => t >= iv.start && t < iv.end), status: s, planSize: plan.length, err };
      }),
    );
    await page.waitForTimeout(100);
  }
  if (shot) await page.screenshot({ path: shot });

  const last = samples.at(-1).status;
  // 구간 경계 ±0.15초 샘플은 판정에서 뺀다 (100ms 간격 관찰이라 경계에서 엇갈릴 수 있음)
  const plan = await page.evaluate(() => window.__snapguard?.plan() ?? []);
  const nearEdge = (t) => plan.some((iv) => Math.abs(t - iv.start) < 0.15 || Math.abs(t - iv.end) < 0.15);
  const playing = samples.filter((s, i) => i > 0 && s.t > samples[i - 1].t && !nearEdge(s.t));
  const covered = playing.filter((s) => s.inPlan);
  const correct = covered.filter((s) => s.blur && (!unmuted || s.muted)).length;
  const leaks = playing.filter((s) => !s.inPlan && (s.blur || (unmuted && s.muted))).length;
  const states = [...new Set(samples.map((s) => s.status?.state))];
  const result = {
    videoId,
    unmuted,
    states,
    threshold: threshold ?? 'model',
    startAt,
    codes: [...new Set(samples.map((s) => s.status?.code))],
    // 차단 구간이 처음 예약됐을 때의 재생 위치 (구간 시작보다 앞서야 보호됨)
    firstPlanAt: samples.find((s) => s.planSize > 0)?.t ?? null,
    maxScores: Math.max(0, ...samples.map((s) => s.status?.ticks ?? 0)),
    lastStatus: last,
    playbackStart: samples[0].t,
    playbackEnd: samples.at(-1).t,
    playerError: samples.find((s) => s.err)?.err ?? null,
    playerErrorAtSample: samples.findIndex((s) => s.err),
    maxPlayback: Math.max(...samples.map((s) => s.t)),
    samplesWhilePlaying: playing.length,
    insidePlan: covered.length,
    insidePlanProtected: correct,
    outsidePlanProtected: leaks,
    plan: plan.map((iv) => [+iv.start.toFixed(2), +iv.end.toFixed(2)]),
  };
  // TRACE=1 : 1초마다 재생 위치·상태 코드·받은 점수 수·선행 초 (점수가 왜 멈췄는지 볼 때)
  if (process.env.TRACE === '1') {
    const ev = await page.evaluate(() => window.__snapguard?.events?.() ?? []);
    console.log('pipeline events:');
    for (const e of ev) if (!/^(decoding|model-input-ready|window-delivered|waiting-common-window-or-keyframe)$/.test(e.code)) console.log(`  at=${e.at} epoch=${e.epoch} ${e.code} lead=${e.lead}`);
    let prev = '';
    for (const [i, s] of samples.entries()) {
      const key = `${s.status?.code}|${s.status?.epoch ?? ''}`;
      if (key !== prev || i % 10 === 0) console.log(`t=${s.t.toFixed(1)} epoch=${s.status?.epoch ?? '-'} ${s.status?.code} scores=${s.status?.ticks} lead=${s.status?.leadSeconds?.toFixed(1)} plan=${s.planSize}${s.err ? ' ERR' : ''}`);
      prev = key;
    }
  }
  console.log(JSON.stringify(result, null, 1));
  const pass = last && !result.playerError && result.playbackEnd > seconds * 0.5 && last.ticks > 20 && covered.length > 0 && correct === covered.length && leaks === 0;
  console.log(pass ? 'E2E PASSED' : 'E2E FAILED');
  if (!pass) process.exitCode = 1;
} finally {
  await context?.close();
  await rm(profile, { recursive: true, force: true });
}
