// 진단용: 확장 없이 / media-pipeline 예제 / SnapGuard 로 YouTube 재생이 진행되는지 비교
// 사용: node scripts/probe-playback.mjs <extension-dir|none> [videoId]
import { chromium } from 'playwright';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const ext = process.argv[2] ?? 'none';
const videoId = process.argv[3] ?? 'Y-rmzh0PI3c';
const profile = await mkdtemp(join(tmpdir(), 'snapguard-probe-'));
const args = ['--autoplay-policy=no-user-gesture-required'];
if (ext !== 'none') args.push(`--disable-extensions-except=${resolve(ext)}`, `--load-extension=${resolve(ext)}`);
const context = await chromium.launchPersistentContext(profile, { headless: true, channel: 'chromium', ignoreDefaultArgs: ['--disable-extensions'], args });
try {
  const page = await context.newPage();
  await page.goto(`https://www.youtube.com/watch?v=${videoId}`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('video', { timeout: 20000 });
  await page.evaluate(() => { const v = document.querySelector('video'); v.muted = true; void v.play().catch(() => {}); });
  const out = [];
  for (let i = 0; i < 8; i++) {
    await page.waitForTimeout(2500);
    out.push(await page.evaluate(() => {
      const v = document.querySelector('video');
      const err = document.querySelector('.ytp-error')?.textContent?.trim().slice(0, 40) ?? null;
      return { t: +(v?.currentTime ?? 0).toFixed(2), paused: v?.paused, rs: v?.readyState, err, mediaErr: v?.error?.code ?? null,
        types: [...(window.__snapguardTypes ?? [])] };
    }));
  }
  const codecs = await page.evaluate(() => ({ av1: MediaSource.isTypeSupported('video/mp4; codecs="av01.0.05M.08"'), vp9: MediaSource.isTypeSupported('video/webm; codecs="vp9"'), avc: MediaSource.isTypeSupported('video/mp4; codecs="avc1.4d401f"') }));
  console.log(JSON.stringify({ ext, codecs, samples: out }));
} finally {
  await context.close();
  await rm(profile, { recursive: true, force: true });
}
