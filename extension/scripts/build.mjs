// dist/ = 크롬에서 "압축해제된 확장 프로그램"으로 로드하는 폴더
// build/lib.mjs = 테스트용 (피처·조립·판정 모듈만, Node에서 import)
// media-pipeline은 packages/media-pipeline/src 를 직접 번들한다 (따로 빌드할 필요 없음)
import { build } from 'esbuild';
import { cpSync, mkdirSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';

rmSync('dist', { recursive: true, force: true });
mkdirSync('dist', { recursive: true });
cpSync('static', 'dist', { recursive: true });

const common = {
  bundle: true,
  platform: 'browser',
  target: 'chrome120',
  legalComments: 'none',
  alias: { '@kjg-capstone/media-pipeline': resolve('packages/media-pipeline/src/index.ts') },
};
await Promise.all([
  build({ ...common, entryPoints: ['src/main/index.ts'], outfile: 'dist/main.js', format: 'iife' }),
  build({ ...common, entryPoints: ['src/bridge.ts'], outfile: 'dist/bridge.js', format: 'iife' }),
  build({ ...common, entryPoints: ['src/background.ts'], outfile: 'dist/background.js', format: 'iife' }),
  build({ ...common, entryPoints: ['src/popup/popup.ts'], outfile: 'dist/popup.js', format: 'iife' }),
  build({ ...common, platform: 'neutral', entryPoints: ['tests/lib-entry.ts'], outfile: 'build/lib.mjs', format: 'esm' }),
]);
console.log('built dist/ and build/lib.mjs');
