import { build } from 'esbuild';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
execFileSync('node_modules/.bin/tsc', ['--emitDeclarationOnly'], { stdio: 'inherit' });
await build({ entryPoints: ['src/index.ts'], outfile: 'dist/index.js', bundle: true, format: 'esm', platform: 'browser', target: 'chrome120', sourcemap: true });
if (existsSync('examples/mv3/main.ts')) {
  mkdirSync('examples/mv3/generated', { recursive: true });
  await build({ entryPoints: ['examples/mv3/main.ts'], outfile: 'examples/mv3/generated/main.js', bundle: true, format: 'iife', platform: 'browser', target: 'chrome120' });
}
