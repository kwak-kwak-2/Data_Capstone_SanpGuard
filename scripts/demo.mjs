// npm run demo — 별도 설치 명령 없이 확장 프로그램을 빌드하고 M4 서버를 연다.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

function run(command, args, cwd = '.') {
  const result = spawnSync(command, args, { cwd, stdio: 'inherit' });
  if (result.error?.code === 'ENOENT') {
    console.error(`${command} 실행 파일이 없습니다. Python 3.13 설치 후 터미널을 다시 열어 주세요.`);
    process.exit(1);
  }
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.signal === 'SIGINT' ? 0 : (result.status ?? 1));
}

const windows = process.platform === 'win32';
const python = windows ? '.venv/Scripts/python.exe' : '.venv/bin/python';
if (!existsSync('node_modules/esbuild')) {
  console.log('확장 프로그램 의존성을 설치합니다.');
  run(process.execPath, [process.env.npm_execpath, 'ci', '--no-audit', '--no-fund']);
}
run(process.execPath, ['scripts/build.mjs']);

console.log('M4 실행 환경을 준비합니다. 처음에는 패키지 다운로드에 시간이 걸립니다.');
if (windows) {
  if (!existsSync(resolve('server', python))) {
    if (process.env.PYTHON) run(process.env.PYTHON, ['-m', 'venv', '.venv'], 'server');
    else run('py', ['-3.13', '-m', 'venv', '.venv'], 'server');
  }
  run(python, ['-m', 'pip', 'install', '--disable-pip-version-check', '-q',
    '-r', 'requirements.txt', '-r', 'requirements-m4.txt'], 'server');
} else {
  run('sh', ['setup_m4.sh'], 'server');
}

console.log(`Chrome에서 로드할 폴더  ${resolve('dist')}`);
console.log('서버가 시작되면 SnapGuard 팝업의 판정 메뉴에서 로컬 서버를 선택하세요. 종료는 Ctrl+C입니다.');
run(python, ['-m', 'snapguard_server', '--engine', 'snapguard_m4:create'], 'server');
