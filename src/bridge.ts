/**
 * ISOLATED world content script. chrome.* API를 쓸 수 있는 쪽.
 * - 설정(chrome.storage) → MAIN world로 전달
 * - 모델 파일(background가 읽음) → MAIN world로 전달
 * - MAIN world 상태 → background(배지)·popup으로 전달
 * - (서버 모드일 때만) MAIN world가 넘긴 틱(0.5초 소리 + 프레임 1장, JSON)을 background → 로컬 서버로 보내고,
 *   점수를 MAIN world로 돌려준다. 저장하지 않는다.
 */
import {
  DEFAULT_SETTINGS,
  EVENTS,
  type RuntimeMessage,
  type ServerRequestBody,
  type ServerScores,
  type Settings,
  type StatusReport,
} from './shared/protocol.js';

let lastStatus: StatusReport | null = null;
const toMain = (name: string, detail: string) => window.dispatchEvent(new CustomEvent(name, { detail }));

async function sendSettings(): Promise<void> {
  const stored = (await chrome.storage.local.get('settings')).settings as Partial<Settings> | undefined;
  toMain(EVENTS.settings, JSON.stringify({ ...DEFAULT_SETTINGS, ...stored }));
}

async function sendModel(): Promise<void> {
  try {
    const text = (await chrome.runtime.sendMessage({ type: 'get-model' } satisfies RuntimeMessage)) as string | null;
    toMain(EVENTS.model, text ?? '');
  } catch {
    toMain(EVENTS.model, '');
  }
}

window.addEventListener(EVENTS.status, (e) => {
  try {
    lastStatus = JSON.parse((e as CustomEvent<string>).detail) as StatusReport;
    chrome.runtime.sendMessage({ type: 'status', status: lastStatus } satisfies RuntimeMessage).catch(() => {});
  } catch {
    /* 무시 */
  }
});

window.addEventListener(EVENTS.ticks, (e) => {
  let body: ServerRequestBody;
  try {
    body = JSON.parse((e as CustomEvent<string>).detail) as ServerRequestBody;
    if (typeof body.session !== 'string' || !Array.isArray(body.ticks)) return;
  } catch {
    return;
  }
  chrome.runtime
    .sendMessage({ type: 'server-ticks', body } satisfies RuntimeMessage)
    .then((res: ServerScores) => toMain(EVENTS.scores, JSON.stringify(res)))
    .catch(() => {
      const err: ServerScores = {
        session: body.session,
        scores: [],
        engine: null,
        lookaheadTicks: null,
        defaultThreshold: null,
        error: 'extension-message-failed',
        ms: null,
      };
      toMain(EVENTS.scores, JSON.stringify(err));
    });
});

chrome.storage.onChanged.addListener((changes) => {
  if (changes.settings) void sendSettings();
});

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, reply) => {
  if (msg.type === 'get-status') reply(lastStatus);
  else if (msg.type === 'command') toMain(EVENTS.command, msg.command);
  return false;
});

void sendSettings();
void sendModel();
