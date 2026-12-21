/** service worker: 모델 파일 읽기, 탭별 배지 표시, 로컬 판정 서버 호출 */
import { SERVER_URL } from './shared/constants.js';
import type { RuntimeMessage, ServerRequestBody, ServerScores, StatusReport } from './shared/protocol.js';

const BADGE: Record<StatusReport['state'], { text: string; color: string }> = {
  protecting: { text: 'ON', color: '#1a7f37' },
  starting: { text: '…', color: '#6e7781' },
  late: { text: '!', color: '#bf8700' },
  unsupported: { text: '×', color: '#6e7781' },
  error: { text: 'ERR', color: '#cf222e' },
  off: { text: '', color: '#6e7781' },
};

let modelCache: string | null | undefined;
async function readModel(): Promise<string | null> {
  if (modelCache !== undefined) return modelCache;
  try {
    const res = await fetch(chrome.runtime.getURL('models/model.json'));
    modelCache = res.ok ? await res.text() : null;
  } catch {
    modelCache = null;
  }
  return modelCache;
}

/**
 * 로컬 서버 호출. 확장 origin(chrome-extension://)에서 보내므로 서버가 웹페이지 요청과 구분할 수 있다.
 * 같은 탭의 요청은 순서대로 보낸다 (서버는 틱이 시간 순서대로 와야 한다).
 */
const queues = new Map<number, Promise<unknown>>();
async function callServer(body: ServerRequestBody): Promise<ServerScores> {
  const base: ServerScores = { session: body.session, scores: [], engine: null, lookaheadTicks: null, defaultThreshold: null, error: null, ms: null };
  try {
    const res = await fetch(`${SERVER_URL}/v1/ticks`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(30_000), // 무거운 모델은 처음 선행 버퍼를 한꺼번에 처리하느라 늦다 (선행 30초 이상이라 늦은 점수도 쓸모 있음)
    });
    const j = (await res.json()) as {
      scores?: ServerScores['scores'];
      engine?: string;
      lookahead_ticks?: number;
      default_threshold?: number;
      error?: string;
      detail?: string;
      ms?: number;
    };
    if (!res.ok) return { ...base, error: `server-${res.status}:${j.error ?? ''}` };
    return {
      ...base,
      scores: j.scores ?? [],
      engine: j.engine ?? null,
      lookaheadTicks: j.lookahead_ticks ?? null,
      defaultThreshold: j.default_threshold ?? null,
      ms: j.ms ?? null,
    };
  } catch (e) {
    return { ...base, error: e instanceof DOMException && e.name === 'TimeoutError' ? 'server-timeout' : 'server-unreachable' };
  }
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, sender, reply) => {
  if (msg.type === 'server-ticks') {
    const tabId = sender.tab?.id ?? -1;
    const prev = queues.get(tabId) ?? Promise.resolve();
    const next = prev.then(() => callServer(msg.body)).then(reply);
    queues.set(tabId, next.catch(() => {}));
    return true;
  }
  if (msg.type === 'get-model') {
    void readModel().then(reply);
    return true; // 비동기 응답
  }
  if (msg.type === 'status' && sender.tab?.id !== undefined) {
    const b = BADGE[msg.status.state] ?? BADGE.error;
    const tabId = sender.tab.id;
    void chrome.action.setBadgeText({ tabId, text: msg.status.active ? '■' : b.text });
    void chrome.action.setBadgeBackgroundColor({ tabId, color: msg.status.active ? '#8250df' : b.color });
  }
  return false;
});
