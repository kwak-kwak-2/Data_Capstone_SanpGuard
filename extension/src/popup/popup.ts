import { DEFAULT_SETTINGS, type Command, type RuntimeMessage, type Settings, type StatusReport } from '../shared/protocol.js';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const STATE_TEXT: Record<StatusReport['state'], string> = {
  protecting: '보호 중',
  starting: '준비 중 (영상 재생을 기다리는 중)',
  late: '선행 시간 부족 (시작·건너뛰기 직후)',
  unsupported: '이 영상은 보호할 수 없음',
  error: '오류',
  off: '꺼짐',
};

async function activeTab(): Promise<chrome.tabs.Tab | undefined> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function load(): Promise<Settings> {
  const stored = (await chrome.storage.local.get('settings')).settings as Partial<Settings> | undefined;
  return { ...DEFAULT_SETTINGS, ...stored };
}

async function save(s: Settings): Promise<void> {
  await chrome.storage.local.set({ settings: s });
}

async function refreshStatus(): Promise<void> {
  const tab = await activeTab();
  const el = $('status');
  if (!tab?.id) return void (el.textContent = '탭 없음');
  try {
    const s = (await chrome.tabs.sendMessage(tab.id, { type: 'get-status' } satisfies RuntimeMessage)) as StatusReport | null;
    if (!s) return void (el.textContent = 'YouTube 영상 페이지에서 동작합니다');
    el.textContent =
      `${STATE_TEXT[s.state]}${s.active ? ' · 지금 가리는 중' : ''}\n` +
      `선행 ${s.leadSeconds.toFixed(1)}초 · 예약 ${s.scheduled}곳 · 판정 ${s.ticks}회\n` +
      `판정기: ${s.detector}\n` +
      `틱 처리: ${s.tickMsP50 === null ? '-' : s.tickMsP50.toFixed(1)}ms (최대 ${s.tickMsMax === null ? '-' : s.tickMsMax.toFixed(1)}ms)\n` +
      `코드: ${s.code}`;
  } catch {
    el.textContent = 'YouTube 영상 페이지에서 동작합니다';
  }
}

async function command(c: Command): Promise<void> {
  const tab = await activeTab();
  if (tab?.id) await chrome.tabs.sendMessage(tab.id, { type: 'command', command: c } satisfies RuntimeMessage).catch(() => {});
}

async function main(): Promise<void> {
  const s = await load();
  const enabled = $<HTMLInputElement>('enabled');
  const action = $<HTMLSelectElement>('action');
  const threshold = $<HTMLInputElement>('threshold');
  const thresholdValue = $('thresholdValue');
  const useModel = $<HTMLInputElement>('useModelThreshold');
  const debug = $<HTMLInputElement>('debug');
  const engine = $<HTMLSelectElement>('engine');
  engine.value = s.engine;

  enabled.checked = s.enabled;
  action.value = s.action;
  useModel.checked = s.threshold === null;
  threshold.value = String(s.threshold ?? 0.5);
  threshold.disabled = useModel.checked;
  thresholdValue.textContent = useModel.checked ? '모델 기본값' : Number(threshold.value).toFixed(2);
  debug.checked = s.debugOverlay;

  const update = async (patch: Partial<Settings>) => {
    Object.assign(s, patch);
    await save(s);
  };

  enabled.addEventListener('change', async () => {
    await update({ enabled: enabled.checked });
    // 다시 켤 때는 초기 세그먼트를 다시 받아야 해서 새로고침이 필요하다
    if (enabled.checked) {
      const tab = await activeTab();
      if (tab?.id) await chrome.tabs.reload(tab.id);
    }
  });
  action.addEventListener('change', () => update({ action: action.value as Settings['action'] }));
  useModel.addEventListener('change', () => {
    threshold.disabled = useModel.checked;
    thresholdValue.textContent = useModel.checked ? '모델 기본값' : Number(threshold.value).toFixed(2);
    void update({ threshold: useModel.checked ? null : Number(threshold.value) });
  });
  threshold.addEventListener('input', () => {
    thresholdValue.textContent = Number(threshold.value).toFixed(2);
    void update({ threshold: Number(threshold.value) });
  });
  debug.addEventListener('change', () => update({ debugOverlay: debug.checked }));
  engine.addEventListener('change', async () => {
    await update({ engine: engine.value as Settings['engine'] });
    // 서버 세션은 처음 틱부터 받아야 하므로 새로고침
    const tab = await activeTab();
    if (tab?.id) await chrome.tabs.reload(tab.id);
  });
  $('exportCsv').addEventListener('click', () => command('export-csv'));
  $('clearSchedule').addEventListener('click', () => command('clear-schedule'));

  await refreshStatus();
  setInterval(refreshStatus, 1000);
}

void main();
