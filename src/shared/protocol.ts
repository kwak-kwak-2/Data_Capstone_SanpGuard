/** MAIN world ↔ ISOLATED bridge ↔ background ↔ popup 사이에서 주고받는 형식. */

export type ProtectAction = 'mute' | 'blur' | 'both';

/** builtin: 확장 안 판정기(model.json·rule-v0) / server: 로컬 파이썬 서버(server/)가 판정 */
export type EngineMode = 'builtin' | 'server';

export interface Settings {
  enabled: boolean;
  action: ProtectAction;
  /** 이 점수 이상인 틱을 점프스케어로 본다. 모델 파일에 threshold가 있으면 그 값이 기본값이 된다. */
  threshold: number | null;
  /** 점프스케어 시점보다 몇 초 먼저 가리기 시작할지 */
  preSeconds: number;
  /** 점프스케어 시점 이후 몇 초까지 가릴지 */
  postSeconds: number;
  debugOverlay: boolean;
  engine: EngineMode;
}

export const DEFAULT_SETTINGS: Settings = {
  enabled: true,
  action: 'both',
  threshold: null,
  preSeconds: 1.0,
  postSeconds: 1.5,
  debugOverlay: false,
  engine: 'builtin',
};

export type ProtectionState =
  | 'starting'      // 아직 첫 구간을 못 받음
  | 'protecting'    // 선행 구간을 받아 판정 중
  | 'late'          // 선행 시간이 부족 (영상 시작·건너뛰기 직후)
  | 'unsupported'   // 코덱·DRM 등으로 동작 불가
  | 'error'
  | 'off';

export interface StatusReport {
  state: ProtectionState;
  /** media-pipeline 상태 코드 그대로 (원시 오류·URL 없음) */
  code: string;
  videoId: string | null;
  detector: string;
  leadSeconds: number;
  ticks: number;
  lastScore: number | null;
  scheduled: number;
  active: boolean;
  /** 틱 1개의 피처 계산 + 판정 시간 (ms) */
  tickMsP50: number | null;
  tickMsMax: number | null;
}

/** MAIN world 이벤트 이름. detail은 항상 JSON 문자열 (world 간 객체 전달을 피함). */
export const EVENTS = {
  settings: 'snapguard:settings',
  model: 'snapguard:model',
  command: 'snapguard:command',
  status: 'snapguard:status',
  /** bridge → MAIN: 로컬 서버가 돌려준 점수 (JSON 문자열) */
  scores: 'snapguard:scores',
  /**
   * MAIN → bridge: 로컬 서버로 보낼 틱 (ServerRequestBody JSON 문자열). 서버 모드일 때만 보낸다.
   * window.postMessage는 YouTube 자체 message 리스너도 받아 플레이어 오류를 일으켜서, 전용 이벤트를 쓴다.
   */
  ticks: 'snapguard:ticks',
} as const;

/** bridge → MAIN 점수 */
export interface ServerScores {
  session: string;
  scores: { t: number; score: number; alert: boolean | null }[];
  engine: string | null;
  lookaheadTicks: number | null;
  defaultThreshold: number | null;
  /** 서버 연결 실패 등. 정상이면 null */
  error: string | null;
  ms: number | null;
}

/** 서버로 보내는 JSON 본문 (base64는 MAIN world에서 만든다) */
export interface ServerRequestBody {
  session: string;
  video_id: string;
  duration: number | null;
  ticks: { t: number; sample_rate: number; audio: string; frame: { width: number; height: number; format: 'rgba'; time: number; data: string } }[];
}

export type Command = 'export-csv' | 'clear-schedule';

/** chrome.runtime 메시지 */
export type RuntimeMessage =
  | { type: 'status'; status: StatusReport }
  | { type: 'get-model' }
  | { type: 'get-status' }
  | { type: 'command'; command: Command }
  | { type: 'server-ticks'; body: ServerRequestBody };
