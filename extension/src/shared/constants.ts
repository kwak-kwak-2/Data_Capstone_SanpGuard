/**
 * 학습 데이터(train_dataset_250.csv)와 반드시 같아야 하는 값들.
 * 기준 문서: data_ETL.md 「3. 디코딩 · 브라우저 JS/WASM 호환 고정 신호처리 수식」
 */

/**
 * 현재 학습 데이터(train_dataset_250.csv)의 18개 피처 컬럼 순서.
 * ⚠️ 피처는 아직 확정이 아니다(11/27 피처 조사). 이 목록은 "ETL v1 묶음"일 뿐이고,
 *    확장이 실제로 계산하는 피처 목록은 src/features/groups.ts 의 DEFAULT_GROUPS가 정한다.
 */
export const ETL_V1_NAMES = [
  'rms', 'rms_surge', 'rms_deriv', 'attack_accel',
  'sub_bass_ratio', 'bass_punch', 'hf_scream', 'hf_ratio',
  'spectral_flux', 'spectral_flatness', 'centroid_slope', 'ewma_diff_rms',
  'flow_mag', 'flow_deriv', 'visual_shock', 'darkness', 'darkness_deriv', 'ewma_diff_flow',
] as const;

/** 0.5초 격자 (2 FPS) */
export const TICK_SECONDS = 0.5;

// 오디오: ffmpeg -ac 1 -ar 22050, 0.5초 = 11,025 샘플
export const SAMPLE_RATE = 22050;
export const SAMPLES_PER_TICK = 11025;
export const N_FFT = 2048;
export const HOP_LENGTH = 512;
export const N_SUBFRAMES = 18; // 시작 인덱스 0, 512, ..., 8704
export const NOISE_GATE_RMS = 0.005;

/**
 * 주파수 대역 (Hz, 양 끝 포함).
 * ⚠️ data_ETL.md(모든 버전)와 DATA_SPECIFICATION.md의 값이 다르다.
 *   ETL:  sub 20~50, bass 80~120, hf 2000~5000   ← 현재 사용
 *   SPEC: sub 20~80, bass 60~250, hf 2000~6000
 * 실제 train_250을 만든 extract_features.py 기준으로 확정해야 한다.
 */
export const BANDS = {
  subBass: [20, 50],
  bass: [80, 120],
  hf: [2000, 5000],
} as const;

// 비디오: ffmpeg fps=2, scale=160:90:flags=bilinear, rgb24
export const FRAME_WIDTH = 160;
export const FRAME_HEIGHT = 90;
export const BLOCK_SIZE = 8;
export const SEARCH_RANGE = 4;
export const BLOCK_SAD_THRESHOLD = 0.32;

/**
 * ffmpeg fps=2 필터(round=near)는 격자 시각 g에 "타임스탬프가 g+0.25초보다 앞선 마지막 프레임"을 쓴다.
 * tests/ffmpeg-frame-pick.test.mjs 에서 실제 ffmpeg로 확인한다.
 */
export const FRAME_PICK_OFFSET = 0.25;

/** 직전 기록이 쌓이기 전(rms_surge는 10틱=5초)의 틱은 warm=false로 표시한다. */
export const WARMUP_TICKS = 10;

/**
 * 선행 버퍼에서 꺼내는 프레임 크기 (가로세로비 유지, 최대값).
 * 내장 피처는 이것을 160x90으로 다시 줄여 쓰고, 로컬 서버에는 이 크기 그대로 보낸다.
 */
export const CAPTURE_MAX_WIDTH = 320;
export const CAPTURE_MAX_HEIGHT = 180;

/** 로컬 판정 서버 (server/ 폴더, python -m snapguard_server). manifest host_permissions와 같아야 한다. */
export const SERVER_URL = 'http://127.0.0.1:8765';
