import type { StatusReport } from '../shared/protocol.js';

/** 플레이어 왼쪽 위에 상태와 최근 점수 그래프를 띄운다 (발표 시연·디버깅용). */
export class DebugOverlay {
  private root: HTMLDivElement | null = null;
  private text: HTMLPreElement | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private scores: { t: number; s: number }[] = [];

  pushScore(t: number, s: number): void {
    this.scores.push({ t, s });
    if (this.scores.length > 240) this.scores.shift();
  }

  clearScores(): void {
    this.scores = [];
  }

  hide(): void {
    this.root?.remove();
    this.root = null;
  }

  render(status: StatusReport, threshold: number, playback: number | null): void {
    const host = document.querySelector('#movie_player') as HTMLElement | null;
    if (!host) return;
    if (!this.root || !this.root.isConnected) this.mount(host);
    const fmt = (x: number | null, d = 2) => (x === null ? '-' : x.toFixed(d));
    this.text!.textContent =
      `SnapGuard [${status.state}] ${status.code}\n` +
      `판정기 ${status.detector}\n` +
      `선행 ${fmt(status.leadSeconds, 1)}s · 틱 ${status.ticks} · 예약 ${status.scheduled}${status.active ? ' · 차단중' : ''}\n` +
      `마지막 점수 ${fmt(status.lastScore)} (기준 ${threshold.toFixed(2)})\n` +
      `틱 처리 p50 ${fmt(status.tickMsP50, 1)}ms · 최대 ${fmt(status.tickMsMax, 1)}ms`;
    this.draw(threshold, playback);
  }

  private mount(host: HTMLElement): void {
    const root = document.createElement('div');
    Object.assign(root.style, {
      position: 'absolute', left: '8px', top: '8px', zIndex: '61', pointerEvents: 'none',
      background: 'rgba(0,0,0,0.72)', color: '#e8f0ff', borderRadius: '6px', padding: '6px 8px',
      font: '11px/1.35 ui-monospace, Menlo, monospace',
    } satisfies Partial<CSSStyleDeclaration>);
    const pre = document.createElement('pre');
    pre.style.margin = '0';
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 60;
    canvas.style.display = 'block';
    canvas.style.marginTop = '4px';
    root.append(pre, canvas);
    host.appendChild(root);
    this.root = root;
    this.text = pre;
    this.canvas = canvas;
  }

  /** 가로축: 최근 점수가 계산된 영상 시각. 세로선: 현재 재생 위치 */
  private draw(threshold: number, playback: number | null): void {
    const c = this.canvas!;
    const ctx = c.getContext('2d');
    if (!ctx || this.scores.length === 0) return;
    const { width: w, height: h } = c;
    ctx.clearRect(0, 0, w, h);
    const t0 = this.scores[0].t;
    const t1 = Math.max(t0 + 1, this.scores[this.scores.length - 1].t);
    const x = (t: number) => ((t - t0) / (t1 - t0)) * (w - 2) + 1;
    const y = (s: number) => h - 2 - Math.max(0, Math.min(1, s)) * (h - 4);
    ctx.strokeStyle = 'rgba(255,120,120,0.8)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y(threshold));
    ctx.lineTo(w, y(threshold));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = '#7fd1ff';
    ctx.beginPath();
    this.scores.forEach((p, i) => (i ? ctx.lineTo(x(p.t), y(p.s)) : ctx.moveTo(x(p.t), y(p.s))));
    ctx.stroke();
    if (playback !== null && playback >= t0 && playback <= t1) {
      ctx.strokeStyle = '#ffffff';
      ctx.beginPath();
      ctx.moveTo(x(playback), 0);
      ctx.lineTo(x(playback), h);
      ctx.stroke();
    }
  }
}
