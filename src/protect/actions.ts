import type { ProtectAction } from '../shared/protocol.js';

/**
 * 실제 차단: 소리 끄기(video.muted)와 화면 블러(CSS filter + 안내 문구).
 * 켜기 전 상태를 기억했다가 해제할 때 되돌린다. 사용자가 원래 음소거해 둔 경우는 건드리지 않는다.
 */
export class Protector {
  private video: HTMLVideoElement | null = null;
  private on = false;
  private mutedByUs = false;
  private prevFilter = '';
  private prevTransition = '';
  private badge: HTMLDivElement | null = null;

  get active(): boolean {
    return this.on;
  }

  apply(video: HTMLVideoElement, action: ProtectAction): void {
    if (this.on && this.video === video) return;
    if (this.on) this.release();
    this.video = video;
    this.on = true;
    if (action === 'mute' || action === 'both') {
      if (!video.muted) {
        video.muted = true;
        this.mutedByUs = true;
      }
    }
    if (action === 'blur' || action === 'both') {
      this.prevFilter = video.style.filter;
      this.prevTransition = video.style.transition;
      video.style.transition = 'filter 120ms ease-out';
      video.style.filter = 'blur(28px) brightness(0.55)';
      this.showBadge(video);
    }
  }

  release(): void {
    if (!this.on || !this.video) return;
    const v = this.video;
    if (this.mutedByUs) v.muted = false;
    v.style.filter = this.prevFilter;
    v.style.transition = this.prevTransition;
    this.badge?.remove();
    this.badge = null;
    this.mutedByUs = false;
    this.on = false;
  }

  private showBadge(video: HTMLVideoElement): void {
    const host = (video.closest('#movie_player') as HTMLElement | null) ?? video.parentElement;
    if (!host) return;
    const b = document.createElement('div');
    b.textContent = 'SnapGuard · 점프스케어 구간을 가리는 중';
    Object.assign(b.style, {
      position: 'absolute',
      left: '50%',
      top: '50%',
      transform: 'translate(-50%,-50%)',
      padding: '10px 16px',
      borderRadius: '8px',
      background: 'rgba(0,0,0,0.7)',
      color: '#fff',
      font: '600 15px/1.4 system-ui, sans-serif',
      zIndex: '60',
      pointerEvents: 'none',
    } satisfies Partial<CSSStyleDeclaration>);
    host.appendChild(b);
    this.badge = b;
  }
}
