import type { ProtectAction } from '../shared/protocol.js';
import type { Protector } from './actions.js';
import type { ProtectionPlan } from './plan.js';

/**
 * 재생 위치를 감시하다가 차단 구간에 들어가면 켜고, 나가면 끈다.
 * 화면이 보일 때는 requestAnimationFrame(약 16ms), 백그라운드 탭에서는 setInterval로 확인한다.
 * (백그라운드 탭은 브라우저가 타이머를 1초 단위로 늦출 수 있다 — 알려진 한계)
 */
export class Scheduler {
  private raf = 0;
  private timer: ReturnType<typeof setInterval> | undefined;
  private running = false;

  constructor(
    private readonly plan: ProtectionPlan,
    private readonly protector: Protector,
    private readonly getVideo: () => HTMLVideoElement | null,
    private readonly getAction: () => ProtectAction,
  ) {}

  start(): void {
    if (this.running) return;
    this.running = true;
    const loop = () => {
      if (!this.running) return;
      this.check();
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
    this.timer = setInterval(() => this.check(), 100);
  }

  stop(): void {
    this.running = false;
    cancelAnimationFrame(this.raf);
    clearInterval(this.timer);
    this.protector.release();
  }

  check(): void {
    const video = this.getVideo();
    if (!video) return this.protector.release();
    const iv = this.plan.activeAt(video.currentTime);
    if (iv && !video.paused) this.protector.apply(video, this.getAction());
    else if (iv && video.paused && this.protector.active) {
      // 멈춘 상태에서는 화면을 계속 가린 채 둔다
    } else this.protector.release();
  }
}
