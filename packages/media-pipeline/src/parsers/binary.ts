import { MediaPipelineError } from '../types.js';
export function fail(code: string): never { throw new MediaPipelineError(code); }
export function need(b: Uint8Array, p: number, n: number): void {
  if (!Number.isSafeInteger(p) || p < 0 || n < 0 || p + n > b.length) fail('truncated-container');
}
export function u16(b: Uint8Array, p: number): number { need(b,p,2); return (b[p]<<8)|b[p+1]; }
export function u32(b: Uint8Array, p: number): number { need(b,p,4); return new DataView(b.buffer,b.byteOffset+p,4).getUint32(0); }
export function i32(b: Uint8Array, p: number): number { need(b,p,4); return new DataView(b.buffer,b.byteOffset+p,4).getInt32(0); }
export function u64(b: Uint8Array, p: number): number {
  const n = u32(b,p)*4294967296+u32(b,p+4);
  if (!Number.isSafeInteger(n)) fail('unsafe-container-integer'); return n;
}
export function uint(b: Uint8Array): number {
  let n=0; for (const x of b) { n=n*256+x; if (!Number.isSafeInteger(n)) fail('unsafe-container-integer'); } return n;
}
export const text = (b: Uint8Array): string => new TextDecoder().decode(b);
/** Bounded incomplete container bytes. No captured network metadata is retained. */
export class PendingBytes {
  data = new Uint8Array(0);
  offset = 0;
  constructor(readonly limit: number) {}
  append(b: Uint8Array): void {
    if (this.data.length+b.length > this.limit) fail('parser-byte-limit');
    const next=new Uint8Array(this.data.length+b.length); next.set(this.data); next.set(b,this.data.length); this.data=next;
  }
  take(n: number): Uint8Array { const b=this.data.slice(0,n); this.data=this.data.slice(n); this.offset+=n; return b; }
  clear(): void { this.data=new Uint8Array(0); this.offset=0; }
}
