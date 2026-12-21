import type { EncodedSample, TimeRange, TrackConfig } from './types.js';
import { fail } from './parsers/binary.js';
const EPS=0.000002;
export function continuousRanges(samples:readonly TimeRange[]):TimeRange[] {
  const out:TimeRange[]=[];
  for(const s of [...samples].sort((a,b)=>a.start-b.start)) {
    if(!Number.isFinite(s.start)||!Number.isFinite(s.end)||s.end<=s.start)fail('invalid-sample-time');
    const tail=out.at(-1);if(tail&&s.start<=tail.end+EPS)tail.end=Math.max(tail.end,s.end);else out.push({start:s.start,end:s.end});
  }
  return out;
}
export function intersectRanges(a:readonly TimeRange[],b:readonly TimeRange[]):TimeRange[] {
  const out:TimeRange[]=[];for(const x of a)for(const y of b){const start=Math.max(x.start,y.start),end=Math.min(x.end,y.end);if(end>start+EPS)out.push({start,end});}return continuousRanges(out);
}
export class SampleStore {
  samples:EncodedSample[]=[];
  bytes=0;
  constructor(public config:TrackConfig){}
  clear():void {this.samples=[];this.bytes=0;}
  add(samples:EncodedSample[]):void {
    if(!samples.length)return;
    for(const s of samples)if(!Number.isFinite(s.start)||s.end<=s.start||!Number.isFinite(s.dts))fail('invalid-sample-time');
    const same=(a:EncodedSample,b:EncodedSample)=>Math.abs(a.start-b.start)<EPS&&Math.abs(a.end-b.end)<EPS&&a.data.length===b.data.length&&a.data.every((x,i)=>x===b.data[i]);
    if(samples.every(s=>this.samples.some(x=>Math.abs(x.dts-s.dts)<EPS&&same(x,s))))return;  // identical re-append
    const incoming=samples.map(s=>s.config?s:{...s,config:this.config});
    // MSE coded-frame replacement: a re-append (same stream, or another quality after an ABR switch) replaces
    // the frames it overlaps. Old frames after it that predict from replaced ones are dropped up to the next keyframe.
    const lo=Math.min(...incoming.map(s=>s.start)),hi=Math.max(...incoming.map(s=>s.end)),loDts=Math.min(...incoming.map(s=>s.dts));
    let kept=this.samples.filter(s=>!(s.start<hi-EPS&&(s.start>=lo-EPS||s.dts>=loDts-EPS)));
    if(kept.length!==this.samples.length&&this.config.kind==='video'){
      const nextKey=Math.min(...kept.filter(s=>s.key&&s.start>=hi-EPS).map(s=>s.dts));
      kept=kept.filter(s=>!(s.start>=hi-EPS&&s.dts<nextKey-EPS));
    }
    if(kept.length+incoming.length>20_000)fail('retained-sample-count-limit');
    this.samples=kept.concat(incoming).sort((a,b)=>a.dts-b.dts);
    this.bytes=this.samples.reduce((n,s)=>n+s.data.byteLength,0);
  }
  prune(before:number):void {
    // Retain a keyframe/Opus pre-roll immediately before the retention boundary.
    let keep=before;
    if(this.config.kind==='video'){const key=this.samples.filter(s=>s.key&&s.start<=before).at(-1);if(key)keep=key.start;}
    else keep-=Math.max(0.12,this.config.seekPreRoll??0);
    this.samples=this.samples.filter(s=>s.end>keep-EPS);this.bytes=this.samples.reduce((n,s)=>n+s.data.byteLength,0);
  }
  get ranges():TimeRange[]{return continuousRanges(this.samples);}
}
export interface WindowPlan extends TimeRange {video:EncodedSample[];audio:EncodedSample[]}
export type Selection = {state:'ready';plan:WindowPlan;leadSeconds:number}|{state:'insufficient';code:string;leadSeconds:number};
export function selectWindow(video:SampleStore,audio:SampleStore,options:{currentTime:number;nextStart:number;windowSeconds:number;minLeadSeconds:number;maxDecodeSeconds:number}):Selection {
  const {currentTime,nextStart,windowSeconds,minLeadSeconds,maxDecodeSeconds}=options;
  const common=intersectRanges(video.ranges,audio.ranges);
  const leadSeconds=Math.max(0,...common.filter(r=>r.end>currentTime).map(r=>r.end-currentTime));
  const wanted=Math.max(currentTime+minLeadSeconds,nextStart);
  for(const range of common) {
    const frames=video.samples.filter(s=>s.start+EPS>=Math.max(wanted,range.start)&&s.start+windowSeconds<=range.end+EPS).sort((a,b)=>a.start-b.start);
    for(const first of frames) {
      const start=first.start,end=start+windowSeconds;
      const key=video.samples.filter(s=>s.key&&s.dts<=first.dts+EPS&&s.start>=range.start-EPS&&start-s.start<=maxDecodeSeconds-windowSeconds).at(-1);
      if(!key)continue;
      // H.264 B-frames: a frame shown before `end` can be decoded after a reference shown later, so take every
      // sample up to the last decode time needed (outputs at or after `end` are dropped by the decoder step).
      const needed=video.samples.filter(s=>s.dts>=key.dts-EPS&&s.start<end-EPS);
      const lastDts=Math.max(...needed.map(s=>s.dts));
      const v=video.samples.filter(s=>s.dts>=key.dts-EPS&&s.dts<=lastDts+EPS);
      // After a quality switch the decoder is reconfigured, which needs a keyframe first.
      if(v.some((s,i)=>i>0&&s.config!==v[i-1].config&&!s.key))continue;
      const vr=continuousRanges(v);if(!vr.some(r=>r.start<=key.start+EPS&&r.end>=end-EPS))continue;
      const preRoll=Math.max(0.12,audio.config.seekPreRoll??0);
      const a=audio.samples.filter(s=>s.end>start-preRoll&&s.start<end);
      if(!continuousRanges(a).some(r=>r.start<=start+EPS&&r.end>=end-EPS))continue;
      if(end-key.start>maxDecodeSeconds+EPS)continue;
      return {state:'ready',plan:{start,end,video:v,audio:a},leadSeconds};
    }
  }
  return {state:'insufficient',code:common.length?'waiting-common-window-or-keyframe':'waiting-common-coverage',leadSeconds};
}
