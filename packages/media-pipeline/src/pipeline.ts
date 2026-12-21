import { captureMse, type CaptureEvent, type CaptureHandle } from './capture.js';
import { decodeWindow } from './decode.js';
import { MP4Demuxer } from './parsers/mp4.js';
import { WebMDemuxer } from './parsers/webm.js';
import { fail } from './parsers/binary.js';
import { SampleStore, selectWindow } from './timeline.js';
import { MediaPipelineError, type AnalysisWindow, type Demuxer, type PipelineOptions, type PipelineState, type PipelineStatus, type PlaybackSnapshot } from './types.js';
interface Track {parser:Demuxer;store?:SampleStore;mime:string;sourceId:string;sequence:number;offset:number;windowStart:number;windowEnd:number;}
export class MediaPipeline {
  private options:Required<Omit<PipelineOptions,'onStatus'|'maxWidth'|'maxHeight'|'fps'|'sampleRate'>> & Pick<PipelineOptions,'onStatus'|'maxWidth'|'maxHeight'|'fps'|'sampleRate'>;
  private tracks=new Map<string,Track>();
  private capture?:CaptureHandle;
  private timer?:ReturnType<typeof setInterval>;
  private running=false;
  private epoch=0;
  private cursor=-Infinity;
  private identity='';
  private sourceId?:string;
  private wasSeeking=false;
  private blocked=false;
  private busy:Promise<void>|null=null;
  private abort?:AbortController;
  private lifecycle=new AbortController();
  private lastStatus='';
  private sequence=0;
  private status:PipelineStatus={state:'stopped',code:'not-started',epoch:0,leadSeconds:0,retainedBytes:0};
  constructor(options:PipelineOptions){
    this.options={windowSeconds:2,intervalSeconds:2,minLeadSeconds:3,pollMs:250,maxEncodedBytes:64*1024*1024,maxPendingBytes:8*1024*1024,maxOutputBytes:32*1024*1024,maxDecodeSeconds:15,decodeTimeoutMs:5000,...options};
    for(const key of ['windowSeconds','intervalSeconds','pollMs','maxEncodedBytes','maxPendingBytes','maxOutputBytes','maxDecodeSeconds','decodeTimeoutMs'] as const)if(!Number.isFinite(this.options[key])||this.options[key]<=0)fail('invalid-option-'+key);
    if(!Number.isFinite(this.options.minLeadSeconds)||this.options.minLeadSeconds<0)fail('invalid-min-lead');
    for(const key of ['maxWidth','maxHeight','fps','sampleRate'] as const){const x=this.options[key];if(x!==undefined&&(!Number.isFinite(x)||x<=0))fail('invalid-option-'+key);}
    if(this.options.sampleRate!==undefined&&(this.options.sampleRate<8000||this.options.sampleRate>192000||!Number.isInteger(this.options.sampleRate)))fail('invalid-sample-rate');
    if(this.options.maxDecodeSeconds<this.options.windowSeconds)fail('decode-window-too-long');
  }
  /** Default installs the capture hook. External MAIN-realm adapters can pass capture:false and call ingest. */
  start({capture=true}:{capture?:boolean}={}):void {
    if(this.running)return;
    this.running=true;this.blocked=false;this.identity='';this.lastStatus='';
    try{if(capture)this.capture=captureMse(event=>this.ingest(event),this.options.maxPendingBytes);}
    catch(error){this.running=false;throw error;}
    this.timer=setInterval(()=>{void this.pump();},this.options.pollMs);
    this.emit('waiting','waiting-init');
  }
  stop():void {
    if(!this.running)return;this.running=false;clearInterval(this.timer);this.timer=undefined;
    this.capture?.stop();this.capture=undefined;this.reset(false);this.emit('stopped','stopped');
  }
  dispose():void {this.stop();}
  getStatus():PipelineStatus {return {...this.status};}
  /** Last output is not retained internally: consumers own their windows. */
  private emit(state:PipelineState,code:string,leadSeconds=0):void {
    this.status={state,code,epoch:this.epoch,leadSeconds,retainedBytes:this.bytes()};
    const signature=JSON.stringify(this.status);if(signature===this.lastStatus)return;this.lastStatus=signature;
    try{this.options.onStatus?.({...this.status});}catch{/* Diagnostics are isolated from the producer. */}
  }
  private bytes():number {return [...this.tracks.values()].reduce((n,t)=>n+(t.store?.bytes??0)+t.parser.pendingBytes,0)+(this.capture?.pendingBytes??0);}
  private reset(keepConfig:boolean):void {
    this.epoch++;this.abort?.abort();this.lifecycle.abort();this.lifecycle=new AbortController();this.cursor=-Infinity;
    if(keepConfig)for(const t of this.tracks.values()){t.parser.reset(true);t.store?.clear();}
    else {this.tracks.clear();this.sourceId=undefined;}
  }
  private playback():PlaybackSnapshot|null {
    const p=this.options.getPlayback();if(!p||!Number.isFinite(p.time)||!p.videoId)return null;
    if(!/^[A-Za-z0-9_-]{1,128}$/.test(p.videoId))fail('invalid-opaque-video-id');
    if(this.identity&&p.videoId!==this.identity){this.blocked=false;this.reset(false);this.emit('waiting','video-changed-waiting-init');}
    this.identity=p.videoId;
    if(p.drm){if(!this.blocked){this.blocked=true;this.reset(false);}this.emit('unsupported','drm-not-supported');return null;}
    if(this.blocked)return null;
    if(p.seeking&&!this.wasSeeking){this.reset(true);this.emit('waiting','seek-reset');}
    this.wasSeeking=!!p.seeking;
    const element=typeof document!=='undefined'?document.querySelector('video'):null;
    const source=p.mediaSourceId??(element?this.capture?.sourceIdFor(element):undefined);
    if(source&&this.sourceId&&source!==this.sourceId){this.reset(false);this.emit('waiting','media-source-changed');}
    if(source)this.sourceId=source;
    return p;
  }
  /** Bytes must be private copies from a SourceBuffer hook, never network URLs or credentials. */
  ingest(event:CaptureEvent):void {
    if(!this.running)return;
    try{
      // document_start may precede attachment of <video>; retain init before a playback snapshot exists.
      const p=this.playback();if(this.blocked)return;
      if(event.type==='unsupported'){
        this.reset(false);this.emit('unsupported',event.code);return;
      }
      if(this.sourceId&&event.sourceId!==this.sourceId)return;
      if(!this.sourceId)this.sourceId=event.sourceId;
      if(event.type==='gap') {
        // YouTube trims the back buffer and replaces the forward buffer on quality switches. Captured copies stay valid
        // (re-appends replace what they overlap), so these must not throw away the session.
        if(event.code==='sourcebuffer-remove')return;
        if(event.code==='sourcebuffer-abort'){this.tracks.get(event.bufferId)?.parser.reset(true);return;}
        this.reset(true);this.emit('gap',event.code);return;
      }
      if(event.type==='remove-track'){this.reset(true);this.tracks.delete(event.bufferId);this.emit('waiting','sourcebuffer-removed');return;}
      let track=this.tracks.get(event.bufferId);
      if(event.type==='track'){
        if(track){this.reset(true);track=undefined;this.tracks.delete(event.bufferId);}
        if(this.tracks.size>=4){this.emit('unsupported','track-count-limit');return;}
        let parser:Demuxer;
        // Video: AV1, H.264, VP9, VP8, HEVC. Audio: Opus, AAC. Container follows the MIME; codec details come from init.
        const codecs=event.mime.match(/codecs\s*=\s*["']?([^"']+)/i)?.[1]??'';
        const ok=/^video\//i.test(event.mime)?/^(av01|avc[13]|vp0?9|vp8|hvc1|hev1)\b/i.test(codecs):/^(opus|mp4a)\b/i.test(codecs);
        if(ok&&/^(video|audio)\/mp4\b/i.test(event.mime))parser=new MP4Demuxer(event.mime,this.options.maxPendingBytes);
        else if(ok&&/^(video|audio)\/webm\b/i.test(event.mime))parser=new WebMDemuxer(this.options.maxPendingBytes,event.mime);
        else {this.emit('unsupported','unsupported-container-or-codec');return;}
        this.tracks.set(event.bufferId,{parser,mime:event.mime,sourceId:event.sourceId,sequence:0,offset:0,windowStart:0,windowEnd:Infinity});return;
      }
      if(!track){this.emit('insufficient','missing-init-or-track');return;}
      if(event.mode!=='segments'){this.reset(true);this.emit('unsupported','sequence-mode-not-supported');return;}
      if(track.sequence&&event.sequence!==track.sequence+1){this.reset(true);this.emit('gap','capture-sequence-gap');}
      if(track.sequence&&(event.timestampOffset!==track.offset||event.windowStart!==track.windowStart||event.windowEnd!==track.windowEnd)){this.reset(true);this.emit('gap','mse-time-mapping-changed');}
      track.sequence=event.sequence;track.offset=event.timestampOffset;track.windowStart=event.windowStart;track.windowEnd=event.windowEnd;
      if(!Number.isFinite(track.offset))fail('invalid-timestamp-offset');
      const result=track.parser.push(event.data);
      if(result.config){
        // A new init of the same kind is an ABR quality switch: keep what was captured; later samples carry the new config.
        if(track.store?.config.kind===result.config.kind)track.store.config=result.config;
        else {if(track.store){this.reset(true);this.emit('waiting','track-initialization-changed');}track.store=new SampleStore(result.config);}
      }
      if(!track.store&&result.samples.length)fail('missing-init');
      const samples=result.samples.map(s=>({...s,start:s.start+track.offset,end:s.end+track.offset,dts:s.dts+track.offset})).filter(s=>s.end>track!.windowStart&&s.start<track!.windowEnd);
      if(samples.some(s=>{
        const initialOpusPreRoll=track!.store?.config.codec==='opus'&&track!.windowStart===0&&s.start<0&&s.start>=-(track!.store?.config.codecDelay??0)-0.000002;
        return (!initialOpusPreRoll&&s.start<track!.windowStart-0.000002)||s.end>track!.windowEnd+0.000002;
      }))fail('unsupported-partial-append-window');
      if(this.bytes()+samples.reduce((n,s)=>n+s.data.byteLength,0)>this.options.maxEncodedBytes){this.reset(true);this.emit('gap','encoded-byte-limit');return;}
      track.store?.add(samples);
      for(const t of this.tracks.values())t.store?.prune(Math.max(0,(p?.time??0)-1));
      void this.pump();
    }catch(error){
      this.reset(true);this.emit(error instanceof MediaPipelineError&&error.code.startsWith('unsupported')?'unsupported':'gap',error instanceof MediaPipelineError?error.code:'capture-processing-failed');
    }
  }
  /** Exactly one decode or callback can be in flight. Timers never enqueue a second job. */
  async pump():Promise<void> {
    if(!this.running)return;
    // Observe navigation/seek even while a decoder or slow consumer is in flight.
    try{this.playback();}catch{this.emit('error','playback-provider-failed');return;}
    if(this.busy)return;
    const work=this.runWindow();this.busy=work;
    try{await work;}catch{this.emit('error','window-selection-failed');}finally{if(this.busy===work)this.busy=null;}
  }
  private async runWindow():Promise<void> {
    let snapshot:PlaybackSnapshot|null;
    try{snapshot=this.playback();}catch{this.emit('error','playback-provider-failed');return;}
    if(!snapshot||snapshot.seeking)return;
    const ready=[...this.tracks.values()].map(t=>t.store).filter(t=>t!==undefined);
    const video=ready.filter(t=>t.config.kind==='video'),audio=ready.filter(t=>t.config.kind==='audio');
    if(video.length!==1||audio.length!==1){this.emit('insufficient','waiting-single-audio-video-pair');return;}
    const selected=selectWindow(video[0],audio[0],{currentTime:snapshot.time,nextStart:this.cursor,windowSeconds:this.options.windowSeconds,minLeadSeconds:this.options.minLeadSeconds,maxDecodeSeconds:this.options.maxDecodeSeconds});
    if(selected.state!=='ready'){this.emit('insufficient',selected.code,selected.leadSeconds);return;}
    const epoch=this.epoch,started=performance.now(),controller=new AbortController();this.abort=controller;
    this.emit('decoding','decoding',selected.leadSeconds);
    try{
      const result=await decodeWindow(selected.plan,video[0].config,audio[0].config,{maxOutputBytes:this.options.maxOutputBytes,maxWidth:this.options.maxWidth,maxHeight:this.options.maxHeight,fps:this.options.fps,sampleRate:this.options.sampleRate,timeoutMs:this.options.decodeTimeoutMs},controller.signal);
      const current=this.playback();if(!this.running||this.epoch!==epoch||!current)return;
      // Advance even on late/callback-error windows to avoid re-decoding the same segment forever.
      this.cursor=selected.plan.start+this.options.intervalSeconds;
      const leadSeconds=selected.plan.start-current.time;
      if(leadSeconds<this.options.minLeadSeconds){this.emit('insufficient','window-became-too-late',leadSeconds);return;}
      const output:AnalysisWindow={...result,start:selected.plan.start,end:selected.plan.end,videoId:current.videoId,windowId:`${epoch}-${++this.sequence}`,epoch,playbackTime:current.time,leadSeconds,processingMs:performance.now()-started,codecs:{video:video[0].config.codec,audio:audio[0].config.codec}};
      this.emit('delivering','model-input-ready',leadSeconds);
      await this.options.onWindow(output,this.lifecycle.signal);
      if(this.running&&this.epoch===epoch)this.emit('waiting','window-delivered',leadSeconds);
    }catch(error){
      if(this.epoch!==epoch||!this.running)return;
      this.cursor=selected.plan.start+this.options.intervalSeconds;
      this.emit(error instanceof MediaPipelineError&&error.code.includes('unsupported')?'unsupported':'error',error instanceof MediaPipelineError?error.code:error instanceof Error&&['decode-timeout','decode-cancelled'].includes(error.message)?error.message:'decode-or-consumer-failed');
    }finally{if(this.abort===controller)this.abort=undefined;}
  }
}
export const createMediaPipeline=(options:PipelineOptions):MediaPipeline=>new MediaPipeline(options);
