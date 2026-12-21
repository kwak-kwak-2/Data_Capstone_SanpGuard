import { MediaPipelineError } from './types.js';
export interface CaptureMeta {
  sourceId: string;
  bufferId: string;
  mime: string;
}
export type CaptureEvent =
  | ({type:'track'} & CaptureMeta)
  | ({type:'remove-track'} & CaptureMeta)
  | ({type:'append';sequence:number;data:Uint8Array;timestampOffset:number;windowStart:number;windowEnd:number;mode:AppendMode} & CaptureMeta)
  | ({type:'gap';code:string} & CaptureMeta)
  | {type:'unsupported';code:string};
export interface CaptureHandle {
  stop():void;
  sourceIdFor(video:HTMLMediaElement):string|undefined;
  readonly pendingBytes:number;
}
const KEY=Symbol.for('kjg-capstone.media-pipeline.mse-capture');
/** Install in MAIN realm at document_start, before any MediaSource is created. */
export function captureMse(onEvent:(event:CaptureEvent)=>void,maxPendingBytes=8*1024*1024,realm:typeof globalThis=globalThis):CaptureHandle {
  if(!Number.isFinite(maxPendingBytes)||maxPendingBytes<=0)throw new MediaPipelineError('invalid-capture-byte-limit');
  const g=realm as typeof globalThis & {[KEY]?:CaptureHandle};
  if(g[KEY])throw new MediaPipelineError('capture-already-installed');
  if(!realm.MediaSource||!realm.SourceBuffer)throw new MediaPipelineError('mse-unavailable');
  let active=true,pendingBytes=0,sourceCount=0,bufferCount=0;
  const sources=new WeakMap<MediaSource,string>(), buffers=new WeakMap<SourceBuffer,CaptureMeta>();
  const sequences=new WeakMap<SourceBuffer,number>(),urls=new Map<string,string>();
  const restorers:(()=>void)[]=[],cleanup:(()=>void)[]=[],queue:CaptureEvent[]=[];
  let queued=false;
  const deliver=(e:CaptureEvent)=>{if(!active)return;try{onEvent(e);}catch{/* Consumer errors never change native playback. */}};
  function enqueue(e:CaptureEvent):void {
    // Bound diagnostics as well as byte copies during a long synchronous append burst.
    if(queue.length>=256){queue.length=0;pendingBytes=0;queue.push({type:'unsupported',code:'capture-event-overflow'});return;}
    queue.push(e);
    if(!queued){queued=true;queueMicrotask(()=>{queued=false;while(active&&queue.length){const item=queue.shift()!;if(item.type==='append')pendingBytes-=item.data.byteLength;deliver(item);}});}
  }
  function patch<T extends object>(object:T,key:keyof T,make:(original:any)=>any):void {
    const original=object[key];if(typeof original!=='function')return;
    const wrapped=make(original);object[key]=wrapped;
    restorers.push(()=>{if(object[key]===wrapped)object[key]=original;});
  }
  const sid=(ms:MediaSource)=>{let id=sources.get(ms);if(!id){id='source-'+(++sourceCount);sources.set(ms,id);}return id;};
  function gap(b:SourceBuffer,code:string):void {const meta=buffers.get(b);if(meta)enqueue({type:'gap',code,...meta});}
  patch(realm.MediaSource.prototype,'addSourceBuffer',original=>function(this:MediaSource,mime:string){
    const b=Reflect.apply(original,this,arguments) as SourceBuffer;
    if(active)try{
      const meta={sourceId:sid(this),bufferId:'buffer-'+(++bufferCount),mime:String(mime)};
      buffers.set(b,meta);sequences.set(b,0);enqueue({type:'track',...meta});
      const error=()=>gap(b,'native-sourcebuffer-error');b.addEventListener('error',error);cleanup.push(()=>b.removeEventListener('error',error));
      if(cleanup.length>64){cleanup.shift()?.();enqueue({type:'unsupported',code:'sourcebuffer-limit'});}
    }catch{enqueue({type:'unsupported',code:'capture-registration-failed'});}
    return b;
  });
  patch(realm.SourceBuffer.prototype,'appendBuffer',original=>function(this:SourceBuffer,input:BufferSource){
    if(!active)return Reflect.apply(original,this,arguments);
    const meta=buffers.get(this);let event:CaptureEvent|undefined;
    if(!meta)event={type:'unsupported',code:'late-hook-missing-init'};
    else try{
      const sequence=(sequences.get(this)??0)+1;sequences.set(this,sequence);
      if(input.byteLength+pendingBytes>maxPendingBytes)event={type:'gap',code:'capture-byte-limit',...meta};
      else {
        const data=ArrayBuffer.isView(input)?new Uint8Array(input.buffer,input.byteOffset,input.byteLength).slice():new Uint8Array(input).slice();
        event={type:'append',sequence,data,timestampOffset:this.timestampOffset,windowStart:this.appendWindowStart,windowEnd:this.appendWindowEnd,mode:this.mode,...meta};
      }
    }catch{event={type:'gap',code:'capture-copy-failed',...meta!};}
    // Call native exactly once, with the original receiver and original arguments.
    // Synchronous native exceptions remain visible to the player, not swallowed.
    const result=Reflect.apply(original,this,arguments);
    if(event){if(event.type==='append')pendingBytes+=event.data.byteLength;enqueue(event);}return result;
  });
  patch(realm.MediaSource.prototype,'removeSourceBuffer',original=>function(this:MediaSource,buffer:SourceBuffer){
    const result=Reflect.apply(original,this,arguments),meta=buffers.get(buffer);
    if(active&&meta){enqueue({type:'remove-track',...meta});buffers.delete(buffer);}return result;
  });
  patch(realm.SourceBuffer.prototype,'changeType',original=>function(this:SourceBuffer,mime:string){
    const result=Reflect.apply(original,this,arguments),meta=buffers.get(this);
    if(active&&meta){meta.mime=String(mime);gap(this,'stream-change');enqueue({type:'track',...meta});}return result;
  });
  patch(realm.SourceBuffer.prototype,'abort',original=>function(this:SourceBuffer){const result=Reflect.apply(original,this,arguments);if(active)gap(this,'sourcebuffer-abort');return result;});
  patch(realm.SourceBuffer.prototype,'remove',original=>function(this:SourceBuffer){const result=Reflect.apply(original,this,arguments);if(active)gap(this,'sourcebuffer-remove');return result;});
  patch(realm.URL,'createObjectURL',original=>function(object:Blob|MediaSource){
    const result=Reflect.apply(original,realm.URL,arguments) as string;
    if(active&&object instanceof realm.MediaSource){if(urls.size>=64)urls.delete(urls.keys().next().value!);urls.set(result,sid(object));}return result;
  });
  // Revocation does not detach an already attached video. Keep the bounded ID mapping
  // until eviction/stop so currentSrc still identifies the source after revocation.
  const handle:CaptureHandle={
    get pendingBytes(){return pendingBytes;},
    sourceIdFor(video){return urls.get(video.currentSrc||video.src);},
    stop(){if(!active)return;active=false;queue.length=0;pendingBytes=0;cleanup.splice(0).forEach(fn=>fn());restorers.reverse().forEach(fn=>fn());urls.clear();if(g[KEY]===handle)delete g[KEY];}
  };
  g[KEY]=handle;return handle;
}
