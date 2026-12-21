import type { PCMData, TrackConfig, VideoFrameData } from './types.js';
import type { WindowPlan } from './timeline.js';
import { fail } from './parsers/binary.js';
export interface DecodeOptions {maxOutputBytes:number;maxWidth?:number;maxHeight?:number;fps?:number;sampleRate?:number;timeoutMs:number}
export interface DecodedWindow {frames:VideoFrameData[];audio:PCMData}
export function alignPCM(chunks:PCMData[],start:number,end:number,targetRate?:number,maxBytes=64*1024*1024):PCMData {
  chunks.sort((a,b)=>a.start-b.start);const first=chunks[0];if(!first)fail('missing-decoded-audio');
  const rate=first.sampleRate,channels=first.channels;
  const count=Math.round((end-start)*rate);if(count<=0||count*channels*4>maxBytes)fail('output-byte-limit');
  const planes=Array.from({length:channels},()=>new Float32Array(count));let covered=0;
  for(const chunk of chunks){
    if(chunk.sampleRate!==rate||chunk.channels!==channels||chunk.planes.length!==channels||chunk.planes.some(p=>p.length!==chunk.planes[0].length))fail('audio-format-discontinuity');
    const origin=Math.round((chunk.start-start)*rate),from=Math.max(0,-origin),to=Math.min(chunk.planes[0].length,count-origin);
    if(to<=from)continue;let at=origin+from;
    if(at>covered+1)fail('decoded-audio-gap');
    if(at<covered-1){const overlap=covered-at;if(overlap>=to-from)continue;for(let c=0;c<channels;c++)planes[c].set(chunk.planes[c].subarray(from+overlap,to),covered);covered+=to-from-overlap;}
    else {at=covered;for(let c=0;c<channels;c++)planes[c].set(chunk.planes[c].subarray(from,to),at);covered=at+to-from;}
  }
  if(covered<count-1)fail('decoded-audio-incomplete');
  // One-sample timestamp rounding tolerance is handled by trimming output, never padding silence.
  const nativePlanes=covered<count?planes.map(p=>p.slice(0,covered)):planes;
  if(!targetRate||targetRate===rate)return {start,sampleRate:rate,channels,planes:nativePlanes};
  const length=Math.floor(nativePlanes[0].length*targetRate/rate);if(length*channels*4+count*channels*4>maxBytes)fail('output-byte-limit');
  // Windowed sinc low-pass avoids aliasing when reducing sample rate. Native rate remains the default.
  const cutoff=Math.min(1,targetRate/rate)*0.9,radius=16;
  const result=nativePlanes.map(input=>{
    const output=new Float32Array(length);
    for(let i=0;i<length;i++){
      const pos=i*rate/targetRate,center=Math.floor(pos);let sum=0,weight=0;
      for(let j=center-radius+1;j<=center+radius;j++)if(j>=0&&j<input.length){const x=pos-j,win=0.5*(1+Math.cos(Math.PI*x/radius)),arg=Math.PI*x*cutoff,w=(Math.abs(arg)<1e-10?cutoff:Math.sin(arg)/(Math.PI*x))*win;sum+=input[j]*w;weight+=w;}
      output[i]=weight?sum/weight:0;
    }return output;
  });return {start,sampleRate:targetRate,channels,planes:result};
}
export async function decodeWindow(plan:WindowPlan,video:TrackConfig,audio:TrackConfig,options:DecodeOptions,signal?:AbortSignal):Promise<DecodedWindow> {
  if(!globalThis.VideoDecoder||!globalThis.AudioDecoder)fail('webcodecs-unavailable');
  const vcFor=(c:TrackConfig):VideoDecoderConfig=>({codec:c.codec,codedWidth:c.width,codedHeight:c.height,...(c.description?{description:c.description}:{})});
  const acFor=(c:TrackConfig):AudioDecoderConfig=>{
    const ac:AudioDecoderConfig={codec:c.codec,sampleRate:c.sampleRate!,numberOfChannels:c.channels!,description:c.description};
    // A new Opus decoder applies pre-skip. Random-access windows already supply pre-roll;
    // clear header pre-skip on the private description copy so it is not applied a second time.
    if(c.codec==='opus'&&c.description){const description=c.description.slice();if(description.length>=12){description[10]=0;description[11]=0;}ac.description=description;}
    return ac;
  };
  // Samples carry the config of the init segment they followed; a window can span an ABR quality switch.
  const vcs=new Map<TrackConfig,VideoDecoderConfig>(),acs=new Map<TrackConfig,AudioDecoderConfig>();
  for(const s of plan.video){const c=s.config??video;if(!vcs.has(c))vcs.set(c,vcFor(c));}
  for(const s of plan.audio){const c=s.config??audio;if(!acs.has(c))acs.set(c,acFor(c));}
  if(!vcs.size)vcs.set(video,vcFor(video));if(!acs.size)acs.set(audio,acFor(audio));
  const support=await Promise.all([...[...vcs.values()].map(c=>VideoDecoder.isConfigSupported(c)),...[...acs.values()].map(c=>AudioDecoder.isConfigSupported(c))]);
  if(support.some(x=>!x.supported))fail('decoder-config-unsupported');if(signal?.aborted)fail('decode-cancelled');
  let failed:string|undefined,bytes=0,nextFrame=plan.start,lastVideoEnd=plan.start,videoBegins=false;
  const frames:VideoFrameData[]=[],chunks:PCMData[]=[];
  const scale=Math.min(1,(options.maxWidth??video.width!)/video.width!,(options.maxHeight??video.height!)/video.height!);
  const width=Math.max(1,Math.round(video.width!*scale)),height=Math.max(1,Math.round(video.height!*scale));
  if(width*height*4>options.maxOutputBytes)fail('output-byte-limit');
  const canvas=new OffscreenCanvas(width,height),ctx=canvas.getContext('2d');if(!ctx)fail('canvas-unavailable');
  const reserve=(size:number)=>{bytes+=size;if(bytes>options.maxOutputBytes)fail('output-byte-limit');};
  const vd=new VideoDecoder({error:()=>{failed='video-decode-failed';},output(frame){
    try {
      if(failed||signal?.aborted)return;
      const start=frame.timestamp/1e6,duration=(frame.duration??0)/1e6;
      if(start<plan.start-0.000002||start>=plan.end)return;
      if(!videoBegins&&start>plan.start+0.0001)fail('decoded-video-start-gap');
      if(videoBegins&&start>lastVideoEnd+0.0001)fail('decoded-video-gap');
      videoBegins=true;lastVideoEnd=Math.max(lastVideoEnd,start+duration);
      if(options.fps&&start+0.000002<nextFrame)return;
      reserve(width*height*4);ctx.drawImage(frame,0,0,width,height);
      frames.push({timestamp:start,duration,width,height,rgba:ctx.getImageData(0,0,width,height).data});
      if(options.fps)nextFrame=start+1/options.fps;
    }catch(e){failed=e instanceof Error&&e.name==='MediaPipelineError'?e.message:'video-output-failed';}finally{frame.close();}
  }});
  const ad=new AudioDecoder({error:()=>{failed='audio-decode-failed';},output(data){
    try{
      if(failed||signal?.aborted)return;
      reserve(data.numberOfFrames*data.numberOfChannels*4);
      const planes=Array.from({length:data.numberOfChannels},(_,planeIndex)=>{const plane=new Float32Array(data.numberOfFrames);data.copyTo(plane,{planeIndex,format:'f32-planar'});return plane;});
      chunks.push({start:data.timestamp/1e6,sampleRate:data.sampleRate,channels:data.numberOfChannels,planes});
    }catch{failed='audio-output-byte-limit';}finally{data.close();}
  }});
  let timer:ReturnType<typeof setTimeout>|undefined;
  let abort:()=>void=()=>{};
  const cancelled=new Promise<never>((_,reject)=>{abort=()=>reject(new Error('decode-cancelled'));signal?.addEventListener('abort',abort,{once:true});});
  const timeout=new Promise<never>((_,reject)=>{timer=setTimeout(()=>reject(new Error('decode-timeout')),options.timeoutMs);});
  cancelled.catch(()=>{});timeout.catch(()=>{});
  const guard=<T>(p:Promise<T>)=>Promise.race([p,timeout,cancelled]);
  try {
    // Bound decoder input queues; hardware decoder latency is not a reason to queue all future data.
    let vcur:TrackConfig|undefined;
    for(let i=0;i<plan.video.length;i++){
      if(signal?.aborted)fail('decode-cancelled');
      const s=plan.video[i],c=s.config??video;
      if(c!==vcur){if(vcur)await guard(vd.flush());vd.configure(vcs.get(c)!);vcur=c;}
      vd.decode(new EncodedVideoChunk({type:s.key?'key':'delta',timestamp:Math.round(s.start*1e6),duration:Math.round((s.end-s.start)*1e6),data:s.data}));
      if(i%16===15)await new Promise<void>(resolve=>setTimeout(resolve,0));if(failed)fail(failed);
    }
    let acur:TrackConfig|undefined;
    for(const s of plan.audio){
      const c=s.config??audio;
      if(c!==acur){if(acur)await guard(ad.flush());ad.configure(acs.get(c)!);acur=c;}
      ad.decode(new EncodedAudioChunk({type:'key',timestamp:Math.round(s.start*1e6),duration:Math.round((s.end-s.start)*1e6),data:s.data}));if(failed)fail(failed);
    }
    if(!vcur)vd.configure(vcs.values().next().value!);if(!acur)ad.configure(acs.values().next().value!);
    await guard(Promise.all([vd.flush(),ad.flush()]));
    if(failed)fail(failed);if(!frames.length||lastVideoEnd<plan.end-0.0001)fail('decoded-video-incomplete');
    const decodedAudio=alignPCM(chunks,plan.start,plan.end,options.sampleRate,options.maxOutputBytes-bytes);
    return {frames,audio:decodedAudio};
  } finally {
    clearTimeout(timer);signal?.removeEventListener('abort',abort);
    if(vd.state!=='closed')vd.close();if(ad.state!=='closed')ad.close();canvas.width=1;canvas.height=1;
  }
}
