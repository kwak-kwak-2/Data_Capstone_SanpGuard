import type { AnalysisWindow, PCMData } from './types.js';
import { fail } from './parsers/binary.js';
export function pcmWav(audio:PCMData):Blob {
  const frames=audio.planes[0]?.length??0;
  if(!frames||audio.channels!==audio.planes.length||audio.planes.some(p=>p.length!==frames))fail('invalid-export-pcm');
  const size=frames*audio.channels*2;if(size>0xffffffff-36)fail('wav-size-limit');
  const b=new ArrayBuffer(44+size),d=new DataView(b),str=(p:number,s:string)=>{for(let i=0;i<s.length;i++)d.setUint8(p+i,s.charCodeAt(i));};
  str(0,'RIFF');d.setUint32(4,36+size,true);str(8,'WAVE');str(12,'fmt ');d.setUint32(16,16,true);d.setUint16(20,1,true);d.setUint16(22,audio.channels,true);d.setUint32(24,audio.sampleRate,true);d.setUint32(28,audio.sampleRate*audio.channels*2,true);d.setUint16(32,audio.channels*2,true);d.setUint16(34,16,true);str(36,'data');d.setUint32(40,size,true);
  for(let i=0;i<frames;i++)for(let c=0;c<audio.channels;c++){const x=Math.max(-1,Math.min(1,audio.planes[c][i]));d.setInt16(44+(i*audio.channels+c)*2,x<0?x*32768:x*32767,true);}
  return new Blob([b],{type:'audio/wav'});
}
export function windowMeasurement(window:AnalysisWindow):object {
  return {schemaVersion:1,runType:'new-execution',exportedAt:new Date().toISOString(),videoId:window.videoId,windowId:window.windowId,epoch:window.epoch,start:window.start,end:window.end,playbackTimeAtCompletion:window.playbackTime,leadSecondsAtCompletion:window.leadSeconds,processingMs:window.processingMs,codecs:window.codecs,frames:window.frames.map(f=>({pts:f.timestamp,duration:f.duration,width:f.width,height:f.height})),audio:{start:window.audio.start,sampleRate:window.audio.sampleRate,channels:window.audio.channels,framesPerChannel:window.audio.planes[0].length},notes:['No model inference or event classification performed.','Lead is measured at pipeline completion before the consumer callback.','WAV export quantizes float PCM to signed 16-bit; callback PCM is unchanged.']};
}
/** Explicit validation-only export. Normal model delivery never writes files. */
export async function exportWindow(window:AnalysisWindow,save:(name:string,blob:Blob)=>void|Promise<void>):Promise<void> {
  const stem=`window-${window.epoch}-${window.start.toFixed(3)}`;
  for(let i=0;i<window.frames.length;i++){
    const f=window.frames[i],canvas=new OffscreenCanvas(f.width,f.height),ctx=canvas.getContext('2d');if(!ctx)fail('canvas-unavailable');
    const data=ctx.createImageData(f.width,f.height);data.data.set(f.rgba);ctx.putImageData(data,0,0);
    await save(`${stem}-frame-${String(i).padStart(4,'0')}.png`,await canvas.convertToBlob({type:'image/png'}));canvas.width=1;canvas.height=1;
  }
  await save(`${stem}.wav`,pcmWav(window.audio));
  await save(`${stem}.json`,new Blob([JSON.stringify(windowMeasurement(window),null,2)],{type:'application/json'}));
}
