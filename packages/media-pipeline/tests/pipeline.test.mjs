import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createMediaPipeline, pcmWav, windowMeasurement } from '../dist/index.js';
import { mp4Fixture, webmFixture, mp4InitFor, mp4Box, videoEntry } from './fixtures.mjs';
const wait=()=>new Promise(r=>setTimeout(r,30));
function fakeCodecs(hanging=false){
 const old={VideoDecoder:globalThis.VideoDecoder,AudioDecoder:globalThis.AudioDecoder,EncodedVideoChunk:globalThis.EncodedVideoChunk,EncodedAudioChunk:globalThis.EncodedAudioChunk,OffscreenCanvas:globalThis.OffscreenCanvas};
 class Chunk {constructor(o){Object.assign(this,o);}}
 class VD {static configs=[];static async isConfigSupported(){return {supported:true};}state='unconfigured';constructor(callbacks){this.callbacks=callbacks;}configure(c){this.state='configured';VD.configs.push(c);}decode(c){this.callbacks.output({...c,close(){}});}async flush(){if(hanging)await new Promise(()=>{});}close(){this.state='closed';}}
 class AD extends VD {decode(c){this.callbacks.output({timestamp:c.timestamp,sampleRate:48000,numberOfChannels:2,numberOfFrames:Math.round(c.duration/1e6*48000),copyTo(p){p.fill(0.1);},close(){}});}}
 class Canvas {constructor(width,height){this.width=width;this.height=height;}getContext(){return {drawImage(){},getImageData:()=>({data:new Uint8ClampedArray(this.width*this.height*4)})};}}
 Object.assign(globalThis,{VideoDecoder:VD,AudioDecoder:AD,EncodedVideoChunk:Chunk,EncodedAudioChunk:Chunk,OffscreenCanvas:Canvas});
 return ()=>Object.assign(globalThis,old);
}
function feed(pipeline,videoSequence=1,timestampOffset=0){
 const meta={sourceId:'source-x',bufferId:'v',mime:'video/mp4; codecs="av01.0.08M.08"'};
 const {init,media}=mp4Fixture();const append={type:'append',timestampOffset,windowStart:0,windowEnd:Infinity,mode:'segments'};
 pipeline.ingest({type:'track',...meta});pipeline.ingest({...append,...meta,sequence:videoSequence,data:init});pipeline.ingest({...append,...meta,sequence:videoSequence+1,data:media});
 const am={sourceId:'source-x',bufferId:'a',mime:'audio/webm; codecs="opus"'};pipeline.ingest({type:'track',...am});pipeline.ingest({...append,...am,sequence:1,data:webmFixture()});
}
test('single-flight pump delivers decoded output once, applies backpressure and stops cleanly',async()=>{
 const restore=fakeCodecs();let releases,outputs=0;const states=[];
 const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),windowSeconds:0.02,intervalSeconds:0.5,minLeadSeconds:0,pollMs:10,maxWidth:16,onStatus:s=>states.push(s),onWindow:async w=>{outputs++;assert.equal(w.start,1);assert.equal(w.audio.channels,2);await new Promise(r=>{releases=r;});}});
 try{pipeline.start({capture:false});pipeline.start({capture:false});feed(pipeline);await wait();assert.equal(outputs,1);await wait();assert.equal(outputs,1);pipeline.stop();releases();await wait();assert.equal(outputs,1);assert.equal(pipeline.getStatus().state,'stopped');assert.equal(pipeline.getStatus().retainedBytes,0);}finally{pipeline.stop();restore();}
});
test('seek, video change, gaps, unsupported streams and capture loss reset epochs',async()=>{
 let p={videoId:'one',time:0};const pipeline=createMediaPipeline({getPlayback:()=>p,onWindow:()=>{},pollMs:1000});pipeline.start({capture:false});
 try {
 feed(pipeline);const initial=pipeline.getStatus().epoch;
 pipeline.ingest({type:'gap',sourceId:'source-x',bufferId:'v',mime:'video/mp4',code:'capture-byte-limit'});assert.equal(pipeline.getStatus().state,'gap');assert.ok(pipeline.getStatus().epoch>initial);
 p={...p,seeking:true};await pipeline.pump();assert.equal(pipeline.getStatus().code,'seek-reset');
 p={videoId:'two',time:0};await pipeline.pump();assert.ok(pipeline.getStatus().epoch>initial+1);
 pipeline.ingest({type:'track',sourceId:'new',bufferId:'x',mime:'video/mp4; codecs="mp4v.20.9"'});assert.equal(pipeline.getStatus().state,'unsupported');
 } finally {pipeline.stop();}
});
test('DRM blocks capture rather than attempting key/session access',()=>{
 const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'drm',time:0,drm:true}),onWindow:()=>{}});pipeline.start({capture:false});feed(pipeline);assert.equal(pipeline.getStatus().code,'drm-not-supported');pipeline.stop();
});
test('initialization captured before video attachment can produce output once playback appears',async()=>{
 const restore=fakeCodecs();let snapshot=null,outputs=0;
 const pipeline=createMediaPipeline({getPlayback:()=>snapshot,windowSeconds:0.02,intervalSeconds:1,minLeadSeconds:0,pollMs:10,maxWidth:16,onWindow:()=>{outputs++;}});
 try{pipeline.start({capture:false});feed(pipeline);snapshot={videoId:'fixture',time:0};await pipeline.pump();await wait();assert.equal(outputs,1);}finally{pipeline.stop();restore();}
});
test('encoded byte limits invalidate the epoch instead of joining missing samples',()=>{
 const states=[];const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),maxEncodedBytes:1,onWindow:()=>{},onStatus:s=>states.push(s)});
 try{pipeline.start({capture:false});feed(pipeline);assert.ok(states.some(s=>s.code==='encoded-byte-limit'));assert.ok(pipeline.getStatus().epoch>0);}finally{pipeline.stop();}
});
test('decoder timeout and output budget produce explicit failure without model delivery',async()=>{
 for(const hanging of [true,false]){
  const restore=fakeCodecs(hanging),states=[];let outputs=0;
  const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),windowSeconds:0.02,intervalSeconds:1,minLeadSeconds:0,pollMs:10,maxWidth:16,decodeTimeoutMs:5,maxOutputBytes:hanging?100000:1,onStatus:s=>states.push(s),onWindow:()=>{outputs++;}});
  try{pipeline.start({capture:false});feed(pipeline);await wait();assert.equal(outputs,0);assert.ok(states.some(s=>s.code===(hanging?'decode-timeout':'output-byte-limit')));}finally{pipeline.stop();restore();}
 }
});
test('consumer abort signal is invalidated on stop',async()=>{
 const restore=fakeCodecs();let signal;
 const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),windowSeconds:0.02,minLeadSeconds:0,pollMs:10,maxWidth:16,onWindow:(_,s)=>{signal=s;}});
 try{pipeline.start({capture:false});feed(pipeline);await wait();assert.equal(signal.aborted,false);pipeline.stop();assert.equal(signal.aborted,true);}finally{pipeline.stop();restore();}
});
test('initial nonzero MSE timestamp offsets align both tracks without discarding the other init',async()=>{
 const restore=fakeCodecs();const outputs=[];
 const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),windowSeconds:0.02,minLeadSeconds:0,pollMs:10,maxWidth:16,onWindow:w=>outputs.push(w)});
 try{pipeline.start({capture:false});feed(pipeline,1,10);await wait();assert.equal(outputs.length,1);assert.equal(outputs[0].start,11);assert.equal(outputs[0].audio.start,11);assert.equal(outputs[0].frames[0].timestamp,11);}finally{pipeline.stop();restore();}
});
test('opaque IDs prevent accidentally exporting media URLs and DRM does not poison later videos',async()=>{
 let snapshot={videoId:'https://invalid.example/?token=not-a-real-token',time:0};const states=[];
 const pipeline=createMediaPipeline({getPlayback:()=>snapshot,onWindow:()=>{},onStatus:s=>states.push(s)});
 try{pipeline.start({capture:false});feed(pipeline);assert.ok(!JSON.stringify(states).includes('invalid.example'));snapshot={videoId:'locked',time:0,drm:true};await pipeline.pump();assert.equal(pipeline.getStatus().code,'drm-not-supported');snapshot={videoId:'public',time:0};await pipeline.pump();assert.notEqual(pipeline.getStatus().code,'drm-not-supported');}finally{pipeline.stop();}
});
test('WAV header and sanitized measurements preserve audio format without raw media URLs',async()=>{
 const audio={start:1,sampleRate:48000,channels:2,planes:[Float32Array.of(-1,1),Float32Array.of(0,0.5)]};const b=await pcmWav(audio).arrayBuffer(),d=new DataView(b);
 assert.equal(d.getUint32(24,true),48000);assert.equal(d.getUint16(22,true),2);assert.equal(d.getUint32(40,true),8);assert.equal(d.getInt16(44,true),-32768);
 const w={videoId:'fixture',windowId:'1',epoch:1,start:1,end:2,frames:[],audio,playbackTime:0,leadSeconds:1,processingMs:2,codecs:{video:'av01',audio:'opus'}};
 const json=JSON.stringify(windowMeasurement(w));assert.ok(json.includes('new-execution'));assert.ok(!json.includes('planes'));assert.ok(!json.includes('https://'));
});
test('an ABR quality switch (new init, re-appended range) keeps the epoch and decodes with the new config',async()=>{
 const restore=fakeCodecs();const outputs=[],states=[];
 const pipeline=createMediaPipeline({getPlayback:()=>({videoId:'fixture',time:0}),windowSeconds:0.02,intervalSeconds:1,minLeadSeconds:0,pollMs:10,maxWidth:16,onStatus:s=>states.push(s),onWindow:w=>{outputs.push(w);}});
 try{
  pipeline.start({capture:false});
  const meta={sourceId:'source-x',bufferId:'v',mime:'video/mp4; codecs="av01.0.08M.08"'},append={type:'append',timestampOffset:0,windowStart:0,windowEnd:Infinity,mode:'segments'};
  const {init,media}=mp4Fixture();const hdInit=mp4InitFor('av01',videoEntry(128,72),[mp4Box('av1C',Uint8Array.of(0x81,0,0,0))]);
  pipeline.ingest({type:'track',...meta});pipeline.ingest({...append,...meta,sequence:1,data:init});pipeline.ingest({...append,...meta,sequence:2,data:media});
  pipeline.ingest({type:'gap',...meta,code:'sourcebuffer-remove'});pipeline.ingest({type:'gap',...meta,code:'sourcebuffer-abort'});
  const hdMedia=media.slice();hdMedia[hdMedia.length-1]^=0xff;  // same times, other quality's bytes
  pipeline.ingest({...append,...meta,sequence:3,data:hdInit});pipeline.ingest({...append,...meta,sequence:4,data:hdMedia});
  const am={sourceId:'source-x',bufferId:'a',mime:'audio/webm; codecs="opus"'};pipeline.ingest({type:'track',...am});pipeline.ingest({...append,...am,sequence:1,data:webmFixture()});
  await wait();  assert.equal(pipeline.getStatus().epoch,0);assert.ok(!states.some(s=>s.state==='gap'||s.code==='track-initialization-changed'));
  assert.ok(outputs.length>=1);assert.equal(outputs[0].epoch,0);
  assert.equal(globalThis.VideoDecoder.configs.filter(c=>c.codedWidth).at(-1).codedWidth,128);
 }finally{pipeline.stop();restore();}
});
