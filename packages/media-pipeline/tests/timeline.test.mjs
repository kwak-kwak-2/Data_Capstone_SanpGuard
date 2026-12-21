import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SampleStore, continuousRanges, intersectRanges, selectWindow, alignPCM } from '../dist/index.js';
const sample=(start,key=true)=>({start,end:start+1,dts:start,key,data:Uint8Array.of(1)});
function stores(){const v=new SampleStore({kind:'video',codec:'av01',container:'mp4'}),a=new SampleStore({kind:'audio',codec:'opus',container:'webm'});v.add([sample(10),sample(11,false),sample(12,false),sample(13)]);a.add([sample(9),sample(10),sample(11),sample(12),sample(13)]);return {v,a};}
test('common coverage never bridges missing media',()=>{
 assert.deepEqual(continuousRanges([{start:1,end:2},{start:3,end:4}]),[{start:1,end:2},{start:3,end:4}]);
 assert.deepEqual(intersectRanges([{start:1,end:5}],[{start:2,end:3},{start:4,end:7}]),[{start:2,end:3},{start:4,end:5}]);
 const {v,a}=stores();a.samples=a.samples.filter(s=>s.start!==11);
 assert.equal(selectWindow(v,a,{currentTime:8,nextStart:10,windowSeconds:3,minLeadSeconds:2,maxDecodeSeconds:10}).state,'insufficient');
});
test('selection is ahead, decodes from keyframe and respects cursor',()=>{
 const {v,a}=stores(),o={currentTime:8,nextStart:11,windowSeconds:2,minLeadSeconds:2,maxDecodeSeconds:10};
 const r=selectWindow(v,a,o);assert.equal(r.state,'ready');assert.equal(r.plan.start,11);assert.equal(r.plan.video[0].start,10);assert.equal(r.plan.video[0].key,true);
 assert.equal(selectWindow(v,a,{...o,nextStart:14}).state,'insufficient');
 assert.equal(selectWindow(v,a,{...o,currentTime:13}).state,'insufficient');
 assert.equal(selectWindow(v,a,{...o,maxDecodeSeconds:1}).state,'insufficient');
});
test('identical re-appends are ignored; other bytes replace what they overlap (MSE semantics)',()=>{
 const {v}=stores();v.add([sample(10)]);assert.equal(v.samples.length,4);
 // ABR switch: a new quality re-appends [11,13) starting at a keyframe; the old 11,12 are replaced, 13 is kept
 const hd={kind:'video',codec:'av01',container:'mp4',width:1920,height:1080};
 v.add([{...sample(11),data:Uint8Array.of(2),config:hd},{...sample(12,false),data:Uint8Array.of(2),config:hd}]);
 assert.deepEqual(v.samples.map(s=>[s.start,s.config===hd]),[[10,false],[11,true],[12,true],[13,false]]);
 // replacing a keyframe alone drops the old deltas that predicted from it, up to the next keyframe
 const w=stores().v;w.add([{...sample(10),data:Uint8Array.of(9)}]);assert.deepEqual(w.samples.map(s=>s.start),[10,13]);
 v.prune(12);assert.equal(v.samples[0].key,true);
});
test('a window across a quality switch needs a keyframe where the config changes',()=>{
 const {v,a}=stores(),o={currentTime:8,nextStart:12,windowSeconds:1,minLeadSeconds:2,maxDecodeSeconds:10};
 const hd={kind:'video',codec:'av01',container:'mp4'};
 v.add([{...sample(12,false),data:Uint8Array.of(3),config:hd}]);  // switch at a non-key frame: not decodable from 10
 assert.equal(selectWindow(v,a,o).plan.start,13);  // skips to the next keyframe
 v.add([{...sample(12,true),data:Uint8Array.of(4),config:hd}]);
 const r=selectWindow(v,a,o);assert.equal(r.state,'ready');assert.equal(r.plan.start,12);assert.deepEqual(r.plan.video.map(s=>s.start),[12]);
});
test('PCM is trimmed on sample boundaries without filling gaps',()=>{
 const chunks=[{start:0,sampleRate:10,channels:1,planes:[Float32Array.from([0,1,2,3,4])]},{start:0.5,sampleRate:10,channels:1,planes:[Float32Array.from([5,6,7,8,9])]}];
 const pcm=alignPCM(chunks,0.2,0.8);assert.deepEqual([...pcm.planes[0]],[2,3,4,5,6,7]);assert.equal(pcm.start,0.2);
 assert.throws(()=>alignPCM([chunks[0],{...chunks[1],start:0.8}],0,1.3),/audio-gap/);
 assert.throws(()=>alignPCM(chunks,0,1,undefined,4),/byte-limit/);
 assert.equal(alignPCM(chunks,0,1,5).planes[0].length,5);
});
test('H.264 B-frames: a reference decoded later but shown after the window is still included',()=>{
 // decode order I(pts 10) P(pts 13) B(pts 11) B(pts 12), each 1s; window [10,12) needs P to decode the Bs
 const f=(pts,dts,key)=>({start:pts,end:pts+1,dts,key,data:Uint8Array.of(1)});
 const v=new SampleStore({kind:'video',codec:'avc1',container:'mp4'}),a=new SampleStore({kind:'audio',codec:'mp4a.40.2',container:'mp4'});
 v.add([f(10,9.0,true),f(13,9.1,false),f(11,9.2,false),f(12,9.3,false)]);a.add([sample(9),sample(10),sample(11),sample(12),sample(13)]);
 const r=selectWindow(v,a,{currentTime:7,nextStart:10,windowSeconds:2,minLeadSeconds:2,maxDecodeSeconds:10});
 assert.equal(r.state,'ready');assert.deepEqual(r.plan.video.map(s=>s.start),[10,13,11]);
});
