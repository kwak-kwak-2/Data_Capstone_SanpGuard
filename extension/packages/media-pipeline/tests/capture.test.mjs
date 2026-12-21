import { test } from 'node:test';
import assert from 'node:assert/strict';
import { captureMse } from '../dist/index.js';
function fakeRealm(){
 class SB extends EventTarget {timestampOffset=0;appendWindowStart=0;appendWindowEnd=Infinity;mode='segments';seen=[];appendBuffer(data){if(data==='fail')throw new RangeError('native');this.seen.push(data);}abort(){}remove(){}changeType(){}}
 class MS {addSourceBuffer(){return new SB();}removeSourceBuffer(){}}
 return {SourceBuffer:SB,MediaSource:MS,URL:{createObjectURL:()=> 'blob:local',revokeObjectURL:()=>{}}};
}
test('capture preserves native arguments, buffer ownership, return/error behavior and cleanup',async()=>{
 const realm=fakeRealm(),old=realm.SourceBuffer.prototype.appendBuffer,events=[];
 const handle=captureMse(e=>events.push(e),32,realm);assert.throws(()=>captureMse(()=>{},32,realm),/already-installed/);
 const ms=new realm.MediaSource(),sb=ms.addSourceBuffer('video/mp4; codecs="av01.0.08M.08"');
 const bytes=Uint8Array.of(9,1,2,9),view=bytes.subarray(1,3);sb.appendBuffer(view);bytes[1]=77;
 assert.equal(sb.seen[0],view);assert.equal(bytes.byteLength,4);assert.throws(()=>sb.appendBuffer('fail'),/native/);
 await Promise.resolve();assert.deepEqual([...events.find(e=>e.type==='append').data],[1,2]);
 realm.URL.createObjectURL(ms);assert.equal(handle.sourceIdFor({src:'blob:local'}),'source-1');
 realm.URL.revokeObjectURL('blob:local');assert.equal(handle.sourceIdFor({src:'blob:local'}),'source-1');
 handle.stop();handle.stop();assert.equal(realm.SourceBuffer.prototype.appendBuffer,old);assert.equal(handle.pendingBytes,0);
});
test('SourceBuffer removal is reported with runtime IDs',async()=>{
 const realm=fakeRealm(),events=[];const handle=captureMse(e=>events.push(e),32,realm);
 const ms=new realm.MediaSource(),sb=ms.addSourceBuffer('audio/webm; codecs="opus"');ms.removeSourceBuffer(sb);await Promise.resolve();
 assert.equal(events.at(-1).type,'remove-track');assert.equal(events.at(-1).bufferId,'buffer-1');handle.stop();
});
test('capture budget reports gaps and consumer exceptions do not break playback',async()=>{
 const realm=fakeRealm(),events=[];const handle=captureMse(e=>{events.push(e);throw Error('consumer');},2,realm);
 const sb=new realm.MediaSource().addSourceBuffer('audio/webm; codecs="opus"');
 assert.doesNotThrow(()=>sb.appendBuffer(Uint8Array.of(1,2,3)));await Promise.resolve();
 assert.equal(events.at(-1).code,'capture-byte-limit');handle.stop();
});
