import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MP4Demuxer, WebMDemuxer, vp9KeyframeCodec } from '../dist/index.js';
import { mp4InitFor, mp4Box, videoEntry, audioEntry, esds, webmVp9Fixture } from './fixtures.mjs';
test('MP4 H.264: avcC becomes the decoder description, codec from MIME or avcC',()=>{
 const avcC=mp4Box('avcC',Uint8Array.of(1,0x4d,0x40,0x1f,0xff,0xe0));
 const a=new MP4Demuxer('video/mp4; codecs="avc1.4d401f"').push(mp4InitFor('avc1',videoEntry(),[avcC])).config;
 assert.equal(a.kind,'video');assert.equal(a.codec,'avc1.4d401f');assert.deepEqual([...a.description],[1,0x4d,0x40,0x1f,0xff,0xe0]);
 const b=new MP4Demuxer('video/mp4').push(mp4InitFor('avc1',videoEntry(),[avcC])).config;assert.equal(b.codec,'avc1.4d401f');
});
test('MP4 VP9 and AAC sample entries',()=>{
 const vpcC=mp4Box('vpcC',Uint8Array.of(1,0,0,0,0,31,0x80,1,1,1,0,0));
 const v=new MP4Demuxer('video/mp4').push(mp4InitFor('vp09',videoEntry(),[vpcC])).config;assert.equal(v.codec,'vp09.00.31.08');
 const a=new MP4Demuxer('audio/mp4; codecs="mp4a.40.2"').push(mp4InitFor('mp4a',audioEntry(),[esds()])).config;
 assert.equal(a.kind,'audio');assert.equal(a.codec,'mp4a.40.2');assert.equal(a.sampleRate,44100);assert.equal(a.channels,2);assert.deepEqual([...a.description],[0x12,0x10]);
 assert.throws(()=>new MP4Demuxer('video/mp4').push(mp4InitFor('encv',videoEntry(),[])),/unsupported-mp4-codec/);
});
test('WebM VP9: keyframe flags, held last frame, profile from keyframe',()=>{
 const p=new WebMDemuxer(1<<20,'video/webm; codecs="vp9"');const r=p.push(webmVp9Fixture());
 assert.equal(r.config.kind,'video');assert.equal(r.config.codec,'vp09.00.41.08');assert.equal(r.config.width,64);
 assert.deepEqual(r.samples.map(s=>[s.start,s.end,s.key]),[[0,0.033,true],[0.033,0.066,false]]);
 assert.equal(vp9KeyframeCodec(Uint8Array.of(0x92,0x49,0x83,0x42,0x00)),'vp09.02.41.10');
 assert.equal(vp9KeyframeCodec(Uint8Array.of(0x86,0)),undefined);
});
