import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MP4Demuxer, WebMDemuxer, mp4Boxes, opusDuration, vint } from '../dist/index.js';
import { mp4Fixture, webmFixture, concat, element } from './fixtures.mjs';
test('MP4 init and fragment split at every byte preserve PTS, keyframes and bytes',()=>{
 const {init,media}=mp4Fixture();const p=new MP4Demuxer('video/mp4; codecs="av01.0.08M.08"');let config,samples=[];
 for(const x of concat(init,media)){const r=p.push(Uint8Array.of(x));config=r.config??config;samples.push(...r.samples);}
 assert.equal(config.codec,'av01.0.08M.08');assert.equal(config.width,64);assert.equal(samples.length,2);
 assert.deepEqual(samples.map(s=>[s.start,s.end,s.key]),[[1,1.5,true],[1.5,2,false]]);assert.deepEqual([...samples[0].data],[1,2,3]);
 assert.equal(p.pendingBytes,0);
});
test('MP4 rejects bad lengths, unsupported codecs and missing initialization',()=>{
 assert.throws(()=>mp4Boxes(Uint8Array.of(0,0,0,4,109,111,111,118)),/box-size/);
 const {media}=mp4Fixture();assert.throws(()=>new MP4Demuxer('video/mp4').push(media),/missing-mp4-init/);
 const {init}=mp4Fixture();assert.throws(()=>new MP4Demuxer('video/mp4; codecs="vp09"').push(init),/invalid-av1-config/);
 assert.throws(()=>new MP4Demuxer('video/mp4',8).push(init),/byte-limit/);
});
test('WebM arbitrary append splits, cluster timestamps and CodecDelay',()=>{
 const p=new WebMDemuxer();let config,samples=[];for(const b of webmFixture()){const r=p.push(Uint8Array.of(b));config=r.config??config;samples.push(...r.samples);}
 assert.equal(config.codec,'opus');assert.equal(config.channels,2);assert.equal(samples.length,2);
 assert.ok(Math.abs(samples[0].start-0.9935)<1e-9);assert.ok(Math.abs(samples[1].end-1.0335)<1e-9);
 assert.equal(p.pendingBytes,0);
});
test('WebM rejects lacing and incomplete state after capture loss',()=>{
 assert.throws(()=>new WebMDemuxer().push(webmFixture(true)),/lacing/);
 const p=new WebMDemuxer();p.push(webmFixture());p.reset(true);
 assert.throws(()=>p.push(element(0xa3,Uint8Array.of(0x81,0,0,0,0xf8,0))),/cluster-time/);
 assert.throws(()=>vint(Uint8Array.of(0),0),/vint/);
 assert.equal(opusDuration(Uint8Array.of(0xf8,0)),0.02);
});
test('WebM positive discard padding trims valid coverage at the final packet',()=>{
 const r=new WebMDemuxer().push(webmFixture(false,true));assert.equal(r.samples.length,2);assert.ok(Math.abs(r.samples[1].end-1.0325)<1e-9);
});
test('MP4 capture loss discards a partial mdat and requires a fresh fragment boundary',()=>{
 const {init,media}=mp4Fixture(),p=new MP4Demuxer('video/mp4; codecs="av01.0.08M.08"');p.push(init);p.push(media.slice(0,media.length-2));p.reset(true);
 assert.equal(p.push(media.slice(-2)).samples.length,0);assert.throws(()=>p.push(media),/box-size|boundary/);p.reset(true);assert.equal(p.push(media).samples.length,2);
});
