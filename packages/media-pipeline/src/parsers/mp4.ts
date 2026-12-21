import type { Demuxer, DemuxResult, EncodedSample, TrackConfig } from '../types.js';
import { PendingBytes, fail, i32, need, text, u16, u32, u64 } from './binary.js';
interface Box { type: string; start: number; data: number; end: number }
function header(b: Uint8Array, p: number, max: number): Box | null {
  if (p+8>b.length) return null;
  let size=u32(b,p), h=8;
  if (size===1) { if(p+16>b.length) return null; size=u64(b,p+8); h=16; }
  if (size<h || size>max) fail('unsupported-mp4-box-size');
  return {type:text(b.subarray(p+4,p+8)),start:p,data:p+h,end:p+size};
}
export function mp4Boxes(b: Uint8Array, start=0, end=b.length): Box[] {
  const out: Box[]=[];
  for(let p=start;p<end;) { const x=header(b,p,b.length); if(!x||x.end>end) fail('truncated-mp4-box'); out.push(x); p=x.end; }
  return out;
}
const hex2=(n:number)=>n.toString(16).padStart(2,'0');
const dec2=(n:number)=>String(n).padStart(2,'0');
const mimeCodec=(mime:string,re:RegExp)=>mime.match(new RegExp('codecs\\s*=\\s*["\']?[^"\']*?\\b('+re.source+')','i'))?.[1];
/** MPEG-4 descriptor length: 1-4 bytes, 7 bits each. */
function descriptor(b:Uint8Array,p:number,end:number):{tag:number;data:number;end:number} {
  need(b,p,2);const tag=b[p++];let size=0;
  for(let i=0;i<4;i++){need(b,p,1);const x=b[p++];size=(size<<7)|(x&0x7f);if(!(x&0x80))break;}
  if(p+size>end)fail('invalid-mp4-descriptor');return {tag,data:p,end:p+size};
}
/** AudioSpecificConfig from esds (ES_Descriptor → DecoderConfigDescriptor → DecoderSpecificInfo). */
function aacConfig(b:Uint8Array,esds:Box):Uint8Array {
  const es=descriptor(b,esds.data+4,esds.end);if(es.tag!==3)fail('invalid-aac-esds');
  let p=es.data+2;need(b,p,1);const flags=b[p++];
  if(flags&0x80)p+=2;if(flags&0x40){need(b,p,1);p+=1+b[p];}if(flags&0x20)p+=2;
  const dc=descriptor(b,p,es.end);if(dc.tag!==4||b[dc.data]!==0x40)fail('unsupported-mp4-audio-object');
  const si=descriptor(b,dc.data+13,dc.end);if(si.tag!==5||si.end-si.data<2)fail('invalid-aac-config');
  return b.slice(si.data,si.end);
}
/** One stsd entry → decoder config. Video: AV1, H.264, VP9, HEVC. Audio: AAC. Encrypted entries (encv/enca) are rejected. */
function sampleEntry(b:Uint8Array,entry:Box,mime:string):TrackConfig {
  const t=entry.type;
  if(t==='mp4a'){
    need(b,entry.data,28);const channels=u16(b,entry.data+16),sampleRate=u32(b,entry.data+24)>>>16;
    const kids=mp4Boxes(b,entry.data+28,entry.end);if(kids.some(x=>x.type==='sinf'))fail('unsupported-encrypted-media');
    const esds=kids.find(x=>x.type==='esds')??fail('missing-aac-config'),description=aacConfig(b,esds);
    const codec=mimeCodec(mime,/mp4a\.40\.\d+/)??'mp4a.40.'+(description[0]>>3);
    if(!channels||!sampleRate)fail('invalid-aac-config');
    return {kind:'audio',container:'mp4',codec,channels,sampleRate,description};
  }
  if(!['av01','avc1','avc3','vp09','hvc1','hev1'].includes(t))fail('unsupported-mp4-codec');
  need(b,entry.data,78);
  const width=u16(b,entry.data+24),height=u16(b,entry.data+26);if(!width||!height)fail('invalid-video-config');
  const kids=mp4Boxes(b,entry.data+78,entry.end);if(kids.some(x=>x.type==='sinf'))fail('unsupported-encrypted-media');
  const box=(type:string)=>kids.find(x=>x.type===type)??fail('missing-'+type+'-config');
  if(t==='av01'){
    const av1=box('av1C');if(av1.end-av1.data<4||b[av1.data]!==0x81)fail('invalid-av1-record');
    const codec=mimeCodec(mime,/av01\.[\w.]+/);if(!codec)fail('invalid-av1-config');
    // AV1 samples use low-overhead OBU format; no av1C description is passed.
    return {kind:'video',container:'mp4',codec,width,height};
  }
  if(t==='avc1'||t==='avc3'){
    const c=box('avcC');need(b,c.data,4);const description=b.slice(c.data,c.end);
    const codec=mimeCodec(mime,/avc[13]\.[0-9a-f]{6}/)??`${t}.${hex2(b[c.data+1])}${hex2(b[c.data+2])}${hex2(b[c.data+3])}`;
    return {kind:'video',container:'mp4',codec,width,height,description};
  }
  if(t==='vp09'){
    const c=box('vpcC');need(b,c.data,7);
    const codec=mimeCodec(mime,/vp09\.[\d.]+/)??`vp09.${dec2(b[c.data+4])}.${dec2(b[c.data+5])}.${dec2(b[c.data+6]>>4)}`;
    return {kind:'video',container:'mp4',codec,width,height};
  }
  const c=box('hvcC'),codec=mimeCodec(mime,/(?:hvc1|hev1)\.[\w.]+/);if(!codec)fail('invalid-hevc-config');
  return {kind:'video',container:'mp4',codec,width,height,description:b.slice(c.data,c.end)};
}
export class MP4Demuxer implements Demuxer {
  private pending: PendingBytes;
  private config?: TrackConfig;
  private scale=0;
  private track=0;
  private defaults={duration:0,size:0,flags:0};
  private fragment?: {bytes:Uint8Array; offset:number};
  private fresh=true;
  constructor(private mime: string, private maxBytes=32*1024*1024) { this.pending=new PendingBytes(maxBytes); }
  get pendingBytes(): number { return this.pending.data.length+(this.fragment?.bytes.length??0); }
  reset(keepConfig=false): void { this.pending.clear(); this.fragment=undefined; this.fresh=true; if(!keepConfig) this.config=undefined; }
  push(data: Uint8Array): DemuxResult {
    // After loss, only a new append beginning with a complete box boundary is accepted.
    if(this.fresh && this.config && data.length>=8 && !['ftyp','moov','styp','sidx','moof'].includes(text(data.subarray(4,8)))) fail('waiting-mp4-boundary');
    this.fresh=false; this.pending.append(data);
    const result: DemuxResult={samples:[]};
    while(true) {
      const x=header(this.pending.data,0,this.maxBytes); if(!x||x.end>this.pending.data.length) break;
      const offset=this.pending.offset, b=this.pending.take(x.end);
      if(x.type==='moov') { result.config=this.init(b); this.fragment=undefined; }
      else if(x.type==='moof') { if(!this.config) fail('missing-mp4-init'); if(this.fragment) fail('missing-mp4-mdat'); this.fragment={bytes:b,offset}; }
      else if(x.type==='mdat') {
        if(!this.config || !this.fragment) fail('missing-mp4-fragment');
        result.samples.push(...this.media(this.fragment.bytes,this.fragment.offset,b,offset,x.data)); this.fragment=undefined;
      }
    }
    return result;
  }
  private init(b: Uint8Array): TrackConfig {
    const children=(x:Box)=>mp4Boxes(b,x.data,x.end);
    const one=(xs:Box[],t:string):Box=>xs.find(x=>x.type===t)??fail('missing-mp4-'+t);
    const root=one(mp4Boxes(b),'moov'), tracks=children(root).filter(x=>x.type==='trak');
    if(tracks.length!==1) fail('unsupported-mp4-multitrack');
    const trak=tracks[0], tkhd=one(children(trak),'tkhd'); this.track=u32(b,tkhd.data+(b[tkhd.data]===1?20:12));
    const mdia=one(children(trak),'mdia'), mdhd=one(children(mdia),'mdhd');
    this.scale=u32(b,mdhd.data+(b[mdhd.data]===1?20:12)); if(!this.scale) fail('invalid-mp4-timescale');
    const minf=one(children(mdia),'minf'), stbl=one(children(minf),'stbl'), stsd=one(children(stbl),'stsd');
    const entries=mp4Boxes(b,stsd.data+8,stsd.end); if(entries.length!==1) fail('unsupported-mp4-codec');
    const config=sampleEntry(b,entries[0],this.mime);
    const mvex=one(children(root),'mvex'), trex=children(mvex).find(x=>x.type==='trex'&&u32(b,x.data+4)===this.track)??fail('missing-mp4-trex');
    this.defaults={duration:u32(b,trex.data+12),size:u32(b,trex.data+16),flags:u32(b,trex.data+20)};
    return this.config=config;
  }
  private media(b: Uint8Array, moofOffset:number, mdat:Uint8Array, mdatOffset:number, payload:number):EncodedSample[] {
    const samples:EncodedSample[]=[];
    const root=mp4Boxes(b)[0], trafs=mp4Boxes(b,root.data,root.end).filter(x=>x.type==='traf');
    if(trafs.length!==1) fail('unsupported-mp4-multitrack');
    const xs=mp4Boxes(b,trafs[0].data,trafs[0].end), tfhd=xs.find(x=>x.type==='tfhd'), tfdt=xs.find(x=>x.type==='tfdt');
    if(xs.some(x=>['senc','saiz','saio'].includes(x.type)))fail('unsupported-encrypted-media');
    if(!tfhd||!tfdt||u32(b,tfhd.data+4)!==this.track) fail('invalid-mp4-track');
    const flags=u32(b,tfhd.data)&0xffffff; let p=tfhd.data+8, base=moofOffset;
    if(flags&1){base=u64(b,p);p+=8;}
    else if(!(flags&0x20000)) fail('unsupported-mp4-implicit-base');
    if(flags&2)p+=4;
    let {duration,size,flags:sampleFlags}=this.defaults;
    if(flags&8){duration=u32(b,p);p+=4;} if(flags&16){size=u32(b,p);p+=4;} if(flags&32){sampleFlags=u32(b,p);p+=4;}
    let dts=b[tfdt.data]===1?u64(b,tfdt.data+4):u32(b,tfdt.data+4), cursor=mdatOffset+payload;
    for(const trun of xs.filter(x=>x.type==='trun')) {
      const f=u32(b,trun.data)&0xffffff, version=b[trun.data], count=u32(b,trun.data+4); p=trun.data+8;
      if(count>10_000||samples.length+count>10_000) fail('mp4-sample-limit');
      if(f&1){cursor=base+i32(b,p);p+=4;}
      let firstFlags:number|undefined; if(f&4){firstFlags=u32(b,p);p+=4;}
      for(let j=0;j<count;j++) {
        let dd=duration,sz=size,sf=j===0&&firstFlags!==undefined?firstFlags:sampleFlags,cto=0;
        if(f&256){dd=u32(b,p);p+=4;} if(f&512){sz=u32(b,p);p+=4;} if(f&1024){sf=u32(b,p);p+=4;}
        if(f&2048){cto=version===1?i32(b,p):u32(b,p);p+=4;}
        if(p>trun.end||dd<=0||sz<=0) fail('invalid-mp4-sample');
        const local=cursor-mdatOffset; if(local<payload||local+sz>mdat.length) fail('mp4-sample-outside-mdat');
        samples.push({start:(dts+cto)/this.scale,end:(dts+cto+dd)/this.scale,dts:dts/this.scale,key:this.config?.kind==='audio'||!(sf&0x10000),data:mdat.slice(local,local+sz)});
        cursor+=sz;dts+=dd;
      }
    }
    return samples;
  }
}
