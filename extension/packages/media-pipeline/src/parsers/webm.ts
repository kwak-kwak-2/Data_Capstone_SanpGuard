import type { Demuxer, DemuxResult, EncodedSample, TrackConfig } from '../types.js';
import { PendingBytes, fail, need, text, uint } from './binary.js';
export function vint(b:Uint8Array,p:number,id=false):{value:number;length:number;unknown:boolean}|null {
  if(p>=b.length)return null; if(!b[p])fail('invalid-ebml-vint');
  let n=1,mask=128;while(!(b[p]&mask)){n++;mask>>=1;}
  if(n>(id?4:8))fail('invalid-ebml-vint'); if(p+n>b.length)return null;
  let value=id?b[p]:b[p]&(mask-1),unknown=!id&&value===mask-1;
  for(let i=1;i<n;i++){value=value*256+b[p+i];unknown=unknown&&b[p+i]===255;}
  if(!unknown&&!Number.isSafeInteger(value))fail('unsafe-ebml-integer');return {value,length:n,unknown};
}
interface Element {id:number;data:number;end:number;unknown:boolean}
function head(b:Uint8Array,p=0):Element|null {
  const id=vint(b,p,true);if(!id)return null;const size=vint(b,p+id.length);if(!size)return null;
  const data=p+id.length+size.length;return {id:id.value,data,end:size.unknown?Infinity:data+size.value,unknown:size.unknown};
}
function elements(b:Uint8Array):Element[]{
  const out:Element[]=[];for(let p=0;p<b.length;){const x=head(b,p);if(!x||x.unknown||x.end>b.length)fail('truncated-ebml');out.push(x);p=x.end;}return out;
}
export function opusDuration(b:Uint8Array):number {
  if(!b.length)fail('invalid-opus-packet');const config=b[0]>>3,code=b[0]&3;
  const ms=config>=16?2.5*2**(config&3):config>=12?10*2**(config&1):[10,20,40,60][config&3];
  if(code===3&&b.length<2)fail('invalid-opus-packet');const frames=code===0?1:code===3?b[1]&63:2;
  if(!frames||ms*frames>120)fail('invalid-opus-duration');return ms*frames/1000;
}
export class WebMDemuxer implements Demuxer {
  private pending:PendingBytes;
  private config?:TrackConfig;
  private scale=1_000_000;
  private track=1;
  private clusterEnd:number|null=null;
  private clusterTime:number|null=null;
  private hasSegment=false;
  private defaultDuration=0;
  private vp9Probe=false;
  private held?:EncodedSample;
  constructor(maxBytes=32*1024*1024,private mime=''){this.pending=new PendingBytes(maxBytes);}
  get pendingBytes():number{return this.pending.data.length;}
  reset(keepConfig=false):void {this.pending.clear();this.held=undefined;this.clusterEnd=null;this.clusterTime=null;this.hasSegment=keepConfig;if(!keepConfig){this.config=undefined;this.scale=1_000_000;}}
  push(data:Uint8Array):DemuxResult {
    this.pending.append(data); const result:DemuxResult={samples:[]};
    while(this.pending.data.length){
      if(result.samples.length>=10_000)fail('webm-packet-limit');
      if(this.clusterEnd!==null&&this.pending.offset>=this.clusterEnd){this.clusterEnd=null;this.clusterTime=null;}
      const x=head(this.pending.data);if(!x)break;
      if([0x1a45dfa3,0x18538067,0x1f43b675].includes(x.id)){
        if(x.id===0x18538067){this.hasSegment=true;this.pending.take(x.data);continue;}
        if(x.id===0x1f43b675){if(!this.config)fail('missing-webm-init');this.clusterEnd=x.unknown?Infinity:this.pending.offset+x.end;this.clusterTime=null;this.pending.take(x.data);continue;}
      }
      if(x.unknown)fail('unsupported-ebml-unknown-element');
      if(x.end>this.pending.limit)fail('parser-byte-limit');if(x.end>this.pending.data.length)break;
      const b=this.pending.take(x.end), payload=b.subarray(x.data,x.end);
      if(x.id===0x1549a966){for(const el of elements(payload))if(el.id===0x2ad7b1){this.scale=uint(payload.subarray(el.data,el.end));if(!this.scale)fail('invalid-webm-scale');}}
      else if(x.id===0x1654ae6b){result.config=this.init(payload);}
      else if(x.id===0xe7&&this.clusterEnd!==null){this.clusterTime=uint(payload);}
      else if(x.id===0xa3||x.id===0xa0){
        if(this.clusterEnd===null||this.clusterTime===null||!this.config)fail('missing-webm-cluster-time');
        if(x.id===0xa0){
          const group=elements(payload),block=group.find(e=>e.id===0xa1);if(!block)fail('invalid-webm-blockgroup');
          if(this.config.kind==='video'){
            const d=group.find(e=>e.id===0x9b),dur=d?uint(payload.subarray(d.data,d.end))*this.scale/1e9:undefined;
            result.samples.push(...this.packet(payload.subarray(block.data,block.end),dur||undefined,!group.some(e=>e.id===0xfb)));continue;
          }
          const [packet]=this.packet(payload.subarray(block.data,block.end)),padding=group.find(e=>e.id===0x75a2);
          if(padding){const bytes=payload.subarray(padding.data,padding.end);if(!bytes.length||(bytes[0]&0x80))fail('unsupported-webm-negative-padding');packet.end-=uint(bytes)/1e9;if(packet.end<=packet.start)fail('invalid-webm-discard-padding');}
          result.samples.push(packet);
        }
        else result.samples.push(...this.packet(payload));
      } else if(!this.hasSegment&&x.id!==0x1a45dfa3) fail('missing-webm-segment');
    }
    return result;
  }
  private init(b:Uint8Array):TrackConfig {
    const entries=elements(b).filter(x=>x.id===0xae);if(entries.length!==1)fail('unsupported-webm-multitrack');
    const entry=entries[0], tb=b.subarray(entry.data,entry.end), fields=elements(tb);
    if(fields.some(x=>x.id===0x6d80))fail('unsupported-encrypted-media');
    const get=(id:number)=>{const x=fields.find(x=>x.id===id);return x?tb.subarray(x.data,x.end):undefined;};
    const codecId=text(get(0x86)??new Uint8Array()),type=uint(get(0x83)??new Uint8Array());
    this.track=uint(get(0xd7)??new Uint8Array());if(!this.track)fail('invalid-webm-track');
    this.defaultDuration=uint(get(0x23e383)??new Uint8Array())/1e9;
    if(type===1&&['V_VP9','V_VP8','V_AV1'].includes(codecId)){
      const v=get(0xe0)??fail('missing-webm-video');let width=0,height=0;
      for(const x of elements(v)){if(x.id===0xb0)width=uint(v.subarray(x.data,x.end));if(x.id===0xba)height=uint(v.subarray(x.data,x.end));}
      if(!width||!height)fail('invalid-video-config');
      const priv=get(0x63a2);
      let codec:string;
      if(codecId==='V_VP8')codec='vp8';
      else if(codecId==='V_AV1'){codec=this.mime.match(/av01\.[\w.]+/i)?.[0]??fail('invalid-av1-config');}
      else {
        // WebCodecs needs a full vp09 string. Prefer the MIME, then CodecPrivate; else profile/bit depth from the first keyframe.
        const m=this.mime.match(/vp09\.[\d.]+/i)?.[0];
        if(m)codec=m;
        else {const f=priv?vp9Private(priv):undefined;codec=f??'vp09.00.41.08';this.vp9Probe=!f;}
      }
      return this.config={kind:'video',container:'webm',codec,width,height};
    }
    if(codecId!=='A_OPUS'||type!==2)fail('unsupported-webm-codec');
    const description=get(0x63a2);if(!description||description.length<19||text(description.subarray(0,8))!=='OpusHead'||description[18]!==0)fail('unsupported-opus-header');
    let channels=1,sampleRate=48000;const audio=get(0xe1);
    if(audio)for(const x of elements(audio)){
      if(x.id===0x9f)channels=uint(audio.subarray(x.data,x.end));
      if(x.id===0xb5){const d=new DataView(audio.buffer,audio.byteOffset+x.data,x.end-x.data);sampleRate=d.byteLength===4?d.getFloat32(0):d.getFloat64(0);}
    }
    if(![1,2].includes(channels)||channels!==description[9]||sampleRate!==48000)fail('unsupported-opus-layout');
    return this.config={kind:'audio',container:'webm',codec:'opus',channels,sampleRate,description:description.slice(),codecDelay:uint(get(0x56aa)??new Uint8Array())/1e9,seekPreRoll:uint(get(0x56bb)??new Uint8Array())/1e9};
  }
  private packet(b:Uint8Array,blockDuration?:number,groupKey?:boolean):EncodedSample[] {
    const track=vint(b,0);if(!track||track.value!==this.track)fail('invalid-webm-track');need(b,track.length,3);
    const p=track.length, rel=new DataView(b.buffer,b.byteOffset+p,2).getInt16(0), flags=b[p+2];
    if(flags&6)fail('unsupported-webm-lacing');
    const data=b.slice(p+3),base=((this.clusterTime??0)+rel)*this.scale/1e9;
    if(this.config?.kind!=='video'){const start=base-(this.config?.codecDelay??0);return [{start,end:start+opusDuration(data),dts:start,key:true,data}];}
    const key=groupKey??!!(flags&0x80);
    if(key&&this.vp9Probe){const c=vp9KeyframeCodec(data);if(c){this.config.codec=c;this.vp9Probe=false;}}
    // VP8/VP9/AV1 in WebM have no frame reordering, so DTS = PTS. SimpleBlocks carry no duration:
    // use BlockDuration/DefaultDuration, else hold the frame until the next one fixes its end.
    const dur=blockDuration??(this.defaultDuration||undefined);
    if(dur){return [{start:base,end:base+dur,dts:base,key,data}];}
    const out:EncodedSample[]=[];
    if(this.held){if(base<=this.held.start)fail('non-monotonic-webm-video');out.push({...this.held,end:base});}
    this.held={start:base,end:base,dts:base,key,data};
    return out;
  }
}
/** WebM VP9 CodecPrivate: (id, length, value) features 1 profile, 2 level, 3 bit depth. */
function vp9Private(b:Uint8Array):string|undefined {
  let profile:number|undefined,level=41,depth=8;
  for(let p=0;p+2<=b.length;){const id=b[p],n=b[p+1];if(p+2+n>b.length||n<1)return undefined;const v=b[p+2];if(id===1)profile=v;if(id===2&&v)level=v;if(id===3)depth=v;p+=2+n;}
  return profile===undefined?undefined:`vp09.${String(profile).padStart(2,'0')}.${String(level).padStart(2,'0')}.${String(depth).padStart(2,'0')}`;
}
/** Profile and bit depth from a VP9 keyframe uncompressed header (first frame of a superframe). */
export function vp9KeyframeCodec(b:Uint8Array):string|undefined {
  let bit=0;const read=(n:number)=>{let v=0;for(let i=0;i<n;i++){const byte=b[bit>>3];if(byte===undefined)throw 0;v=(v<<1)|((byte>>(7-(bit&7)))&1);bit++;}return v;};
  try{
    if(read(2)!==2)return undefined;const lo=read(1),hi=read(1),profile=lo+2*hi;if(profile===3)read(1);
    if(read(1))return undefined;if(read(1)!==0)return undefined;read(2);
    if(read(24)!==0x498342)return undefined;
    const depth=profile>=2?(read(1)?12:10):8;
    return `vp09.0${profile}.41.${String(depth).padStart(2,'0')}`;
  }catch{return undefined;}
}
