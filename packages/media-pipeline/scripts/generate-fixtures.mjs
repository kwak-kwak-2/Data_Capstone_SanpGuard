import { mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
mkdirSync('artifacts/fixtures',{recursive:true});
// Encode first, then remux: this FFmpeg/libaom build writes an incomplete av1C when
// empty_moov is requested before encoder extradata is available.
execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=160x90:rate=24','-t','16','-an','-c:v','libaom-av1','-cpu-used','8','-crf','45','-g','24','artifacts/fixtures/encoded.mp4'],{stdio:'inherit'});
execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-i','artifacts/fixtures/encoded.mp4','-c','copy','-movflags','frag_keyframe+empty_moov+default_base_moof','artifacts/fixtures/video.mp4'],{stdio:'inherit'});
execFileSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','16','-ac','2','-c:a','libopus','-cluster_time_limit','1000','artifacts/fixtures/audio.webm'],{stdio:'inherit'});
console.log('합성 테스트 미디어 생성 완료 (artifacts/fixtures, Git 제외)');
