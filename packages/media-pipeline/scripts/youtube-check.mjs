import { chromium } from 'playwright';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const id=process.env.YOUTUBE_VIDEO_ID??'Y-rmzh0PI3c';
if(!/^[A-Za-z0-9_-]{11}$/.test(id))throw Error('invalid-video-id');
const out=resolve('artifacts/new-youtube');await mkdir(out,{recursive:true});
let browser,page;
try{
 browser=await chromium.launch({executablePath:process.env.CHROME_PATH??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--autoplay-policy=no-user-gesture-required']});
 page=await browser.newPage();
 // FORCE_CODEC=h264|vp9|av1 : hide the other video codecs (and Opus for h264) from MediaSource.isTypeSupported so
 // YouTube serves that format. Checks each demux/decoder path on a real Chrome build with proprietary codecs.
 const force=process.env.FORCE_CODEC;
 if(force){
  const allow={h264:/avc1|mp4a/i,vp9:/vp0?9|opus/i,av1:/av01|opus/i}[force];if(!allow)throw Error('FORCE_CODEC must be h264, vp9 or av1');
  await page.addInitScript(({src})=>{const re=new RegExp(src,'i'),orig=MediaSource.isTypeSupported.bind(MediaSource);
   MediaSource.isTypeSupported=(t)=>{const c=(String(t).match(/codecs\s*=\s*"?([^";]+)/i)||[])[1]||'';return (!c||re.test(c))&&orig(t);};},{src:allow.source});
 }
 const bundle=await readFile('examples/mv3/generated/main.js','utf8');
 // This validates MAIN document_start behavior, not installation of an MV3 extension.
 await page.addInitScript({content:bundle});
 await page.goto(`https://www.youtube.com/watch?v=${id}`,{waitUntil:'domcontentloaded',timeout:30000});
 const reject=page.getByRole('button',{name:/Reject all|모두 거부/i}).first();if(await reject.count())await reject.click();
 await page.waitForSelector('video',{timeout:20000});
 await page.evaluate(()=>{const v=document.querySelector('video');v.muted=true;void v.play().catch(()=>{});window.youtubeWindows=[];window.addEventListener('kjg-media-window',e=>{window.youtubeLatest=e.detail;window.youtubeWindows.push({start:e.detail.start,end:e.detail.end,lead:e.detail.leadSeconds,frames:e.detail.frames.length,codecs:e.detail.codecs,rate:e.detail.audio?.sampleRate});if(window.youtubeWindows.length>50)window.youtubeWindows.shift();});});
 await page.waitForFunction(()=>window.youtubeWindows.length>=3,{},{timeout:60000});
 // Bundle exposes the module-free export action; collect browser downloads only on explicit export.
 const names=[];page.on('download',async download=>{const name=download.suggestedFilename();if(/^[\w.-]+\.(png|wav|json)$/.test(name)){await download.saveAs(resolve(out,name));names.push(name);}});
 // NO_EXPORT=1 : keep everything in memory (no PNG/WAV written), numbers only.
 if(process.env.NO_EXPORT!=='1'){await page.evaluate(()=>window.mediaPipelineExample.exportLast());await page.waitForTimeout(1500);}
 const result=await page.evaluate(()=>({ua:navigator.userAgent,stats:window.mediaPipelineExample.stats(),windows:window.youtubeWindows,playbackTime:document.querySelector('video').currentTime,drm:!!document.querySelector('video').mediaKeys}));
 await page.evaluate(()=>window.mediaPipelineExample.stop());
 await writeFile(resolve(out,'run.json'),JSON.stringify({runType:'new-youtube-main-injection',videoId:id,checkedAt:new Date().toISOString(),...result,files:names},null,2));
 console.log(JSON.stringify({kind:'new-youtube-main-injection',force:force??null,windows:result.windows.length,codecs:result.windows.at(-1)?.codecs,sampleRate:result.windows.at(-1)?.rate,frames:result.windows.at(-1)?.frames,last:result.stats.last,files:names}));
}catch(error){
 const diagnostics=page?await page.evaluate(()=>({stats:window.mediaPipelineExample?.stats(),hasVideo:!!document.querySelector('video'),drm:!!document.querySelector('video')?.mediaKeys,playbackTime:document.querySelector('video')?.currentTime,videoError:document.querySelector('video')?.error?.code})).catch(()=>({})):{};
 await writeFile(resolve(out,'failed-run.json'),JSON.stringify({runType:'new-youtube-main-injection-failed',videoId:id,checkedAt:new Date().toISOString(),errorType:error?.name??'error',...diagnostics},null,2));
 console.log(JSON.stringify({kind:'new-youtube-main-injection-failed',errorType:error?.name,...diagnostics}));process.exitCode=1;
}finally{await browser?.close();}
