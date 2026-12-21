import { chromium } from 'playwright';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve, join } from 'node:path';
const runName=process.env.RUN_NAME??'new-mv3';if(!/^[a-z0-9-]{1,64}$/.test(runName))throw Error('invalid-run-name');
const out=resolve('artifacts',runName),profile=await mkdtemp(join(tmpdir(),'kjg-media-mv3-'));
await mkdir(out,{recursive:true});let context,page;
try{
 const extension=resolve('examples/mv3');
 context=await chromium.launchPersistentContext(profile,{executablePath:process.env.CHROMIUM_PATH??chromium.executablePath(),headless:true,ignoreDefaultArgs:['--disable-extensions'],args:[`--disable-extensions-except=${extension}`,`--load-extension=${extension}`,'--autoplay-policy=no-user-gesture-required'],acceptDownloads:true});
 const worker=context.serviceWorkers()[0]??await context.waitForEvent('serviceworker',{timeout:15000});
 page=await context.newPage();await page.goto('https://www.youtube.com/watch?v=Y-rmzh0PI3c',{waitUntil:'domcontentloaded',timeout:30000});
 const reject=page.getByRole('button',{name:/Reject all|모두 거부/i}).first();if(await reject.count())await reject.click();
 await page.waitForSelector('video',{timeout:20000});await page.evaluate(()=>{const v=document.querySelector('video');v.muted=true;void v.play().catch(()=>{});});
 await page.waitForFunction(()=>{const s=window.mediaPipelineExample?.stats();return s?.windows>=3&&s.last;},{},{timeout:60000});
 const saving=[];page.on('download',download=>{const name=download.suggestedFilename();if(/^[\w.-]+\.(png|wav|json)$/.test(name))saving.push(download.saveAs(resolve(out,name)));});
 await page.evaluate(()=>window.mediaPipelineExample.exportLast());await page.waitForTimeout(1000);await Promise.all(saving);
 if(saving.length<3)throw Error('export-files-missing');
 const beforeStop=await page.evaluate(()=>({ua:navigator.userAgent,stats:window.mediaPipelineExample.stats(),playbackTime:document.querySelector('video').currentTime,quality:document.querySelector('video').getVideoPlaybackQuality().droppedVideoFrames}));
 await worker.evaluate(()=>chrome.storage.local.set({enabled:false}));
 await page.waitForFunction(()=>window.mediaPipelineExample.status().state==='stopped');
 const stopped=await page.evaluate(()=>window.mediaPipelineExample.status());
 await page.waitForTimeout(750);const afterStop=await page.evaluate(()=>({windows:window.mediaPipelineExample.stats().windows,playbackTime:document.querySelector('video').currentTime}));
 await worker.evaluate(()=>chrome.storage.local.set({enabled:true}));await page.reload({waitUntil:'domcontentloaded'});
 await page.waitForSelector('video');await page.evaluate(()=>{const v=document.querySelector('video');v.muted=true;void v.play().catch(()=>{});});
 await page.waitForFunction(()=>window.mediaPipelineExample?.stats().windows>=2,{},{timeout:60000});
 const restarted=await page.evaluate(()=>window.mediaPipelineExample.stats());
 await writeFile(resolve(out,'run.json'),JSON.stringify({runType:'new-installed-mv3-youtube',checkedAt:new Date().toISOString(),injection:'manifest document_start MAIN + ISOLATED bridge',controlTest:'storage bridge stop, enable + reload (same path as toolbar action; toolbar click itself not automated)',beforeStop,stopped,afterStop,restarted,exportedFiles:saving.length},null,2));
 console.log(JSON.stringify({kind:'new-installed-mv3-youtube',windows:beforeStop.stats.windows,last:beforeStop.stats.last,stopped:stopped.state,afterStopWindows:afterStop.windows,restartedWindows:restarted.windows,files:saving.length}));
}catch(error){
 const diagnostics=page?await page.evaluate(()=>({stats:window.mediaPipelineExample?.stats(),hasVideo:!!document.querySelector('video')})).catch(()=>({})):{};
 await writeFile(resolve(out,'failed-run.json'),JSON.stringify({runType:'new-installed-mv3-failed',checkedAt:new Date().toISOString(),errorType:error?.name,...diagnostics},null,2));console.log(JSON.stringify({kind:'new-installed-mv3-failed',errorType:error?.name,...diagnostics}));process.exitCode=1;
}finally{await context?.close();await rm(profile,{recursive:true,force:true});}
