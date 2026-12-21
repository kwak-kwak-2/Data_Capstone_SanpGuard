import { chromium } from 'playwright';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { serve } from './serve.mjs';
const server=serve(4188),out=resolve('artifacts/new-local');await mkdir(out,{recursive:true});
let browser,page;
try {
 browser=await chromium.launch({executablePath:process.env.CHROME_PATH??'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--autoplay-policy=no-user-gesture-required']});
 page=await browser.newPage({acceptDownloads:true});
 await page.goto('http://127.0.0.1:4188/');await page.click('#play');
 await page.waitForFunction(()=>window.mediaPipelineExample.stats().windows>=3,{},{timeout:30000});
 const summary=await page.evaluate(()=>({browser:navigator.userAgent,stats:window.mediaPipelineExample.stats(),playbackTime:document.querySelector('video').currentTime,readyState:document.querySelector('video').readyState}));
 await page.evaluate(async()=>{
  const {exportWindow}=await import('/dist/index.js');const files=[];
  await exportWindow(window.latestWindow,async(name,blob)=>files.push({name,data:Array.from(new Uint8Array(await blob.arrayBuffer()))}));window.exportedFiles=files;
 });
 const files=await page.evaluate(()=>window.exportedFiles);
 for(const f of files)await writeFile(resolve(out,f.name),Buffer.from(f.data));
 await page.click('#stop');const stopped=await page.evaluate(()=>window.mediaPipelineExample.status());
 await writeFile(resolve(out,'run.json'),JSON.stringify({runType:'new-local-synthetic',checkedAt:new Date().toISOString(),...summary,stopped,fileNames:files.map(f=>f.name)},null,2));
 console.log(JSON.stringify({kind:'new-local-synthetic',windows:summary.stats.windows,stopped:stopped.state,files:files.map(f=>f.name)}));
}catch(error){console.error('브라우저 검증 실패:',error?.name??'error');if(page)console.log(JSON.stringify(await page.evaluate(()=>({stats:window.mediaPipelineExample?.stats(),mseErrors:window.mseErrors,videoError:document.querySelector('video')?.error?.code,localMessage:document.querySelector('video')?.error?.message})).catch(()=>({}))));process.exitCode=1;}
finally{await browser?.close();server.close();}
