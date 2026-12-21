import { createMediaPipeline, exportWindow, type AnalysisWindow, type PipelineStatus } from '../../src/index.js';
declare global { interface Window { mediaPipelineExample?: {start():void;stop():void;exportLast():Promise<void>;status():PipelineStatus;stats():object} } }
if(!window.mediaPipelineExample){
  let last:AnalysisWindow|undefined,windows=0,exporting=false;
  const statuses:PipelineStatus[]=[];
  const pipeline=createMediaPipeline({
    getPlayback(){
      const video=document.querySelector('video');if(!video)return null;
      const id=location.hostname.endsWith('youtube.com')?new URL(location.href).searchParams.get('v'):document.documentElement.dataset.mediaId??'local-fixture';
      if(!id)return null;return {videoId:id,time:video.currentTime,seeking:video.seeking,drm:video.mediaKeys!==null};
    },
    windowSeconds:1,intervalSeconds:1,minLeadSeconds:2,maxWidth:320,maxHeight:180,fps:8,
    onStatus(status){if(last&&last.epoch!==status.epoch)last=undefined;statuses.push(status);if(statuses.length>40)statuses.shift();},
    onWindow(window){last=window;windows++;windowDispatch(window);}
  });
  function windowDispatch(w:AnalysisWindow):void {
    // Real consumers import the module and use onWindow directly. This event remains MAIN-realm only.
    window.dispatchEvent(new CustomEvent('kjg-media-window',{detail:w}));
  }
  async function save(name:string,blob:Blob):Promise<void>{
    const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30_000);
  }
  const api={
    start(){try{pipeline.start();}catch{/* Status is available through the API; never log native messages. */}},
    stop(){pipeline.stop();last=undefined;},
    async exportLast(){if(!last||exporting)return;exporting=true;try{await exportWindow(last,save);}finally{exporting=false;}},
    status:()=>pipeline.getStatus(),
    stats:()=>({windows,statuses:[...statuses],last:last?{start:last.start,end:last.end,leadSeconds:last.leadSeconds,frameCount:last.frames.length,sampleRate:last.audio.sampleRate,channels:last.audio.channels}:null})
  };
  window.mediaPipelineExample=api;
  window.addEventListener('kjg-media-command',event=>{const command=(event as CustomEvent).detail;if(command==='start')api.start();else if(command==='stop')api.stop();else if(command==='export')void api.exportLast();});
  // Eager capture is essential. Storage bridge can stop immediately if disabled.
  api.start();
  window.addEventListener('pagehide',()=>api.stop(),{once:true});
}
