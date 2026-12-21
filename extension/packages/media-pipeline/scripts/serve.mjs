import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
export function serve(port=4188){
 const root=resolve(fileURLToPath(new URL('..',import.meta.url)));
 const server=createServer(async(req,res)=>{
  try{
   const pathname=decodeURIComponent(new URL(req.url,'http://localhost').pathname),file=resolve(root,'.'+(pathname==='/'?'/examples/local/index.html':pathname));
   if(!file.startsWith(root+sep))throw Error('invalid-path');
   const data=await readFile(file);res.setHeader('Content-Type',file.endsWith('.js')?'text/javascript':file.endsWith('.html')?'text/html; charset=utf-8':file.endsWith('.mp4')?'video/mp4':file.endsWith('.webm')?'audio/webm':'application/octet-stream');res.end(data);
  }catch{res.writeHead(404);res.end('not found');}
 });server.listen(port,'127.0.0.1');return server;
}
if(process.argv[1]===fileURLToPath(import.meta.url)){serve();console.log('검증 페이지: http://127.0.0.1:4188');}
