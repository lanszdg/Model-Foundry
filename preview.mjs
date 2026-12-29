import http from 'node:http';
import {readFileSync,existsSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
http.createServer((req,res)=>{
 if(!['GET','HEAD'].includes(req.method)){
  res.writeHead(405,{Allow:'GET, HEAD'});res.end();return;
 }
 if(!['/','/index.html'].includes(req.url?.split('?')[0])){
  res.writeHead(404);res.end('Not found');return;
 }
 try{
  const entry=existsSync(path.join(root,'dist/index.html'))?'dist/index.html':'index.html';
  const html=readFileSync(path.join(root,entry));
  res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
  res.end(req.method==='HEAD'?undefined:html);
 }catch{
  res.writeHead(500);res.end('Run npm run build to generate index.html.');
 }
}).listen(4175,'127.0.0.1',()=>console.log('Local: http://127.0.0.1:4175'));
