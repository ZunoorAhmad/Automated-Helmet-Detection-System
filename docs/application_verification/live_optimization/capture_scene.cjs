const {chromium}=require('../../../frontend/node_modules/@playwright/test');
const fs=require('fs');const path=require('path');
const out=path.join(__dirname,process.argv[2]||'scene');fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:false});
 const context=await browser.newContext({permissions:['camera']});const page=await context.newPage();
 await page.addInitScript(()=>{
 window.audit={rows:[],pending:0,maxPending:0};let row=null;
 const draw=CanvasRenderingContext2D.prototype.drawImage;
 CanvasRenderingContext2D.prototype.drawImage=function(...args){const t=performance.now();const r=draw.apply(this,args);if(args[0] instanceof HTMLVideoElement){row={started:t,capture_ms:performance.now()-t,video_time:args[0].currentTime};}return r;};
 const blob=HTMLCanvasElement.prototype.toBlob;
 HTMLCanvasElement.prototype.toBlob=function(callback,...args){const t=performance.now();return blob.call(this,b=>{if(row){row.jpeg_ms=performance.now()-t;row.bytes=b.size;}window.audit.lastBlob=b;callback(b);},...args);};
 const fetchOriginal=window.fetch;
 window.fetch=async function(url,options){if(!String(url).includes('/api/detect/frame'))return fetchOriginal(url,options);
 const current=row;current.request_start=performance.now();audit.pending++;audit.maxPending=Math.max(audit.maxPending,audit.pending);
 try{const response=await fetchOriginal('http://127.0.0.1:8002/api/detect/frame',options);const originalJson=response.json.bind(response);
 response.json=async()=>{const result=await originalJson();current.response_at=performance.now();current.http_ms=current.response_at-current.request_start;current.processing_ms=result.processing_ms;current.stages=result.audit_timings;current.detections=result.detections;current.status=response.status;audit.rows.push(current);audit.latest=result;return result;};return response;}finally{audit.pending--;}
 };
 document.addEventListener('load',event=>{if(event.target.alt==='Annotated webcam frame'){const current=audit.rows.at(-1);if(current)requestAnimationFrame(()=>{current.render_to_raf_ms=performance.now()-current.response_at;current.capture_to_raf_ms=performance.now()-current.started;});}},true);
 });
 await page.goto('http://127.0.0.1:5173/#live');
 const configs=[[640,75,180],[640,70,80]];
 const results=[];
 for(let i=0;i<configs.length;i++){
 const [width,quality,interval]=configs[i];await page.getByLabel('Frame width (px)').fill(String(width));await page.getByLabel('JPEG quality (%)').fill(String(quality));await page.getByLabel('Frame interval (ms)').fill(String(interval));
 await page.evaluate(()=>{audit.rows=[];audit.maxPending=0;});await page.getByRole('button',{name:'Start Camera',exact:true}).click();
 await page.waitForFunction(()=>audit.rows.length>=15,{},{timeout:60000});
 const data=await page.evaluate(async()=>{const track=document.querySelector('video').srcObject.getVideoTracks()[0];const b=audit.lastBlob;return {rows:audit.rows,maxPending:audit.maxPending,settings:track.getSettings(),capabilities:track.getCapabilities(),frame:await new Promise(r=>{const f=new FileReader();f.onload=()=>r(f.result);f.readAsDataURL(b);})};});
 fs.writeFileSync(path.join(out,`camera_config_${i}.jpg`),Buffer.from(data.frame.split(',')[1],'base64'));delete data.frame;
 results.push({width,quality,interval,...data});fs.writeFileSync(path.join(out,'browser_measurements.json'),JSON.stringify(results,null,2));
 await page.screenshot({path:path.join(out,`camera_config_${i}.png`)});await page.getByRole('button',{name:'Stop Camera',exact:true}).click();console.log(JSON.stringify({config:configs[i],frames:data.rows.length,maxPending:data.maxPending}));
 }
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});

