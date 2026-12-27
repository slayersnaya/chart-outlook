// 속도 시험: node perf.js <html 파일> [cpu 느리게 배수] [폭] [높이]
// 여는 시간(첫 화면이 그려질 때까지)과 종목을 바꾸는 시간을 잰다. 크롬을 직접 띄워 잰다.
const {spawn}=require('child_process'),fs=require('fs'),path=require('path'),os=require('os');
const [,,file,rate='1',w='1280',h='900']=process.argv;
const dir=path.join(process.env.LOCALAPPDATA,'ms-playwright'),v=fs.readdirSync(dir).find(d=>/^chromium-\d+$/.test(d)),sub=fs.readdirSync(path.join(dir,v))[0];
const exe=path.join(dir,v,sub,'chrome.exe'),port=9300+Math.floor(Math.random()*500),prof=fs.mkdtempSync(path.join(os.tmpdir(),'perf-'));
const ch=spawn(exe,['--headless=new','--disable-gpu','--no-first-run',`--remote-debugging-port=${port}`,`--user-data-dir=${prof}`,`--window-size=${w},${h}`,'about:blank'],{stdio:'ignore'});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{try{let t;for(let i=0;i<50&&!t;i++){await sleep(200);try{t=(await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x=>x.type==='page')}catch{}}
 const ws=new WebSocket(t.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const wait={};ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id&&wait[m.id]){wait[m.id](m);delete wait[m.id]}};
 const cmd=(method,params={})=>new Promise(r=>{wait[++id]=r;ws.send(JSON.stringify({id,method,params}))});
 const ev=async x=>{const r=await cmd('Runtime.evaluate',{expression:x,awaitPromise:true,returnByValue:true});if(r.result.exceptionDetails)throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0,400));return r.result.result.value};
 await cmd('Emulation.setDeviceMetricsOverride',{width:+w,height:+h,deviceScaleFactor:+w<600?3:1,mobile:+w<600});
 if(+rate>1)await cmd('Emulation.setCPUThrottlingRate',{rate:+rate});
 const url='file:///'+path.resolve(file).replace(/\\/g,'/'),t0=Date.now();await cmd('Page.navigate',{url});
 for(let i=0;i<300;i++){await sleep(100);if(await ev('!!(window.__chart&&window.__chart.perf.open)').catch(()=>0))break}
 const wall=Date.now()-t0,open=await ev('Math.round(window.__chart.perf.open)');
 const sw=await ev(`(async()=>{const L=window.__chart.list(),n=Math.min(24,L.length),o=[];for(let k=0;k<n;k++){const[a,b]=L[Math.floor((k+.5)*L.length/n)],t=performance.now();await window.__chart.pick(a,b);await new Promise(r=>requestAnimationFrame(()=>setTimeout(r,0)));o.push(performance.now()-t)}o.sort((x,y)=>x-y);return{n,mid:Math.round(o[n>>1]),max:Math.round(o[n-1])}})()`);
 const mem=await ev('performance.memory?Math.round(performance.memory.usedJSHeapSize/1e6):null'),n=await ev('window.__chart.list().length');
 console.log(JSON.stringify({file:path.basename(file),MB:+(fs.statSync(file).size/1e6).toFixed(1),charts:n,cpu:+rate,width:+w,open_ms:open,open_wall_ms:wall,switch_mid_ms:sw.mid,switch_max_ms:sw.max,heap_MB:mem}));
 ws.close()}catch(e){console.log('실패',e.message)}finally{ch.kill();await sleep(300);try{fs.rmSync(prof,{recursive:true,force:true})}catch{}}})();
