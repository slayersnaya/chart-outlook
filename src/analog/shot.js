// 화면 사진: node shot.js <html> <나갈 png> <폭> <높이> [해시] [cpu 배수]   (휴대폰 폭도 정확히 흉내 냄)
const {spawn}=require('child_process'),fs=require('fs'),path=require('path'),os=require('os');
const [,,file,out,w='1280',h='2000',hash='',rate='1']=process.argv;
const dir=path.join(process.env.LOCALAPPDATA,'ms-playwright'),v=fs.readdirSync(dir).find(d=>/^chromium-\d+$/.test(d)),sub=fs.readdirSync(path.join(dir,v))[0];
const exe=path.join(dir,v,sub,'chrome.exe'),port=9800+Math.floor(Math.random()*150),prof=fs.mkdtempSync(path.join(os.tmpdir(),'shot-'));
const ch=spawn(exe,['--headless=new','--disable-gpu','--no-first-run','--hide-scrollbars',`--remote-debugging-port=${port}`,`--user-data-dir=${prof}`,'about:blank'],{stdio:'ignore'});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{try{let t;for(let i=0;i<50&&!t;i++){await sleep(200);try{t=(await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x=>x.type==='page')}catch{}}
 const ws=new WebSocket(t.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const wait={},errs=[];ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id&&wait[m.id]){wait[m.id](m);delete wait[m.id]}if(m.method==='Runtime.exceptionThrown')errs.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text)};
 const cmd=(method,params={})=>new Promise(r=>{wait[++id]=r;ws.send(JSON.stringify({id,method,params}))});
 const ev=async x=>(await cmd('Runtime.evaluate',{expression:x,awaitPromise:true,returnByValue:true})).result.result?.value;
 await cmd('Runtime.enable');await cmd('Emulation.setDeviceMetricsOverride',{width:+w,height:+h,deviceScaleFactor:+w<600?2:1,mobile:+w<600});if(+rate>1)await cmd('Emulation.setCPUThrottlingRate',{rate:+rate});
 await cmd('Page.navigate',{url:'file:///'+path.resolve(file).replace(/\\/g,'/')+(hash?'#'+encodeURIComponent(hash):'')});
 for(let i=0;i<300;i++){await sleep(100);if(await ev('!!(window.__chart&&window.__chart.perf.open)').catch(()=>0))break}await sleep(700);
 const over=await ev('document.documentElement.scrollWidth-document.documentElement.clientWidth');
 const r=await cmd('Page.captureScreenshot',{format:'png'});fs.writeFileSync(out,Buffer.from(r.result.data,'base64'));
 console.log(JSON.stringify({out:path.basename(out),가로넘침px:over,오류:errs.slice(0,3)}));ws.close()}catch(e){console.log('실패',e.message)}finally{ch.kill();await sleep(300);try{fs.rmSync(prof,{recursive:true,force:true})}catch{}}})();
