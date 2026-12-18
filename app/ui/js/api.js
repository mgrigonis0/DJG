/* Client for the local backend (app/backend/djg_backend/server.py). Inside the desktop app the shell tells us the
   backend's port and token; in development the backend serves this page itself and the token is in the URL (?t=). */
(function(root){
  let base=null,token=null;
  async function init(){
    if(base)return;
    const tauri=root.__TAURI__;
    if(tauri&&tauri.core){
      /* the first start after installing can take a minute on an older Mac (macOS checks every file of the bundle) */
      const t0=Date.now(),msg=document.querySelector('#bootMsg');
      const ask=()=>Promise.race([tauri.core.invoke('backend_info'),new Promise((_,no)=>setTimeout(()=>no(new Error('the app did not answer')),5000))]);
      while(Date.now()-t0<300000){const info=await ask();if(info&&info.port){base=`http://127.0.0.1:${info.port}`;token=info.token;return}
        const s=Math.round((Date.now()-t0)/1000);if(msg&&s>=3)msg.textContent=`Starting the background process… ${s}s (the first start can take a minute)`;
        await new Promise(r=>setTimeout(r,250))}
      throw new Error('the background process did not start within 5 minutes');
    }
    base=location.origin;token=new URLSearchParams(location.search).get('t')||'';
  }
  async function get(path){await init();const r=await fetch(base+path,{headers:{'X-DJG-Token':token}});if(!r.ok)throw new Error((await r.json().catch(()=>({}))).error||r.statusText);return r.json()}
  const API={
    state:()=>get('/api/state'),
    status:()=>get('/api/status'),
    detail:id=>get('/api/detail?track='+encodeURIComponent(id)),
    audioURL:id=>`${base}/audio/${encodeURIComponent(id)}?t=${encodeURIComponent(token)}`,
    /* one change; returns its result, or undefined after showing the error */
    async call(method,params){
      try{await init();const r=await fetch(`${base}/api/${method}`,{method:'POST',headers:{'Content-Type':'application/json','X-DJG-Token':token},body:JSON.stringify(params||{})});
        const j=await r.json();if(!j.ok)throw new Error(j.error);return j.result===undefined?null:j.result}
      catch(e){console.error(method,e);const t=document.querySelector('#toast');if(t){t.textContent='Not saved: '+e.message;t.style.display='block';setTimeout(()=>t.style.display='none',4000)}return undefined}
    },
  };
  /* native pickers in the desktop app; a typed path in development */
  async function dialog(opts){const tauri=root.__TAURI__;
    if(tauri&&tauri.core){const r=tauri.dialog?await tauri.dialog.open(opts):await tauri.core.invoke('plugin:dialog|open',{options:opts});return Array.isArray(r)?r[0]:r}
    return prompt(opts.directory?'Path of your music folder':'Path of the audio file')}
  /* v2: compact mode shrinks the window to the compact column and Expand gives the old size back (desktop app only) */
  let saved=null;
  async function winCompact(on,width){const w=root.__TAURI__&&root.__TAURI__.window;if(!w)return;try{const win=w.getCurrentWindow();const sf=await win.scaleFactor();
    if(on){const sz=await win.innerSize();if(!saved)saved={w:sz.width/sf,h:sz.height/sf};await win.setMinSize(new w.LogicalSize(320,420));await win.setSize(new w.LogicalSize(Math.round(width),Math.round(saved.h)))}
    else if(saved){await win.setSize(new w.LogicalSize(Math.round(saved.w),Math.round(saved.h)));saved=null}}catch(e){console.error('resize',e)}}
  root.API=API;root.winCompact=winCompact;
  root.pickFolder=()=>dialog({directory:true,multiple:false,title:'Add a music folder'});
  root.pickFile=()=>dialog({directory:false,multiple:false,title:'Find the missing file',filters:[{name:'Audio',extensions:['mp3','wav','aif','aiff','flac','ogg']}]});
})(window);
