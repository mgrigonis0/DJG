const {chromium}=require('playwright');
const act=async(p,sel,label,inp)=>{const ms=await p.evaluate(async([sel,inp])=>{const el=document.querySelector(sel);if(!el)return -1;const t=performance.now();
  if(inp!=null){el.value=inp;el.dispatchEvent(new Event('input',{bubbles:true}))}else el.click();
  await new Promise(r=>requestAnimationFrame(()=>setTimeout(r,0)));return performance.now()-t},[sel,inp]);
  // also wait until no long task for 400ms (debounced renders, detail loads)
  const t0=Date.now();await p.waitForTimeout(600);return ms};
(async()=>{const b=await chromium.launch();
for(const n of [30,300,1000]){const p=await b.newPage({viewport:{width:440,height:820}});const cdp=await p.context().newCDPSession(p);await cdp.send('Performance.enable');
 const t=Date.now();await p.goto('file:///tmp/ui/scaled.html?n='+n);await p.waitForSelector('[data-act="pick"]',{timeout:120000});const boot=Date.now()-t;
 const r={n,boot};
 r.libTab=await act(p,'[data-tab="lib"]');r.playTab=await act(p,'[data-tab="play"]');
 r.search=await act(p,'#q',0,'Pier');r.clear=await act(p,'#q',0,'');
 r.pick1=await act(p,'[data-act="pick"]');await p.waitForTimeout(3000);
 r.grid4=await act(p,'[data-act="grid"][data-v="4"]');r.normal=await act(p,'[data-act="hmode"][data-v="normal"]');r.grid32=await act(p,'[data-act="grid"][data-v="32"]');
 const m=await cdp.send('Performance.getMetrics');const g=k=>m.metrics.find(x=>x.name===k).value;r.heapMB=Math.round(g('JSHeapUsedSize')/2**20);r.nodes=g('Nodes');
 const rows=await p.$$eval('[data-act="pick"]',x=>x.length);r.rows=rows;
 console.log(JSON.stringify(Object.fromEntries(Object.entries(r).map(([k,v])=>[k,typeof v==='number'?Math.round(v):v]))));await p.close()}
await b.close()})();
