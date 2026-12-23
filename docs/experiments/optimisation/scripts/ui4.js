const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();
for(const [n,h] of [[30,0],[30,1],[100,1]]){const p=await b.newPage({viewport:{width:440,height:820}});
 await p.addInitScript(()=>{window.__lt=[];new PerformanceObserver(l=>{for(const e of l.getEntries())window.__lt.push([e.startTime,e.duration])}).observe({entryTypes:['longtask']})});
 await p.goto(`file:///tmp/ui/scaled.html?n=${n}&h=${h}`);await p.waitForSelector('[data-act="pick"]');
 await p.click('[data-act="pick"]');await p.waitForTimeout(500);const mx=await p.$('[data-act="mix"]:not([disabled])');if(mx)await mx.click();
 await p.waitForTimeout(8000);
 const r={n,harmFilter:h};
 const blk=async(sel,k)=>{await p.evaluate(()=>window.__lt=[]);const t=Date.now();await p.click(sel);await p.waitForTimeout(6000);
   r[k]=await p.evaluate(()=>Math.round(window.__lt.reduce((a,x)=>a+x[1],0)))};
 await blk('[data-act="grid"][data-v="4"]','grid4_ms');await blk('[data-act="grid"][data-v="32"]','grid32_ms');await blk('[data-act="hmode"][data-v="normal"]','normal_ms');await blk('[data-act="grid"][data-v="4"]','grid4_again_ms');
 console.log(JSON.stringify(r));await p.close()}
await b.close()})();
