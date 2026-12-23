const fs=require('fs');require('/home/user/djg/app/ui/vendor/score.js');const HM=require('/home/user/djg/app/ui/vendor/score2.js');
const m=JSON.parse(fs.readFileSync('/tmp/mockdata2.json'));const tr=Object.fromEntries(m.state.tracks.map(t=>[t.id,t]));
const ids=Object.keys(m.det).slice(10,30);const out=[];const t0=Date.now();
for(const a of ids)for(const b of ids){if(a===b)continue;const A=m.det[a],B=m.det[b];A.tuning=tr[a].tuning;A.tconf=tr[a].tconf;B.tuning=tr[b].tuning;B.tconf=tr[b].tconf;
 for(const g of [4,8,16,32]){A.phrases[g].forEach((pa,i)=>B.phrases[g].forEach((pb,j)=>{const r=HM.score(A,pa,B,pb);out.push([a,b,g,i,j,r.s,r.st])}))}}
console.log('pairs',ids.length*(ids.length-1),'scores',out.length,'ms',Date.now()-t0);fs.writeFileSync('ref_fresh.json',JSON.stringify({ids,out}));
