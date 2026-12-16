// Harmonic meshing scorer: register-aware, bass-weighted, beat-by-beat.
// Works in the page (window.HM) and in node (require) for calibration.
(function(root){
const SYM=[0,1,.45,.12,.08,0,.8];                       // same register, by interval class
const DIR=[0,.9,.35,.1,.06,.03,.6,0,.1,.08,.25,.45];    // upper note above lower note, by semitones: b9 .9, maj7 .45, #11 .6
const BASS=1.5, EX=.06, HARSH=.6, SUS=2;
const SC={'major':[0,2,4,5,7,9,11],'natural minor':[0,2,3,5,7,8,10],'harmonic minor':[0,2,3,5,7,8,11],'melodic minor':[0,2,3,5,7,9,11],'dorian':[0,2,3,5,7,9,10],'mixolydian':[0,2,4,5,7,9,10],'lydian':[0,2,4,6,7,9,11],'phrygian':[0,1,3,5,7,8,10]};
const NN=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const CAL={c0:.2,c1:.9,f0:-.05,f1:.35};
function scaleMask(name){const sp=name.indexOf(' '),r=NN.indexOf(name.slice(0,sp)),m=new Array(12).fill(0);for(const i of SC[name.slice(sp+1)])m[(r+i)%12]=1;return m}
// beat -> {v: 3x12 salience shares, w: tonal weight}
function prep(t){if(t._B)return t._B;
 t._B=t.R.map(bands=>{const v=bands.map(x=>{const s=[...x].sort((a,b)=>a-b),md=(s[5]+s[6])/2;const u=x.map(y=>Math.max(0,y-md-3));
  // energy a semitone from a clearly stronger note is smear (detuned layers, slides, vibrato), not a second note
  return u.map((y,k)=>{const nb=Math.max(u[(k+1)%12],u[(k+11)%12]);return y>=nb?y:y*Math.max(0,Math.min(1,(y/nb-.6)/.4))})});
  const tot=v.flat().reduce((a,b)=>a+b,0);const n=tot>0?v.map(x=>x.map(y=>y/tot)):v;return {v:n,tot}});
 // beat weight relative to this track's own note level (80th percentile beat), so thin mixes aren't treated as silent
 const ts=t._B.map(b=>b.tot).sort((a,b)=>a-b),p80=ts[Math.floor(ts.length*.8)]||1;t._B.forEach(b=>b.w=Math.min(1,b.tot/p80));
 t._B.forEach(b=>b.self=rough(b.v,rootOf(b.v)));return t._B}
function pairW(p,x,q,y,root){ // weight for note x in register p against note y in register q
 let w;if(p===q)w=SYM[Math.min((x-y+12)%12,(y-x+12)%12)];else if(p<q)w=DIR[(y-x+12)%12];else w=DIR[(x-y+12)%12];
 if(root>=0){const rx=(x-root+12)%12,ry=(y-root+12)%12;if((rx===4&&ry===10)||(rx===10&&ry===4))w*=.3} // dominant-7 tritone
 return w}
function rootOf(a,b){let r=-1,m=0;for(let k=0;k<12;k++){const e=a[0][k]+(b?b[0][k]:0);if(e>m){m=e;r=k}}return m>.05?r:-1}
// roughness of one sound: each pair of notes adds min(amplitude) x interval weight (bass pairs x1.5)
function rough(v,root){let d=0;
 for(let P=0;P<36;P++){const p=P/12|0,x=P%12,ax=v[p][x];if(ax<.004)continue;
  for(let Q=P+1;Q<36;Q++){const q=Q/12|0,y=Q%12,ay=v[q][y];if(ay<.004)continue;d+=Math.min(ax,ay)*pairW(p,x,q,y,root)*(p===0||q===0?BASS:1)}}
 return d}
const mixOf=(a,b)=>a.map((r,p)=>r.map((x,k)=>.5*(x+b[p][k])));
const wrap=x=>x-Math.round(x);
// notes a phrase can take without sounding foreign: everything it plays, plus every note of any scale that fits
// what it plays about as well as the best one (a phrase that never plays A or A# leaves both open)
let MARGIN=.02;
function openMask(ph){if(ph._om&&ph._omM===MARGIN)return ph._om;const c=ph.chroma,s=[...c].sort((a,b)=>a-b),md=(s[5]+s[6])/2,p=c.map(x=>Math.max(0,x-md)),t=p.reduce((a,b)=>a+b,0)||1,q=p.map(x=>x/t);
 const cv=[];for(let r=0;r<12;r++)for(const iv of Object.values(SC)){const m=new Array(12).fill(0);iv.forEach(i=>m[(r+i)%12]=1);cv.push([q.reduce((a,x,k)=>a+x*m[k],0),m])}
 const b=Math.max(...cv.map(x=>x[0])),u=new Array(12).fill(0);cv.forEach(([v,m])=>{if(v>=b-MARGIN)m.forEach((x,k)=>{if(x)u[k]=1})});
 const mx=Math.max(...c)||1;c.forEach((x,k)=>{if(x/mx>=.08)u[k]=1});ph._omM=MARGIN;return ph._om=u}
// off=undefined: both phrases start together on their first downbeat (beat t of A against beat t of B).
// off=k: B is shifted by k beats and loops inside its own phrase, so A's whole phrase is covered.
function score(tA,pa,tB,pb,off){
 const BA=prep(tA),BB=prep(tB),ia=pa.b0*4,ib0=pb.b0*4,nA=Math.min((pa.b1-pa.b0)*4,BA.length-ia),nB=Math.min((pb.b1-pb.b0)*4,BB.length-ib0);
 const lock=off==null,n=lock?Math.min(nA,nB):nA,bi=t=>ib0+(lock?t:(t+off)%nB);
 if(n<=0||nB<=0)return {s:95,st:95,cons:100,fit:100,cents:0,conf:0,cov:0,rel:0,out:0,clash:[],sus:0,list:[],n:0};

 const mA=openMask(pa),mB=openMask(pb);
 let sw=0,sr=0,outB=0,outA=0,ownB=0,ownA=0,ea=0,eb=0;const clash=new Array(n).fill(0),notes={},pairs=Array.from({length:n},()=>new Set());
 for(let t=0;t<n;t++){const A=BA[ia+t],B=BB[bi(t)],w=Math.min(A.w,B.w);
  const M=mixOf(A.v,B.v),root=rootOf(M);
  if(w>.02){const rel=rough(M,root)-.5*(A.self+B.self);sr+=w*rel;sw+=w}
  for(let p=0;p<3;p++)for(let k=0;k<12;k++){const a=A.v[p][k]*A.w,b=B.v[p][k]*B.w;ea+=a;eb+=b;
   if(!mA[k])outB+=b;if(!mB[k])ownB+=b;if(!mB[k])outA+=a;if(!mA[k])ownA+=a}
  if(A.w>=.3&&B.w>=.3){const a=A.v,b=B.v;
   for(let P=0;P<36;P++){const p=P/12|0,x=P%12,mP=M[p][x];if(mP<EX)continue;
    for(let Q=P+1;Q<36;Q++){const q=Q/12|0,y=Q%12;if(M[q][y]<EX)continue;const wv=pairW(p,x,q,y,root);if(wv<HARSH)continue;
     const ex=Math.min(mP,M[q][y])-.5*Math.min(a[p][x],a[q][y])-.5*Math.min(b[p][x],b[q][y]);if(ex<EX)continue;
     // which side brought each note, and is it outside the other side's scale?
     const sx=b[p][x]>=a[p][x]?'B':'A',sy=b[q][y]>=a[q][y]?'B':'A';
     const outX=sx==='B'?!mA[x]:!mB[x],outY=sy==='B'?!mA[y]:!mB[y];if(!outX&&!outY)continue;
     const key=sx+P+sy+Q;pairs[t].add(key);notes[key]=notes[key]||{nx:sx,p,x,ny:sy,q,y,w:wv,beats:0,held:0};notes[key].beats++}}}
 }
 const rel=sw>0?sr/sw:0,cons=Math.max(0,Math.min(1,1-(rel-CAL.c0)/(CAL.c1-CAL.c0)));
 const out=((ea?0:0)+(eb?(outB-ownB)/eb:0)+.5*(ea?(outA-ownA)/ea:0))/1.5,fit=Math.max(0,Math.min(1,1-(out-CAL.f0)/(CAL.f1-CAL.f0)));
 const cents=Math.abs(wrap((tA.tuning||0)-(tB.tuning||0)))*100,conf=Math.min(1,Math.min(tA.tconf??1,tB.tconf??1)/.35),tp=conf*Math.max(0,Math.min(1,(cents-15)/30));
 // coverage: how much of the phrase pair has steady notes on both sides; where one side is drums only, nothing can clash
 let cov=0;for(let t=0;t<n;t++)cov+=Math.min(BA[ia+t].w,BB[bi(t)].w);cov=n?cov/n:0;
 const te=Math.min(1,cov/.35),h=(.5*cons+.5*fit)*(1-.5*tp),s=te*h+(1-te)*.95; // no steady notes on one side (drums only) is harmonically safe
 // a clash counts only when the same two notes keep clashing on consecutive beats (a held clash, not a passing note)
 let sus=0;for(let t=0;t<n;t++){let h=false;for(const k of pairs[t])if((t>0&&pairs[t-1].has(k))||(t<n-1&&pairs[t+1].has(k))){h=true;notes[k].held++}if(h){clash[t]=1;sus++}}
 let st=s;if(sus>=SUS)st=Math.min(s,.6-.3*Math.min(1,(sus-2)/6)); // one held 2-beat clash caps at 60, a bar or more of it at 30if(cents>25&&conf>=.99)st=Math.min(st,.4);
 const list=Object.values(notes).filter(c=>c.held>=2).sort((a,b)=>b.beats*b.w-a.beats*a.w);
 return {s:Math.round(100*s),st:Math.round(100*st),cons:Math.round(100*cons),fit:Math.round(100*fit),cents:Math.round(cents),conf,cov,rel,out,clash,sus,list,n}}
// alignment-free: average the score over every beat offset of B against A (how it sounds wherever you drop or loop it)
function scoreAny(tA,pa,tB,pb){
 const nB=Math.max(1,Math.min((pb.b1-pb.b0)*4,prep(tB).length-pb.b0*4));const R=[];
 for(let o=0;o<nB;o++)R.push(score(tA,pa,tB,pb,o));
 const avg=f=>R.reduce((a,r)=>a+f(r),0)/R.length,base=score(tA,pa,tB,pb);
 const held={};R.forEach(r=>r.list.forEach(c=>{const k=c.nx+(c.p*12+c.x)+c.ny+(c.q*12+c.y);held[k]=held[k]||{...c,offs:0,beats:0,held:0};held[k].offs++;held[k].beats+=c.beats;held[k].held+=c.held}));
 const list=Object.values(held).map(c=>({...c,beats:Math.round(c.beats/R.length*10)/10,held:Math.round(c.held/R.length*10)/10,frac:c.offs/R.length})).sort((a,b)=>b.frac*b.w-a.frac*a.w);
 return {...base,any:true,s:Math.round(avg(r=>r.s)),st:Math.round(avg(r=>r.st)),cons:Math.round(avg(r=>r.cons)),fit:Math.round(avg(r=>r.fit)),rel:avg(r=>r.rel),
  sMin:Math.min(...R.map(r=>r.s)),stMin:Math.min(...R.map(r=>r.st)),stMax:Math.max(...R.map(r=>r.st)),clean:R.filter(r=>r.sus<SUS).length/R.length,offs:R.length,list,lock:base}}
const api={openMask,setMargin:m=>{MARGIN=m},score,scoreAny,prep,scaleMask,NN,CAL,REG:['bass','mid','high']};
if(typeof module!=='undefined')module.exports=api;else root.HM=api;
})(this);
