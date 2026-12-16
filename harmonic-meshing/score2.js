// Harmonic meshing scorer v2 (research-based; see the "Harmonic compatibility for DJ mixing" report).
// Sensory roughness (Hutchinson & Knopoff, as in Harrison & Pearce's incon) between A's and B's notes, each register
// placed in a real octave with 6 harmonics, so low clashes are rougher by physics and a tuning gap makes unisons rough.
// Like Gebhardt, Davies & Seeber (DAFx-15), the roughness is judged relative to the same two phrases with B
// transposed to every other key: +1 = this is the smoothest possible key relation, 0 = average, -1 = the roughest.
(function(root){
const HM=root.HM||require('./score.js');
const OCT=[60,60,60],NH=6;                       // harmony only: every register judged at the same pitch height, so low notes are not penalised for beating/mud
const P={ks:3,dir:1,km:.5,kt:8,bb:0,detune:0,prop:3,mid:50,span:45,win:8,pct:.1,safe:90,e0:.12};
const hz=m=>440*Math.pow(2,(m-69)/12);
function g(f1,f2){const fm=(f1+f2)/2,cb=1.72*Math.pow(fm,.65),y=Math.abs(f1-f2)/cb;if(y>1.2)return 0;const z=y/.25;return Math.pow(z*Math.exp(1-z),2)}
// K[k][X][Y]: roughness of note X of A against note Y of B transposed up k semitones (B detuned by `cents`)
const KC={};
function kernels(cents){const ct=Math.round(cents),key=ct+'/'+P.bb+'/'+P.dir;if(KC[key])return KC[key];const Ks=[];
 for(let k=0;k<12;k++){const K=[];
  for(let X=0;X<36;X++){K[X]=new Float64Array(36);const mx=OCT[X/12|0]+X%12,fx=hz(mx);
   for(let Y=0;Y<36;Y++){const q=Y/12|0,my=OCT[q]+(Y%12+k)%12+ct/100;
    // within a register the octave of a pitch class is unknown: average the placement above and below
    // same register: the octave is unknown, so average the note above and below. Across registers the order is known
    // (bass under mid under high): the higher-register note sits above, so a semitone up is a ♭9 and down is a major 7th
    const p0=X/12|0,up=q>p0,dn=q<p0,y0=my<mx-.5?my+12:my;  // y0: B's note in the octave starting at A's note
    const places=P.dir&&up?[y0]:P.dir&&dn?[y0-12]:Math.abs(my-mx)>.5?[my,my>mx?my-12:my+12]:[my];let d=0;
    for(const m of places){const fy=hz(m);for(let i=1;i<=NH;i++)for(let j=1;j<=NH;j++)d+=g(i*fx,j*fy)/(i*j)}
    K[X][Y]=d/places.length*((X<12&&Y<12)?P.bb:1)}}
  Ks.push(K)}
 return KC[key]=Ks}
function vecs(t){if(t._V)return t._V;const B=HM.prep(t);return t._V=B.map(b=>{const v=new Float64Array(36);for(let X=0;X<36;X++)v[X]=b.v[X/12|0][X%12]*b.w;return v})}
function sum(V,i0,i1,wrap0,wrapN){const v=new Float64Array(36);let n=0;for(let i=i0;i<i1;i++){const r=V[wrapN?wrap0+((i-wrap0)%wrapN):i];if(!r)continue;for(let X=0;X<36;X++)v[X]+=r[X];n++}if(n)for(let X=0;X<36;X++)v[X]/=n;return v}
function rough(a,b,K){let r=0;for(let X=0;X<36;X++){const ax=a[X];if(ax<1e-4)continue;const KX=K[X];for(let Y=0;Y<36;Y++){const by=b[Y];if(by>=1e-4)r+=ax*by*KX[Y]}}return r}
// compare roughness at the real key relation (k=0) with every transposition
function rel(a,b,Ks){const R=Ks.map(K=>rough(a,b,K)),m=R.reduce((x,y)=>x+y)/12,mn=Math.min(...R),mxx=Math.max(...R);
 // proportional: how much smoother (or rougher) than the average key relation, so near-equal roughness can't saturate
 const c=P.prop?Math.max(-1,Math.min(1,P.prop*(m-R[0])/(m||1))):R[0]<=m?(m-R[0])/((m-mn)||1):-(R[0]-m)/((mxx-m)||1);return {c,R,best:R.indexOf(mn)}}
const en=v=>v.reduce((x,y)=>x+y,0);
const KK_MA=[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],KK_MI=[6.33,2.68,3.52,5.38,2.6,3.53,2.54,4.75,3.98,2.69,3.34,3.17];
function corr(a,b){const ma=en(a)/12,mb=en(b)/12;let n=0,da=0,db=0;for(let i=0;i<12;i++){n+=(a[i]-ma)*(b[i]-mb);da+=(a[i]-ma)**2;db+=(b[i]-mb)**2}return da&&db?n/Math.sqrt(da*db):0}
// common scale of the sum: add A's and B's notes (each track weighted equally), find the common scale that leaves the
// least energy outside it, and measure the energy outside beyond what each track has outside on its own
const SC={'major':[0,2,4,5,7,9,11],'natural minor':[0,2,3,5,7,8,10],'harmonic minor':[0,2,3,5,7,8,11],'melodic minor':[0,2,3,5,7,9,11],'dorian':[0,2,3,5,7,9,10],'mixolydian':[0,2,4,5,7,9,10],'lydian':[0,2,4,6,7,9,11],'phrygian':[0,1,3,5,7,8,10]};
const PRI={'major':.004,'natural minor':.004,'dorian':.002,'mixolydian':.002};
const NN=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
function fold(v){const c=new Array(12).fill(0);for(let X=0;X<36;X++)c[X%12]+=v[X];const t=en(c)||1;return c.map(x=>x/t)}
function bestScale(c){let b=null;for(let r=0;r<12;r++)for(const [n,iv] of Object.entries(SC)){const m=new Array(12).fill(0);iv.forEach(i=>m[(r+i)%12]=1);
 const out=c.reduce((s,x,k)=>s+(m[k]?0:x),0)-(PRI[n]||0)-.001*(c[r]);if(!b||out<b.out)b={out,r,n,m}}
 b.out=c.reduce((s,x,k)=>s+(b.m[k]?0:x),0);b.name=NN[b.r]+' '+b.n;return b}
function together(a,b){const ca=fold(a),cb=fold(b),cs=ca.map((x,k)=>.5*(x+cb[k])),S=bestScale(cs),SA=bestScale(ca),SB=bestScale(cb);
 const extra=Math.max(0,S.out-.5*(SA.out+SB.out));
 const foreign=[];for(let k=0;k<12;k++)if(!S.m[k]&&cs[k]>.03)foreign.push({k,n:NN[k],from:ca[k]>=cb[k]?'A':'B',e:cs[k]});
 return {scale:S.name,out:S.out,extra,foreign,sa:SA.name,sb:SB.name}}
// how well each pitch class fits a phrase: Krumhansl-Kessler fit averaged over the keys the phrase could be in
function keyFit(ph){if(ph._kf&&ph._kfT===P.kt)return ph._kf;const c=ph.chroma,ks=[];
 for(let r=0;r<12;r++)for(const pr of [KK_MA,KK_MI]){const rot=pr.map((_,k)=>pr[(k-r+12)%12]);ks.push([corr(c,rot),rot])}
 const mx=Math.max(...ks.map(k=>k[0]));let z=0;const f=new Array(12).fill(0);
 for(const [q,rot] of ks){const p=Math.exp(P.kt*(q-mx));z+=p;const lo=Math.min(...rot),hi=Math.max(...rot);rot.forEach((v,k)=>f[k]+=p*(v-lo)/(hi-lo))}
 ph._kfT=P.kt;return ph._kf=f.map(x=>x/z)}
// incoming notes foreign to the playing phrase's key (and half the other way), beyond what each phrase has itself
function misfit(pa,pb){const fA=keyFit(pa),fB=keyFit(pb),ca=pa.chroma,cb=pb.chroma,sa=en(ca)||1,sb=en(cb)||1;
 const m=(c,f,s)=>c.reduce((t,x,k)=>t+x*(1-f[k]),0)/s;
 return Math.max(0,((m(cb,fA,sb)-m(cb,fB,sb))+.5*(m(ca,fB,sa)-m(ca,fA,sa)))/1.5)}
function score(tA,pa,tB,pb,lockOpt){
 const VA=vecs(tA),VB=vecs(tB),ia=pa.b0*4,ib=pb.b0*4,nA=Math.min((pa.b1-pa.b0)*4,VA.length-ia),nB=Math.min((pb.b1-pb.b0)*4,VB.length-ib);
 const cents=((tB.tuning||0)-(tA.tuning||0))*100,conf=Math.min(1,Math.min(tA.tconf??1,tB.tconf??1)/.35),Ks=kernels(P.detune?cents*conf:0);
 if(nA<=0||nB<=0)return {s:P.safe,st:P.safe,cons:100,fit:100,cents:0,conf,cov:0,rel:0,out:0,clash:[],sus:0,list:[],n:0,v:2};
 // any offset: averaging over every beat offset of B (looping in its phrase) is exactly A's mean notes against B's mean notes
 const a=sum(VA,ia,ia+nA),b=sum(VB,ib,ib+nB),r=rel(a,b,Ks);
 // tonal weight: with (almost) no steady notes on one side nothing can clash; blend toward safe
 const te=Math.min(1,Math.min(en(a),en(b))/P.e0);
 const tg=together(a,b),mis=misfit(pa,pb),kf=Math.max(0,1-P.km*mis)*Math.max(0,1-P.ks*tg.extra);
 const s=te*(P.mid+P.span*r.c)*kf+(1-te)*P.safe;
 // strict: the rough end of all 2-bar windows of A against all 2-bar windows of B
 const W=Math.min(P.win,nA,nB),cs=[];
 for(let t=0;t+W<=nA;t+=4){const wa=sum(VA,ia+t,ia+t+W);if(en(wa)<P.e0*.5)continue;
  for(let u=0;u<nB;u+=4){const wb=sum(VB,ib+u,ib+u+W,ib,nB);if(en(wb)<P.e0*.5)continue;const q=rel(wa,wb,Ks);const tw=Math.min(1,Math.min(en(wa),en(wb))/P.e0);cs.push(tw*(P.mid+P.span*q.c)*kf+(1-tw)*P.safe)}}
 cs.sort((x,y)=>x-y);const lo=cs.length?cs[Math.floor(cs.length*P.pct)]:s,st=Math.min(s,(s+lo)/2);
 // per beat, both phrases starting together: which beats are rougher than the average key relation
 const n=Math.min(nA,nB),clash=[];let sus=0,cov=0;
 for(let t=0;t<n;t++){const x=VA[ia+t],y=VB[ib+t],q=rel(x,y,Ks),e=Math.min(en(x),en(y));if(e>P.e0*.5)cov++;const c=e>P.e0*.5&&q.c<-.3&&q.R[0]>.02?1:0;clash.push(c);sus+=c}
 // which note pairs add the most roughness beyond the average transposition
 const K0=Ks[0],pairs=[];for(let X=0;X<36;X++){if(a[X]<.01)continue;for(let Y=0;Y<36;Y++){if(b[Y]<.01)continue;let m=0;for(const K of Ks)m+=K[X][Y];m/=12;const ex=a[X]*b[Y]*(K0[X][Y]-m);if(ex>0)pairs.push({nx:'A',p:X/12|0,x:X%12,ny:'B',q:Y/12|0,y:Y%12,w:K0[X][Y],ex})}}
 pairs.sort((p,q)=>q.ex-p.ex);const tot=pairs.reduce((x,p)=>x+p.ex,0)||1;
 const list=pairs.slice(0,5).filter(p=>p.ex/tot>.1).map(p=>({...p,share:p.ex/tot}));
 const shift=r.best>6?r.best-12:r.best;
 return {s:Math.round(s),st:Math.round(st),c:r.c,cons:Math.round(50+50*r.c),fit:Math.round(100*kf),mis,tg,cents:Math.round(Math.abs(cents)),conf,cov:n?cov/n:0,te,rel:r.R[0],shift,lo:Math.round(lo),clash,sus,list,n,v:2,any:true}}
const api={score,kernels,P,set:o=>{Object.assign(P,o);for(const k in KC)delete KC[k]}};
if(typeof module!=='undefined')module.exports=api;else root.HM2=api;
})(this);
