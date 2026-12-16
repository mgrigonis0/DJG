const HM=require('/home/user/site/score.js'),D=require('/tmp/work/data9.json');
const T=D.tracks,L=process.argv[2]||'auto4';
function pair(a,b){let s=0,st=0,s2=0,st2=0,n=0;const t0=Date.now();
 for(const pa of T[a].phrases[L])for(const pb of T[b].phrases[L]){const r=HM.scoreAny(T[a],pa,T[b],pb),q=HM.score(T[a],pa,T[b],pb);s+=r.s;st+=r.st;s2+=q.s;st2+=q.st;n++}
 return [Math.round(s/n),Math.round(st/n),Math.round(s2/n),Math.round(st2/n),Date.now()-t0+'ms/'+n]}
const out=[];for(let a=0;a<8;a++)for(let b=a+1;b<8;b++){const x=pair(a,b),y=pair(b,a);out.push([(x[0]+y[0])/2,(x[1]+y[1])/2,(x[2]+y[2])/2,(x[3]+y[3])/2,T[a].title+' + '+T[b].title,x[4]])}
out.sort((p,q)=>q[1]-p[1]);console.log('any n/st | locked n/st');out.forEach(r=>console.log(r.slice(0,4).join(' '),' ',r[4],r[5]));
