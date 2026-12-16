const H=require('/home/user/site/score2.js'),D=require('/home/user/site/data.json'),T=D.tracks;
if(process.argv[2])H.set(JSON.parse(process.argv[2]));
const ph=(a,l,i)=>T[a].phrases[l][i];
const one=(a,i,b,j,l)=>H.score(T[a],ph(a,l,i),T[b],ph(b,l,j));
const avg=(a,b,l='auto4')=>{let s=0,st=0,n=0;for(const pa of T[a].phrases[l])for(const pb of T[b].phrases[l]){const r=H.score(T[a],pa,T[b],pb);s+=r.s;st+=r.st;n++}return {s:s/n,st:st/n}};
const both=(a,b)=>{const x=avg(a,b),y=avg(b,a);return {s:(x.s+y.s)/2,st:(x.st+y.st)/2}};
const tests=[
 ['Ashiko+Freak (meshes)',()=>both(6,7),65,100],['I Felt Love+invercargirl (meshes)',()=>both(0,1),60,100],['Susana+Yere (meshes)',()=>both(4,5),60,100],
 ['Ashiko A5 x Freak B7 (~90)',()=>one(6,4,7,6,'auto'),78,100],['Ashiko A5 x Freak B8 (~90)',()=>one(6,4,7,7,'auto'),78,100],
 ['I Felt Love+Santa Catarina (good, not totally)',()=>both(0,2),55,80],['Blue A11 x inv B12 (between yellow and green)',()=>one(0,10,1,11,'auto4'),45,80],['Blue A11 x inv B15 (between yellow and green)',()=>one(0,10,1,14,'auto4'),45,80],
 ['Blue A18 x Yere B19 (bad)',()=>one(0,17,5,18,'auto4'),0,40],['The Beach+Yere (doubtful)',()=>both(3,5),0,55],
 ['Yere A3 x Freak B8 (agreed with 65)',()=>one(5,2,7,7,'auto4'),55,80],['Yere A2 x Freak B11 (agreed with 63)',()=>one(5,1,7,10,'auto4'),50,75],
 ['I Felt Love+Ashiko (keys a semitone apart)',()=>both(0,6),0,45],['I Felt Love+Freak (keys a semitone apart)',()=>both(0,7),0,45],['Santa Catarina+Yere (keys a semitone apart)',()=>both(2,5),0,45]];
let pass=0;const rows=[];for(const [n,f,lo,hi] of tests){const r=f(),ok=r.s>=lo&&r.s<=hi;pass+=ok;rows.push({n,lo,hi,s:Math.round(r.s),st:Math.round(r.st),ok});console.log((ok?'ok  ':'FAIL')+' '+n.padEnd(48)+' normal '+Math.round(r.s)+' strict '+Math.round(r.st)+'  target '+lo+'-'+hi)}
console.log('pass',pass+'/'+tests.length,JSON.stringify(H.P));if(process.argv[3])require('fs').writeFileSync(process.argv[3],JSON.stringify(rows));
