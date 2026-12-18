/* Graph structure and drawing geometry, from the agreed alpha mockup, without DOM or storage (test/graph.test.js).
   A graph is {nodes:[{id,track}], links:[[fromNode,toNode]]}: a node with two outgoing links is a branch, with two
   incoming links a rejoin (data model 5.1). */
(function(root){
const nodeById=(g,id)=>g.nodes.find(n=>n.id===id);
const preds=(g,id)=>g.links.filter(l=>l[1]===id).map(l=>l[0]);
const succs=(g,id)=>g.links.filter(l=>l[0]===id).map(l=>l[1]);
const linked=(g,x,y)=>g.links.some(l=>l[0]===x&&l[1]===y);
function reach(g,start,dir){const seen=new Set(),st=[...start];while(st.length){const x=st.pop();if(seen.has(x))continue;seen.add(x);(dir>0?succs:preds)(g,x).forEach(y=>st.push(y))}return seen}
const tracksOf=(g,ids)=>new Set([...ids].map(i=>nodeById(g,i).track));
/* the one rule, "for now" (data model 5.1): refuse X->Y if a track that can come at or before X also comes at or after Y.
   Returns true if allowed, else the id of the track that would be played twice. The store checks the same rule. */
function linkOK(g,x,y){if(x===y)return nodeById(g,x).track;const A=tracksOf(g,reach(g,[x],-1)),B=tracksOf(g,reach(g,[y],1));for(const t of A)if(B.has(t))return t;return true}
const NW=156,NH=52,GAP=96;
function layoutRaw(g){
  const depth={};const indeg={};g.nodes.forEach(n=>indeg[n.id]=preds(g,n.id).length);
  const q=g.nodes.filter(n=>!indeg[n.id]).map(n=>n.id);q.forEach(i=>depth[i]=0);
  while(q.length){const x=q.shift();for(const y of succs(g,x)){depth[y]=Math.max(depth[y]??0,depth[x]+1);if(--indeg[y]===0)q.push(y)}}
  const L=Math.max(0,...Object.values(depth));const layers=Array.from({length:L+1},()=>[]);
  const up={},dn={},kind={},lay={};const add=(id,k,l)=>{kind[id]=k;lay[id]=l;up[id]=[];dn[id]=[];layers[l].push(id)};
  g.nodes.forEach(n=>add(n.id,'n',depth[n.id]));
  const chains={};
  g.links.forEach(([a,b])=>{let prev=a;const ch=[];for(let l=depth[a]+1;l<depth[b];l++){const v='v:'+a+'|'+b+'|'+l;add(v,'v',l);up[v].push(prev);dn[prev].push(v);ch.push(v);prev=v}up[b].push(prev);dn[prev].push(b);chains[a+'|'+b]=ch});
  const idx={};const reidx=l=>layers[l].forEach((v,i)=>idx[v]=i);layers.forEach((_,l)=>reidx(l));
  const bary=(v,nb)=>nb[v].length?nb[v].reduce((s,x)=>s+idx[x],0)/nb[v].length:idx[v];
  for(let it=0;it<6;it++){
    for(let l=1;l<=L;l++){const b=Object.fromEntries(layers[l].map(v=>[v,bary(v,up)]));layers[l].sort((x,y)=>b[x]-b[y]||idx[x]-idx[y]);reidx(l)}
    for(let l=L-1;l>=0;l--){const b=Object.fromEntries(layers[l].map(v=>[v,bary(v,dn)]));layers[l].sort((x,y)=>b[x]-b[y]||idx[x]-idx[y]);reidx(l)}
  }
  const half=v=>kind[v]==='n'?NH/2:0;const sep=(a,b)=>half(a)+half(b)+(kind[a]==='n'&&kind[b]==='n'?20:kind[a]==='n'||kind[b]==='n'?16:12);
  const y={};layers.forEach(ly=>{let c=0;ly.forEach((v,i)=>{if(i)c+=sep(ly[i-1],v);y[v]=c})});
  const place=(ly,want)=>{const n=ly.length;if(!n)return;const f=[],b=[];
    for(let i=0;i<n;i++)f[i]=i?Math.max(want[i],f[i-1]+sep(ly[i-1],ly[i])):want[i];
    for(let i=n-1;i>=0;i--)b[i]=i<n-1?Math.min(want[i],b[i+1]-sep(ly[i],ly[i+1])):want[i];
    let p=null;for(let i=0;i<n;i++){let v=(f[i]+b[i])/2;if(i)v=Math.max(v,p+sep(ly[i-1],ly[i]));y[ly[i]]=p=v}};
  const mean=(v,nbs)=>{const xs=nbs.flatMap(nb=>nb[v]);return xs.length?xs.reduce((s,x)=>s+y[x],0)/xs.length:y[v]};
  for(let it=0;it<8;it++){
    for(let l=1;l<=L;l++)place(layers[l],layers[l].map(v=>mean(v,[up])));
    for(let l=L-1;l>=0;l--)place(layers[l],layers[l].map(v=>mean(v,[dn])));
  }
  for(let l=0;l<=L;l++)place(layers[l],layers[l].map(v=>mean(v,[up,dn])));
  // snap rows so straight runs stay exactly straight
  Object.keys(y).forEach(v=>y[v]=Math.round(y[v]));
  return {depth,y,lay,chains,L};
}
/* geometry: plain, or with a focus lens (the focused column full size, columns further away smaller) */
function geo(g,focus,pad){
  const R=layoutRaw(g);const lf=focus!=null&&R.depth[focus]!=null?R.depth[focus]:null;
  const sc=l=>lf==null?1:Math.max(.6,1-.16*Math.abs(l-lf));
  const xs=[];let x=30;for(let l=0;l<=R.L;l++){xs[l]=x;x+=(NW+GAP)*sc(l)}
  const yf=lf==null?0:R.y[focus];
  const Yr=v=>yf+(R.y[v]-yf)*sc(R.lay[v]);
  const ks=Object.keys(R.y);const off=30-Math.min(...ks.map(v=>Yr(v)-NH*sc(R.lay[v])/2));
  const Y=v=>Yr(v)+off;
  const pos={};g.nodes.forEach(n=>{const l=R.depth[n.id],s=sc(l);pos[n.id]={x:xs[l],y:Y(n.id)-NH*s/2,s,l}});
  const routes={};g.links.forEach(([a,b])=>{const la=R.depth[a],lb=R.depth[b];const pts=[[xs[la]+NW*sc(la)+pad,Y(a)]];
    R.chains[a+'|'+b].forEach(v=>{const l=R.lay[v];pts.push([xs[l]-pad,Y(v)],[xs[l]+NW*sc(l)+pad,Y(v)])});pts.push([xs[lb]-pad,Y(b)]);routes[a+'|'+b]=pts});
  const W=x+10,H=Math.max(...g.nodes.map(n=>pos[n.id].y+NH*pos[n.id].s))+30;
  return {pos,routes,W,H};
}
/* orthogonal lines with small rounded corners: out of a track, one vertical step in the gap, into the next */
function routePath(pts){let d=`M${pts[0][0]},${pts[0][1]}`;
  for(let i=1;i<pts.length;i++){const[x0,y0]=pts[i-1],[x1,y1]=pts[i];
    if(i%2){const dy=y1-y0,mx=(x0+x1)/2;if(Math.abs(dy)<1){d+=` L${x1},${y1}`;continue}const sg=Math.sign(dy),r=Math.min(7,Math.abs(dy)/2,(x1-x0)/4);
      d+=` L${mx-r},${y0} Q${mx},${y0} ${mx},${y0+sg*r} L${mx},${y1-sg*r} Q${mx},${y1} ${mx+r},${y1} L${x1},${y1}`}
    else d+=` L${x1},${y1}`}
  return d}
const api={nodeById,preds,succs,linked,reach,tracksOf,linkOK,NW,NH,GAP,layoutRaw,geo,routePath};
if(typeof module!=='undefined')module.exports=api;else root.DJGGraph=api;
})(this);
