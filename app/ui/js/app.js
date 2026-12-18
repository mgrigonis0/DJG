/* DJ Graph alpha UI. Ported from the agreed alpha mockup (project files alpha-mockup/index.html, 17 Dec 2026):
   same layout, behaviour and wording, now on your real library. What changed from the mockup is marked "real:".
   Scoring lives in scoring.js, graph structure and layout in graph.js, the backend client in api.js. */
(function(){   /* real: a function scope, not a bare block: older Safari (macOS 12) resolves names wrongly in async functions declared inside a block */
const CAMK={'1A':'G# minor','2A':'D# minor','3A':'A# minor','4A':'F minor','5A':'C minor','6A':'G minor','7A':'D minor','8A':'A minor','9A':'E minor','10A':'B minor','11A':'F# minor','12A':'C# minor','1B':'B major','2B':'F# major','3B':'C# major','4B':'G# major','5B':'D# major','6B':'A# major','7B':'F major','8B':'C major','9B':'G major','10B':'D major','11B':'A major','12B':'E major'};
/* real: tracks come from the library scan and analysis. A track not analysed yet has no key, BPM or energy;
   it shows in the library and is left out of suggestions until it has them. */
let TRACKS=[],T={},ORIG={};
const $=s=>document.querySelector(s);
/* v2: icons from Lucide (open source, ISC licence), the shapes people already know from other apps */
const ic=(d,f)=>`<svg class="ic" viewBox="0 0 24 24" width="1em" height="1em" fill="${f?'currentColor':'none'}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const ICON={play:ic('<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',1),stop:ic('<rect width="16" height="16" x="4" y="4" rx="2"/>',1),
  undo:ic('<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5 5.5 5.5 0 0 1-5.5 5.5H11"/>'),plus:ic('<path d="M5 12h14"/><path d="M12 5v14"/>'),minus:ic('<path d="M5 12h14"/>'),
  zoomIn:ic('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6"/><path d="M8 11h6"/>'),zoomOut:ic('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M8 11h6"/>'),help:ic('<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>'),chev:ic('<path d="m6 9 6 6 6-6"/>'),check:ic('<path d="M20 6 9 17l-5-5"/>')};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const now=()=>new Date().toISOString();
const fmtT=iso=>new Date(iso).toLocaleString([], {day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
/* Colour system. Neutral greys carry structure. Chroma is spent only where it means something, and kept moderate so nothing glares.
   1) Quality (fit, scores, ratings): red → yellow → green at even brightness, the convention people already read.
   2) Branches: categorical, all at the same lightness and chroma, so no branch shouts louder than another.
   3) Playing = the brightest neutral (white). Selection / your choice = one soft blue accent. Destructive = red, only on confirm. */
const q=s=>`hsl(${Math.round(120*Math.max(0,Math.min(1,s)))} 50% 47%)`;
const rcol=r=>r==null?'#5c5c5c':['#d9534f','#e08a3c','#d6b43f','#8fbf4f','#4caf6a'][r-1];
const scol=q;
const ecol=e=>`hsl(0 0% ${28+(e||0)*5}%)`;
/* real: ids are stored, so they must stay unique across sessions */
const nid=p=>p+(crypto.randomUUID?crypto.randomUUID():Math.random().toString(36).slice(2)+Date.now().toString(36)).replace(/-/g,'').slice(0,12);
const fmt=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;

/* ---------- data: layers 2 and 3 of the data model, mirrored from the backend ---------- */
const DEFAULT_FILTERS=[{type:'key',w:100},{type:'bpm',w:100},{type:'energy',w:70}];
let S={trackRating:{},notes:[],tags:[],assign:[],trans:{},graphs:[],cur:null,filters:[],crates:[],harm:{grid:16,mode:'normal'},presets:[],edit:{},auto:null};
let FOLDERS=[],STATUS={},REV=-1;
const onKey=tg=>tg.track?'t:'+tg.track:'x:'+tg.from+'>'+tg.to;
const targetOf=on=>on.startsWith('t:')?{track:on.slice(2)}:(([a,b])=>({from:a,to:b}))(on.slice(2).split('>'));
function loadTracks(st,initial){
  TRACKS=st.tracks.map(t=>({...t,keyReal:true}));T=Object.fromEntries(TRACKS.map(t=>[t.id,t]));
  ORIG=Object.fromEntries(TRACKS.map(t=>[t.id,{cam:t.cam,key:t.key,keyReal:true,bpm:t.bpm,energy:t.energy}]));
  /* your corrections and ratings only change here, so after start-up the UI's copy is the current one */
  if(initial){S.edit={};TRACKS.forEach(t=>{if(t.edit){const e={};if(t.edit.camelot)e.cam=t.edit.camelot;if(t.edit.bpm!=null)e.bpm=t.edit.bpm;if(t.edit.energy!=null)e.energy=t.edit.energy;S.edit[t.id]=e}});
    S.trackRating=Object.fromEntries(TRACKS.filter(t=>t.rating).map(t=>[t.id,t.rating]))}
  FOLDERS=st.folders;STATUS=st.status;applyEdits();
}
function loadState(st,initial){
  loadTracks(st,initial);
  S.tags=st.tags.map(t=>({id:t.id,name:t.name||'',...parseSym(t.symbol)}));
  S.assign=st.assignments.map(a=>({tag:a.tag,on:onKey(a.target),rating:a.rating,at:a.updated_at}));
  S.trans=Object.fromEntries(st.transitions.filter(x=>x.rating).map(x=>[x.from+'>'+x.to,{rating:x.rating,at:x.updated_at}]));
  S.notes=st.notes.map(n=>({id:n.id,on:onKey(n.target),text:n.text,at:n.created_at}));
  S.crates=st.crates;S.presets=st.presets.map(p=>({id:p.id,name:p.name,filters:p.settings.filters||[]}));
  const gs=st.graphs.map(g=>({id:g.id,name:g.name,kind:g.kind,meta:g.meta,nodes:g.nodes,links:g.links,at:g.created_at}));
  S.graphs=gs.filter(g=>g.kind!=='autosave');
  const a=gs.filter(g=>g.kind==='autosave').pop();
  S.auto=a?{...a,dbid:a.id,id:'AUTO',name:'Last set',from:a.meta?.from||'a set',at:a.meta?.at||a.at}:null;
  S.filters=(st.settings.filters||DEFAULT_FILTERS).map(f=>({...f,id:nid('f')}));
  S.harm=st.settings.harm||{grid:16,mode:'normal'};
  if(!S.cur||(S.cur!=='FREE'&&S.cur!=='AUTO'&&!S.graphs.some(g=>g.id===S.cur)))S.cur=S.graphs[0]?.id||null;
  REV=st.rev;
}
function applyEdits(){TRACKS.forEach(t=>{Object.assign(t,ORIG[t.id]);const e=S.edit[t.id];if(e){Object.assign(t,e);if(e.cam){t.key=CAMK[e.cam];t.keyReal=true}}})}
const isMissing=id=>!!T[id]?.missing;
const ready=t=>!!t&&t.cam!=null&&t.bpm!=null&&t.energy!=null;   /* real: analysed (or corrected by you) */
/* v2: "?" next to the BPM when the beat grid and the energy model disagree on the tempo (not after you corrected it) */
const bpmQ=t=>{if(!t||t.bpm_energy==null||(S.edit[t.id]&&S.edit[t.id].bpm!=null))return '';const a=t.bpm,b=t.bpm_energy;return Math.abs(a-b)/a>0.03?`<span class="bq" title="Two tempo readings disagree: beat grid ${a}, energy ${b}. Check it, and correct it if needed.">?</span>`:''};
const save=()=>{};   /* real: every change is sent to the backend where it happens (api.js) */
function toast(m){const t=$('#toast');t.textContent=m;t.style.display='block';clearTimeout(toast.h);toast.h=setTimeout(()=>t.style.display='none',3000)}
const tk=(a,b)=>a+'>'+b;
const transOf=(a,b)=>S.trans[tk(a,b)];
function setTransRating(a,b,r){const k=tk(a,b);S.trans[k]=S.trans[k]||{rating:null};S.trans[k].rating=r;S.trans[k].at=now();API.call('set_transition_rating',{a,b,rating:r})}
const notesOn=on=>S.notes.filter(n=>n.on===on);
const tagsOn=on=>S.assign.filter(x=>x.on===on);
const tagById=id=>S.tags.find(t=>t.id===id);
const tagLabel=DJGScoring.tagLabel;
const SHAPES={"circle": "<circle cx=\"12\" cy=\"12\" r=\"8.5\"/>", "square": "<rect x=\"4\" y=\"4\" width=\"16\" height=\"16\" rx=\"2.5\"/>", "triangle": "<polygon points=\"12,3.5 21,19.5 3,19.5\"/>", "diamond": "<polygon points=\"12,2.5 21.5,12 12,21.5 2.5,12\"/>", "pentagon": "<polygon points=\"12.0,3.1 21.0,9.7 17.6,20.3 6.4,20.3 3.0,9.7\"/>", "hexagon": "<polygon points=\"12.0,2.5 20.2,7.3 20.2,16.8 12.0,21.5 3.8,16.8 3.8,7.2\"/>", "heart": "<path d=\"M12 20.5s-8-4.9-8-10.6A4.4 4.4 0 0 1 12 7.3a4.4 4.4 0 0 1 8 2.6c0 5.7-8 10.6-8 10.6z\"/>", "ring": "<circle cx=\"12\" cy=\"12\" r=\"7\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"3.4\"/>", "half": "<path d=\"M12 3.5a8.5 8.5 0 0 0 0 17z\"/><circle cx=\"12\" cy=\"12\" r=\"7.3\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.4\"/>", "drop": "<path d=\"M12 2.8c3.6 4.6 6.6 8 6.6 11.4a6.6 6.6 0 0 1-13.2 0C5.4 10.8 8.4 7.4 12 2.8z\"/>", "bolt": "<polygon points=\"13.5,2 4.5,13.5 11,13.5 10,22 19.5,10 13,10\"/>", "plus": "<path d=\"M9.5 3.5h5v6h6v5h-6v6h-5v-6h-6v-5h6z\"/>", "cross": "<path d=\"M12 8.8 16.6 4.2l3.2 3.2L15.2 12l4.6 4.6-3.2 3.2L12 15.2l-4.6 4.6-3.2-3.2L8.8 12 4.2 7.4l3.2-3.2z\"/>", "moon": "<path d=\"M19.5 14.6A8 8 0 1 1 9.4 4.5a6.4 6.4 0 0 0 10.1 10.1z\"/>"};
const TCOL={"red": "oklch(.66 .17 25)", "orange": "oklch(.74 .15 55)", "yellow": "oklch(.84 .14 95)", "lime": "oklch(.80 .16 130)", "green": "oklch(.72 .15 150)", "teal": "oklch(.74 .11 190)", "blue": "oklch(.70 .13 250)", "indigo": "oklch(.64 .15 280)", "purple": "oklch(.66 .16 310)", "pink": "oklch(.72 .15 350)", "grey": "oklch(.72 0 0)"};
/* v2: a tag is a shape in a colour (stored as "shape:colour" in the tag's symbol), with or without a name */
const tagSym=t=>t&&t.shape?`<svg class="tsym" viewBox="0 0 24 24" width="13" height="13" fill="currentColor" style="color:${TCOL[t.color]||TCOL.grey}" aria-hidden="true">${SHAPES[t.shape]||''}</svg>`:(t&&t.sym?`<span class="tsym">${esc(t.sym)}</span>`:'');
const tagHTML=t=>`${tagSym(t)}${t.name?esc(t.name):''}`;
const parseSym=s=>{const m=/^([a-z]+):([a-z]+)$/.exec(s||'');return m&&SHAPES[m[1]]?{shape:m[1],color:m[2],sym:''}:{shape:null,color:null,sym:s||''}};
/* real: graphs are saved as they change (a short pause groups quick edits) */
const gTimers={};
function saveGraph(g){if(!g||g.id==='FREE')return;const auto=g.id==='AUTO',id=auto?g.dbid:g.id;if(!id)return;clearTimeout(gTimers[id]);
  gTimers[id]=setTimeout(()=>API.call('sync_graph',{id,name:auto?'Last set':g.name,kind:auto?'autosave':'graph',meta:auto?{from:g.from,at:g.at}:null,nodes:g.nodes,links:g.links}).then(r=>{if(r&&r.refused&&r.refused.length)toast('Refused: a track would be played twice on one route.')}),250)}
let fTimer=0;const saveFilters=()=>{clearTimeout(fTimer);fTimer=setTimeout(()=>API.call('set_setting',{key:'filters',value:S.filters.map(({type,tag,w})=>({type,tag,w}))}),300)};
const saveHarm=()=>API.call('set_setting',{key:'harm',value:S.harm});

/* ---------- UI state ---------- */
const U={layout:'B',zoom:{ws:1,play:1},lens:true,center:null,dim:{},coll:{type:'all'},fold:{},tab:'lib',libSel:null,sort:{k:'artist',dir:1},q:'',tagF:null,open:null,armed:null,ws:{sel:null,link:null,req:null},fOpen:false,libQ:'',playLayer:'trans'};
const P={route:[],pick:null,pos:0,playing:true,gid:null,free:false,fg:null,hist:[],bfix:null};U.nxQ='';
const G=()=>S.cur==='FREE'?P.fg:S.cur==='AUTO'?S.auto:S.graphs.find(g=>g.id===S.cur);

/* ---------- shared bits ---------- */
const plus=(act,label,extra='')=>`<button class="add" data-act="${act}" ${extra} aria-label="${esc(label)}" title="${esc(label)}">${ICON.plus}</button>`;
const minus=(act,label,extra='')=>{const id=act+'|'+extra;const on=U.armed===id;return `<button class="del ${on?'armed':''}" data-act="${act}" data-arm="${esc(id)}" ${extra} aria-label="${esc(label)}" title="${esc(label)}">${on?'Remove?':ICON.minus}</button>`};
function starsHTML(val,attr){let h='<span class="stars">';for(let i=1;i<=5;i++)h+=`<button ${attr} data-r="${i}" class="${val>=i?'on':''}" aria-label="${i} of 5">★</button>`;return h+'</span>'}
function dotsHTML(val,attr){let h='<span class="dots">';for(let i=1;i<=5;i++)h+=`<button ${attr} data-r="${i}" class="${val===i?'on':''}">${i}</button>`;return h+'</span>'}
function curveSVG(t){if(!t.curve||!t.curve.length)return `<div class="small mute">${t.failed?'Analysis failed: '+esc(t.failed):'No energy curve yet: the track is waiting to be analysed.'}</div>`;const w=300,h=50,n=t.curve.length;const p=t.curve.map((v,i)=>`${(i/(n-1)*w).toFixed(1)},${(h-v/10*h).toFixed(1)}`).join(' ');
  return `<svg class="curve" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><polyline points="0,${h} ${p} ${w},${h}" fill="#9a9a9a33" stroke="#9a9a9a" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`}
const durOf=t=>t.dur||300;
const curveOf=t=>t.curve||[];
/* real: bars and phrases come from the analysis (the beat grid and the 'auto' phrase boundaries), loaded per track when needed */
const DET={},detWait={};
/* v2 (memory): keep the analysis detail of at most 40 tracks; drop the oldest that nothing on screen needs */
function trimDet(){const ks=Object.keys(DET);if(ks.length<=40)return;const keep=new Set([...(P.route||[]).slice(-2).map(r=>r.t),P.pick&&P.pick.t,U.libSel].filter(Boolean));
  for(const k of ks){if(Object.keys(DET).length<=40)break;if(!keep.has(k))delete DET[k]}}
function det(t){if(!t)return null;const d=DET[t.id];if(d)return d;if(!detWait[t.id]&&ready(t)&&!isMissing(t.id)){detWait[t.id]=1;API.detail(t.id).then(x=>{if(x){x.tuning=t.tuning;x.tconf=t.tconf;DET[t.id]=x;trimDet();render()}}).catch(()=>{}).finally(()=>{setTimeout(()=>delete detWait[t.id],5000)})}return null}
const barsOf=t=>{const d=det(t);return d?d.bars.length:durOf(t)*(t.bpm||120)/240};
/* phrase changes: start bars of the detected phrases (not the 16-bar splits inside them), after the first */
function phrases(t){const d=det(t);if(!d)return [];return (d.phrases.auto||[]).filter(p=>!p.sub&&p.b0>0).map(p=>p.b0)}
const barTime=(t,b)=>{const d=det(t);return d&&d.bars[b]!=null?d.bars[b]:b*240/(t.bpm||120)};
const phz=t=>phrases(t).map(b=>`<i class="phz" style="left:${barTime(t,b)/durOf(t)*100}%" title="Phrase change, bar ${b+1}"></i>`).join('');
/* v2: RGB waveform: each column coloured by its mix of lows (red), mids (green) and highs (blue), as in Serato and Rekordbox's RGB view.
   Mock values here; the app would store low, mid and high levels from the analysis it already runs. */
/* v2: layered waveform, mirrored around a centre line: red lows at the back, green mids, blue highs in front, each at
   its own height. Small waveforms use the 120-column overview in the summary; the zoomed one reads the full-resolution
   bands (43 a second) from the track's detail. */
const pc=x=>Math.round(Math.max(0,Math.min(1,x))*100);
const wcol=([l,m,hi])=>`<span><b class="lo" style="height:${pc(l)}%"></b><b class="mi" style="height:${pc(m*.8)}%"></b><b class="hi" style="height:${pc(hi*.55)}%"></b></span>`;
/* n: fewer columns for narrow panels (120 one-pixel gaps would not fit), each the mean of its group */
const shrink=(c,n)=>{if(!n||c.length<=n)return c;const g=c.length/n;return Array.from({length:n},(_,k)=>{const a=Math.floor(k*g),z=Math.max(a+1,Math.floor((k+1)*g));const s=[0,0,0];for(let i=a;i<z;i++)for(let j=0;j<3;j++)s[j]+=c[i][j];return s.map(v=>v/(z-a))})};
function ebars(t,ph,h,seek,n){const b=t.bands;const cols=shrink(b?b.map(x=>[x[0]/255,x[1]/255,x[2]/255]):curveOf(t).map(v=>[v/10,0,0]),n);
  return `<div class="eb wf" style="height:${h}px" ${seek?'data-seek="1"':''}>${cols.map(wcol).join('')}${ph?`<i class="ph" style="left:${P.pos/durOf(t)*100}%"></i>`:''}${h>=20?phz(t):''}</div>`}
function wfOf(t){const d=det(t);if(!d||!d.waveform)return null;if(!d._wf){const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));d._wf={rate:d.waveform.rate,lo:dec(d.waveform.lo),mi:dec(d.waveform.mi),hi:dec(d.waveform.hi)}}return d._wf}
/* the section of the chosen grid size (4/8/16/32 bars) that the cursor is in, as [start s, end s] */
function zoomRange(t){const ps=secs(t);const i=secAt(t,P.pos);if(ps&&i>=0)return [ps[i].t0,ps[i].t1];const L=S.harm.grid*240/(t.bpm||120);const a=Math.floor(P.pos/L)*L;return [a,Math.min(durOf(t),a+L)]}
function zbars(t,h){const [a,b]=zoomRange(t);const w=wfOf(t);const N=160;let cols;
  if(w){cols=[];for(let k=0;k<N;k++){const i0=Math.floor((a+(b-a)*k/N)*w.rate),i1=Math.max(i0+1,Math.floor((a+(b-a)*(k+1)/N)*w.rate));let l=0,m=0,hh=0,c=0;for(let i=i0;i<i1&&i<w.lo.length;i++){l+=w.lo[i];m+=w.mi[i];hh+=w.hi[i];c++}c=(c||1)*255;cols.push([l/c,m/c,hh/c])}}
  else cols=[];
  const marks=phrases(t).map(bb=>barTime(t,bb)).filter(x=>x>a&&x<b).map(x=>`<i class="phz" style="left:${(x-a)/(b-a)*100}%"></i>`).join('');
  const bl=[];const d=det(t);if(d)d.bars.forEach(x=>{if(x>a&&x<b)bl.push(`<i class="zbl" style="left:${(x-a)/(b-a)*100}%"></i>`)});
  return `<div class="eb wf zm" style="height:${h}px" data-seek="z">${cols.map(wcol).join('')}${bl.join('')}${marks}<i class="ph phz-z" style="left:${(P.pos-a)/(b-a)*100}%"></i></div>`}
const npWave=(t,h)=>U.npZoom?zbars(t,h):ebars(t,1,h,1);
const zoomBtn=()=>`<button class="npb ${U.npZoom?'on':''}" data-act="npzoom" aria-label="${U.npZoom?'Show whole track':'Zoom to this section'}" title="${U.npZoom?'Show whole track':'Zoom to this '+S.harm.grid+'-bar section'}">${U.npZoom?ICON.zoomOut:ICON.zoomIn}</button>`;

/* ---------- graph logic (graph.js) ---------- */
const {nodeById,preds,succs,linked,reach,tracksOf,NW,NH,GAP,layoutRaw,geo,routePath}=DJGGraph;
const linkOK=(g,x,y)=>{const r=DJGGraph.linkOK(g,x,y);return r===true?true:(T[r]||{title:'a track'})};
function addLink(g,x,y){if(linked(g,x,y))return true;const ok=linkOK(g,x,y);if(ok!==true){toast(`Refused: "${ok.title}" would be played twice on one route.`);return false}g.links.push([x,y]);return true}

/* zoom: buttons, ctrl/cmd + wheel, fit */
const zoomCtl=k=>`<span class="zoomc"><input type="range" class="sl" data-zoom="${k}" min="30" max="160" step="5" value="${Math.round(U.zoom[k]*100)}" aria-label="Zoom"><button class="ghost zv" data-act="zoom" data-k="${k}" data-d="0" title="Back to 100%">${Math.round(U.zoom[k]*100)}%</button><button class="ghost" data-act="zfit" data-k="${k}">Fit</button></span>`;
const clampZ=z=>Math.max(.3,Math.min(1.6,Math.round(z*20)/20));
function centerOn(box,x,y,smooth){if(!box)return;box.scrollTo({left:Math.max(0,x-box.clientWidth/2),top:Math.max(0,y-box.clientHeight/2),behavior:smooth?'smooth':'auto'})}
function nodeInner(t,extra=''){return `<span class="stripe" style="background:${ecol(t.energy)}"></span><div class="t">${extra}${esc(t.title)}</div><div class="a">${esc(t.artist)}</div><div class="m">${ready(t)?`<span>${t.cam}</span><span>${t.bpm}${bpmQ(t)}</span><span>E ${t.energy.toFixed(1)}</span>`:'<span>not analysed yet</span>'}${S.trackRating[t.id]?`<span style="color:var(--star)">★${S.trackRating[t.id]}</span>`:''}</div>`}

/* ---------- suggestions ---------- */
/* real: the scoring is the mockup's, moved to scoring.js so it is unit-tested */
const {camRaw,camStrict,bpmScore}=DJGScoring;const camScore=camRaw;
const SCORER=DJGScoring.makeScorer({trackRating:id=>S.trackRating[id],transRating:(a,b)=>transOf(a,b)?.rating,
  tagOn:(tid,tag)=>tagsOn('t:'+tid).find(a=>a.tag===tag),tagById});
const FT=SCORER.FT;
const activeF=()=>SCORER.activeF(S.filters);
function filterOptions(){const have=new Set(S.filters.map(f=>f.type==='tag'?'tag:'+f.tag:f.type));
  return [['key','Key match'],['keys','Key match, strict'],['bpm','BPM match'],['energy','Energy'],['trating','My track rating'],['arating','My A→B rating'],...S.tags.map(t=>['tag:'+t.id,'Tag '+tagLabel(t)])].filter(([v])=>!have.has(v))}
const score=(x,c)=>SCORER.score(S.filters,x,c);
const fsig=DJGScoring.fsig;
const presetMatch=()=>(S.presets.find(x=>fsig(x.filters)===fsig(S.filters))||{}).id||'';
function filtersBlock(){
  return `<div class="lh lhb" style="top:0" data-act="ftog"><span>Filters</span><button class="ghost small" data-act="ftog" aria-expanded="${U.fOpen}">${U.fOpen?'Hide ▾':`Show (${S.filters.length}) ▸`}</button></div>`+
  (U.fOpen?`<div class="fbox"><div class="presets"><span class="small mute">Preset</span><select id="preSel" aria-label="Filter preset"><option value="">${presetMatch()?'':'Unsaved changes'}</option>${S.presets.map(x=>`<option value="${x.id}" ${presetMatch()===x.id?'selected':''}>${esc(x.name)}</option>`).join('')}</select>${plus('open','Save these filters as a preset','data-what="preset"')}${presetMatch()?minus('predel','Delete preset',`data-id="${presetMatch()}"`):''}</div>
    ${U.open==='preset'?`<div class="form"><input id="preName" placeholder="Preset name"><div class="row"><button class="pri" data-act="presave">Save</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${S.filters.map(f=>`<div class="wt"><span>${esc(FT[f.type].label(f))}</span><input type="range" min="0" max="100" step="${FT[f.type].st?20:1}" value="${f.w}" data-w="${f.id}" aria-label="${esc(FT[f.type].label(f))} target"><output>${f.w?FT[f.type].out(f):'off'}</output>${minus('fdel','Remove filter',`data-id="${f.id}"`)}</div>`).join('')}
    ${U.open==='filter'?`<div class="form"><select id="fSel"><option value="">Choose a filter</option>${filterOptions().map(([v,l])=>`<option value="${v}">${esc(l)}</option>`).join('')}</select><div class="row"><button class="pri" data-act="fsave">Add</button><button class="ghost" data-act="close">Cancel</button></div></div>`:`<div class="addrow">${plus('open','Add a filter','data-what="filter"')}</div>`}
    </div>`:'');
}
function rowHTML({n,t},x,kind,info,on,act,bi){
  const {fs,parts,score:sc}=score(x,t);const a=x.before[0];const tr=a?transOf(a.id,t.id):null;const nt=a?notesOn('x:'+tk(a.id,t.id)):[];const show=fs.length?fs:[{type:'key'},{type:'bpm'},{type:'energy'}];const miss=isMissing(t.id);if(miss){info='⚠ file missing, relink it in Library';act='missing'}
  return `<div class="nr ${kind} ${on?'on':''} ${miss?'miss':''}" ${bi!=null?`style="--bc:${BC[bi%BC.length]}"`:''} data-act="${act}" data-pn="${n||''}" data-pt="${t.id}" role="button" tabindex="0">
    <div><div class="t">${bi!=null?`<span class="bn">${bi+1}</span>`:''}${esc(t.title)}</div><div class="a">${esc(t.artist)}</div></div>
    <div class="fc-row">${show.map((f,i)=>`<span class="fc"><span>${esc(FT[f.type].val(t,x,f))}</span>${fs.length&&parts[i]!=null?`<i><b style="width:${parts[i]*100}%;background:${scol(parts[i])}"></b></i>`:''}</span>`).join('')}</div>
    <div class="sc" style="color:${sc==null?'var(--mute)':scol(sc)}">${sc==null?'':Math.round(sc*100)}</div>
    <button class="pv" data-act="preview" data-id="${t.id}" aria-label="Preview">${ICON.play}</button>
    ${tr?.rating||nt.length||info?`<div class="ex">${tr?.rating?`<span class="lkb" style="--c:${rcol(tr.rating)}">A→B ★${tr.rating}</span>`:''}${nt.length?`<span title="${esc(nt.map(z=>z.text).join('\n'))}">✎ ${esc(nt[0].text.slice(0,60))}${nt[0].text.length>60?'…':''}</span>`:''}${info?`<span class="mute">${info}</span>`:''}</div>`:''}
  </div>`;
}

/* ---------- collections: folders on disk (mock), your crates, your tags ---------- */
/* real: folders are the ones you added, shown from their own name down; a track's folders are where its files are */
function relDir(p){const dir=p.slice(0,p.lastIndexOf('/'));const r=FOLDERS.map(f=>f.path.replace(/\/$/,'')).filter(r=>p.startsWith(r+'/')).sort((a,b)=>b.length-a.length)[0];
  if(!r)return 'Elsewhere/'+dir.split('/').pop();return r.split('/').pop()+dir.slice(r.length)}
const pathsOf=id=>{const t=T[id];if(!t)return [];const fs=t.present&&t.present.length?t.present:t.files;return [...new Set(fs.map(relDir))]};
function folderTree(){const root={};TRACKS.forEach(t=>pathsOf(t.id).forEach(pp=>{let n=root;pp.split('/').forEach(p=>{n[p]=n[p]||{};n=n[p]})}));return root}
const inFolder=(t,f)=>pathsOf(t.id).some(pp=>pp===f||pp.startsWith(f+'/'));
function collMatch(t){const c=U.coll;if(c.type==='missing')return isMissing(t.id);if(c.type==='folder')return inFolder(t,c.id);if(c.type==='crate')return (S.crates.find(x=>x.id===c.id)?.tracks||[]).includes(t.id);if(c.type==='tag')return tagsOn('t:'+t.id).some(a=>a.tag===c.id);return true}
const collName=()=>{const c=U.coll;return c.type==='missing'?'Missing files':c.type==='folder'?c.id:c.type==='crate'?S.crates.find(x=>x.id===c.id)?.name:c.type==='tag'?tagLabel(tagById(c.id)||{}):'All tracks'};
const isColl=(type,id)=>U.coll.type===type&&(U.coll.id||'')===(id||'');
function foldersHTML(){const tree=folderTree();const walk=(node,path,depth)=>Object.keys(node).sort().map(k=>{const p=path?path+'/'+k:k;const kids=Object.keys(node[k]).length;const open=U.fold[p];
  const cnt=TRACKS.filter(t=>inFolder(t,p)).length;
  return `<div class="li ${isColl('folder',p)?'on':''}" data-act="coll" data-type="folder" data-id="${esc(p)}" style="padding-left:${6+depth*14}px">${kids?`<button class="tw" data-act="fold" data-id="${esc(p)}" aria-label="Expand">${open?'▾':'▸'}</button>`:'<span class="tw"></span>'}<span class="nm">${esc(k)}</span><span class="ct">${cnt}</span></div>${kids&&open?walk(node[k],p,depth+1):''}`}).join('');
  return walk(tree,'',0)}
function libCollHTML(){
  const hdr=(t,act,what,label)=>`<div class="sh"><span>${t}</span><span class="sp"></span>${act?plus(act,label,what?`data-what="${what}"`:''):''}</div>`;
  return `<div class="li ${isColl('all')?'on':''}" data-act="coll" data-type="all" data-id=""><span class="tw"></span><span class="nm">All tracks</span><span class="ct">${TRACKS.length}</span></div>${TRACKS.some(t=>isMissing(t.id))?`<div class="li ${isColl('missing')?'on':''}" data-act="coll" data-type="missing" data-id=""><span class="tw"></span><span class="nm">⚠ Missing files</span><span class="ct">${TRACKS.filter(t=>isMissing(t.id)).length}</span></div>`:''}
  ${hdr('Folders','addfolder','','Add a music folder')}${foldersHTML()||'<div class="small mute">Add the folder your music is in with +. It is scanned and analysed in the background.</div>'}
  ${hdr('Playlists','open','crate','New playlist')}${U.open==='crate'?`<div class="form"><input id="crNew" placeholder="Playlist name"><div class="row"><button class="pri" data-act="cratesave">Create</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${S.crates.map(c=>`<div class="li ${isColl('crate',c.id)?'on':''}" data-act="coll" data-type="crate" data-id="${c.id}"><span class="tw"></span><span class="nm">${esc(c.name)}</span><span class="ct">${c.tracks.length}</span>${minus('cratedel','Delete playlist',`data-id="${c.id}"`)}</div>`).join('')}
  ${hdr('Tags','open','tag','New tag')}${U.open==='tag'?`<div class="form"><div class="tpick">${Object.keys(SHAPES).map(k=>`<button class="ghost ${U.ntS===k?'on':''}" data-act="tshape" data-v="${k}" aria-label="${k}" title="${k}">${tagSym({shape:k,color:U.ntC||'grey'})}</button>`).join('')}</div><div class="cpick">${Object.keys(TCOL).map(k=>`<button class="${(U.ntC||'grey')===k?'on':''}" data-act="tcol" data-v="${k}" style="--c:${TCOL[k]}" aria-label="${k}" title="${k}"></button>`).join('')}</div><input id="ntName" placeholder="Name (optional)" value="${esc(U.ntN||'')}"><div class="row"><button class="pri" data-act="tagsave">Create</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${S.tags.map(t=>`<div class="li ${isColl('tag',t.id)?'on':''}" data-act="coll" data-type="tag" data-id="${t.id}"><span class="tw"></span><span class="nm">${tagHTML(t)}</span><span class="ct">${S.assign.filter(a=>a.tag===t.id).length}</span>${minus('tagdel','Delete tag',`data-id="${t.id}"`)}</div>`).join('')}`;
}
function graphsHTML(){
  return `${U.open==='graph'?`<div class="form"><input id="gNew" placeholder="Graph name"><div class="row"><button class="pri" data-act="gsave">Create</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}`+
  (S.auto?`<div class="li auto ${U.tab==='ws'&&S.cur==='AUTO'?'on':''}" data-act="gsel" data-id="AUTO"><span class="tw"></span><span class="nm">Last set</span><span class="ct">autosaved</span>${minus('gdel','Delete autosaved set','data-id="AUTO"')}</div>`:'')+(S.graphs.map(x=>{const pl=!P.free&&P.gid===x.id;return `<div class="li ${U.tab==='ws'&&x.id===S.cur?'on':''}" data-act="gsel" data-id="${x.id}"><span class="tw"></span><span class="nm">${esc(x.name||'Untitled')}</span>${pl?'<span class="playing">▶ playing</span>':`<span class="ct">${x.nodes.length}</span>`}${minus('gdel','Delete graph',`data-id="${x.id}"`)}</div>`}).join('')||'<div class="small mute">No graphs yet.</div>');
}
function playHTML(){return `${RES?`<div class="resume"><b>A set was still running when the app closed</b><span class="mute">${RES.P.free?'Free play':esc(S.graphs.find(g=>g.id===RES.P.gid)?.name||'Graph')} · ${RES.P.route.length} track${RES.P.route.length===1?'':'s'} · last: ${esc(T[RES.P.route[RES.P.route.length-1].t].title)} at ${fmt(RES.P.pos)}</span><div class="row"><button class="pri" data-act="resume">Resume set</button><button class="ghost" data-act="resend">End it</button></div></div>`:''}<div class="psec"><button class="playb big" data-act="free">▶ Free play</button></div>`}
/* ---------- your layer: a section inside the selected item's own panel ---------- */
function layerHTML(t){
  const on=t.kind==='t'?'t:'+t.id:'x:'+tk(t.a,t.b);const r=t.kind==='t'?S.trackRating[t.id]:transOf(t.a,t.b)?.rating;
  const opts=S.tags.filter(x=>!tagsOn(on).some(a=>a.tag===x.id));
  const hdr=(tx,what,label)=>`<div class="sh"><span>${tx}</span><span class="sp"></span>${plus('open',label,`data-what="${what}"`)}</div>`;
  let h=`<div class="sec"><div class="sh"><span>${t.kind==='t'?'Your rating':'Your rating of A→B'}</span></div>${starsHTML(r||0,`data-act="rate" data-on="${on}"`)}${t.kind==='x'?'<div class="small mute">This direction only</div>':''}</div>
    <div class="sec">${hdr('Tags','ltag','Add a tag')}${U.open==='ltag'?`<div class="form"><select id="ltSel"><option value="">Choose a tag</option>${opts.map(x=>`<option value="${x.id}">${esc(tagLabel(x))}</option>`).join('')}</select><div class="row"><button class="pri" data-act="ltagsave" data-on="${on}">Add</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${tagsOn(on).map(a=>{const tg=tagById(a.tag);if(!tg)return'';return `<div class="tagline"><span class="chip">${tagHTML(tg)}</span>${dotsHTML(a.rating,`data-act="ltagr" data-on="${on}" data-tag="${a.tag}"`)}<span class="sp"></span>${minus('ltagdel','Remove tag',`data-on="${on}" data-tag="${a.tag}"`)}</div>`}).join('')||(U.open==='ltag'?'':'<div class="small mute">None</div>')}</div>
    <div class="sec">${hdr('Notes','note','Add a note')}${U.open==='note'?`<div class="form"><textarea id="noteTx" placeholder="Write a note"></textarea><div class="row"><button class="pri" data-act="notesave" data-on="${on}">Save</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${notesOn(on).map(n=>`<div class="note"><span class="tx">${esc(n.text)}<span class="when"> · ${fmtT(n.at)}</span></span>${minus('notedel','Remove note',`data-id="${n.id}"`)}</div>`).join('')||(U.open==='note'?'':'<div class="small mute">None</div>')}</div>`;
  if(t.kind==='t'){const cs=S.crates.filter(c=>c.tracks.includes(t.id));const co=S.crates.filter(c=>!c.tracks.includes(t.id));
    h+=`<div class="sec">${hdr('Playlists','tocrate','Add to a playlist')}${U.open==='tocrate'?`<div class="form"><select id="crSel"><option value="">Choose a playlist</option>${co.map(c=>`<option value="${c.id}">${esc(c.name)}</option>`).join('')}</select><div class="row"><button class="pri" data-act="tocrate" data-t="${t.id}">Add</button><button class="ghost" data-act="close">Cancel</button></div></div>`:''}${cs.map(c=>`<div class="tagline"><span class="chip">${esc(c.name)}</span><span class="sp"></span>${minus('uncrate','Remove from playlist',`data-id="${c.id}" data-t="${t.id}"`)}</div>`).join('')||(U.open==='tocrate'?'':'<div class="small mute">None</div>')}</div>`}
  return h;
}
function trackHead(t,big){const e=S.edit[t.id]||{},o=ORIG[t.id];const ed=(k,v)=>e[k]!=null?` <span class="flag2">edited · analysed ${v}</span>`:'';const ps=pathsOf(t.id);
  return `<div class="row" style="justify-content:space-between;align-items:start"><div style="min-width:0"><div style="font-size:${big?18:16}px;font-weight:700">${esc(t.title)}</div><div class="mute">${esc(t.artist)}</div></div><button data-act="preview" data-id="${t.id}">▶ Preview</button></div>
  ${isMissing(t.id)?`<div class="warnbox"><span><b>File not found</b> at ${esc(t.files[0]||'')}. Your tags, ratings, notes and analysis are kept, and the track is skipped in suggestions until you relink it.</span><button data-act="relink" data-id="${t.id}">Relink file…</button></div>`:''}
  <div class="kv" style="margin:8px 0">${ready(t)?`<span>Key</span><span>${t.cam} · ${t.key}${ed('cam',o.cam)}</span><span>BPM</span><span>${t.bpm}${bpmQ(t)}${ed('bpm',o.bpm)}</span><span>Energy</span><span>${t.energy.toFixed(1)} / 10${ed('energy',o.energy!=null?o.energy.toFixed(1):'–')}</span>`:`<span>Analysis</span><span>${t.failed?'failed: '+esc(t.failed):'waiting'}</span>`}<span>${t.files.length>1?'Files':'File'}</span><span>${t.files.map(esc).join('<br>')}${t.files.length>1?`<br><span class="small mute">Same song in ${ps.length>1?'two folders':'two files'}, counted as one track.</span>`:''}</span></div>
  ${U.open==='edit'?`<div class="form"><div class="row"><label class="small mute">Key <select id="edCam">${Object.keys(CAMK).sort((a,b)=>parseInt(a)-parseInt(b)||a.localeCompare(b)).map(k=>`<option ${k===t.cam?'selected':''}>${k}</option>`).join('')}</select></label><label class="small mute">BPM <input id="edBpm" type="number" step="0.1" value="${t.bpm??''}" style="width:80px"></label><label class="small mute">Energy <input id="edEn" type="number" step="0.1" min="0" max="10" value="${t.energy!=null?t.energy.toFixed(1):''}" style="width:70px"></label></div><div class="row"><button class="pri" data-act="editsave" data-id="${t.id}">Save</button>${Object.keys(e).length?`<button class="ghost" data-act="editreset" data-id="${t.id}">Back to analysed values</button>`:''}<button class="ghost" data-act="close">Cancel</button></div></div>`:`<button class="ghost small" data-act="open" data-what="edit" style="margin-bottom:6px">Correct key, BPM or energy</button>`}`}

/* ---------- Library ---------- */
const COLS=[['rating','★'],['artist','Artist'],['title','Title'],['cam','Key'],['bpm','BPM'],['energy','Energy'],['tags','Tags']];
function libCentreHead(){return `${L()==='C'?`<select id="collPick" aria-label="Collection" style="max-width:220px">${collOptions()}</select>`:`<b style="color:var(--ink)">${esc(collName())}</b>`}<input id="q" type="search" placeholder="Search tracks or tags" value="${esc(U.q)}" style="flex:1;max-width:360px"><span class="sp"></span><span>${TRACKS.length} tracks</span>`}
function collOptions(){const o=[['all:','All tracks']];const tree=[];const walk=(node,path,d)=>Object.keys(node).sort().forEach(k=>{const p=path?path+'/'+k:k;o.push(['folder:'+p,'\u00a0\u00a0'.repeat(d)+'📁 '+k]);walk(node[k],p,d+1)});walk(folderTree(),'',0);
  S.crates.forEach(c=>o.push(['crate:'+c.id,'Playlist: '+c.name]));S.tags.forEach(t=>o.push(['tag:'+t.id,'Tag: '+tagLabel(t)]));const cur=U.coll.type+':'+(U.coll.id||'');
  return o.map(([v,l])=>`<option value="${esc(v)}" ${v===cur?'selected':''}>${esc(l)}</option>`).join('')}
function libTable(){
  const q=U.q.trim().toLowerCase();
  let rows=TRACKS.filter(t=>collMatch(t)&&(!q||(t.artist+' '+t.title+' '+(t.key||'')+' '+(t.cam||'')+' '+tagsOn('t:'+t.id).map(a=>tagLabel(tagById(a.tag)||{})).join(' ')).toLowerCase().includes(q)));
  const val=(t,k)=>k==='rating'?(S.trackRating[t.id]||0):k==='tags'?tagsOn('t:'+t.id).length:k==='cam'?(t.cam?parseInt(t.cam)*2+(t.cam.endsWith('B')?1:0):-1):(t[k]??-1);
  rows.sort((a,b)=>{const x=val(a,U.sort.k),y=val(b,U.sort.k);return (x>y?1:x<y?-1:0)*U.sort.dir});
  return `<div class="scr"><table><thead><tr>${COLS.map(([k,l])=>`<th data-act="sort" data-k="${k}" class="${['bpm','energy'].includes(k)?'num':''}">${l}${U.sort.k===k?(U.sort.dir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>${rows.map(t=>`<tr data-act="libsel" data-id="${t.id}" class="${t.id===U.libSel?'on':''} ${isMissing(t.id)?'miss':''}">
    <td style="color:var(--star)">${S.trackRating[t.id]?'★'.repeat(S.trackRating[t.id]):''}</td><td>${esc(t.artist)}</td><td>${esc(t.title)}${isMissing(t.id)?' <span class="flag">missing</span>':''}${t.files.length>1?` <span class="chip" title="Same song in ${t.files.length} files, counted as one track">${t.files.length} files</span>`:''}</td>${ready(t)?`<td>${t.cam}</td><td class="num">${t.bpm}${bpmQ(t)}</td><td class="num">${t.energy.toFixed(1)}</td>`:`<td colspan="3" class="mute">${t.failed?'analysis failed':'waiting for analysis'}</td>`}
    <td>${tagsOn('t:'+t.id).map(a=>{const g=tagById(a.tag);return g?`<span class="chip">${tagHTML(g)}</span>`:''}).join(' ')}${notesOn('t:'+t.id).length?' <span class="mute">✎</span>':''}</td></tr>`).join('')||`<tr><td colspan="7" class="mute">${FOLDERS.length?'No tracks here.':'No music yet. Add your music folder with + next to Folders on the left.'}</td></tr>`}</tbody></table></div>`;
}
function libRight(){const t=T[U.libSel];if(!t)return ['Selected track','<div class="pad mute">Select a track.</div>'];return ['Selected track',`<div class="pad">${trackHead(t,1)}${curveSVG(t)}<button class="playb ${U.sw==='pn'+t.id?'armd':''}" data-act="playnow" data-id="${t.id}">${U.sw==='pn'+t.id?'Press again to end the set and start free play':'▶ Free play, starting with this track'}</button>${layerHTML({kind:'t',id:t.id})}</div>`]}

/* ---------- Workspace ---------- */
function targetOK(g,id){const r=U.ws.req;if(!r)return false;
  if(r.type==='out'){if(r.xs.includes(id)||r.xs.every(x=>linked(g,x,id)))return false;return r.xs.every(x=>linked(g,x,id)||linkOK(g,x,id)===true)}
  if(r.type==='in'){if(id===r.y||linked(g,id,r.y))return false;return linkOK(g,id,r.y)===true}return false}
function linkTo(g,id){const r=U.ws.req;const pairs=r.type==='out'?r.xs.map(x=>[x,id]):[[id,r.y]];pairs.forEach(([x,y])=>addLink(g,x,y));
  toast('Linked '+pairs.map(([x,y])=>T[nodeById(g,x).track].title+' → '+T[nodeById(g,y).track].title).join(', '));U.ws.req=null;U.ws.sel=id;U.center={k:'ws',id,smooth:true};saveGraph(g)}
function wsCands(g,r){let before=[],after=[],ban=new Set();
  if(r.type==='out'){before=r.xs;ban=tracksOf(g,reach(g,r.xs,-1))}
  if(r.type==='in'){after=[r.y];ban=tracksOf(g,reach(g,[r.y],1))}
  if(r.type==='between'){before=[r.x];after=[r.y];ban=new Set([...tracksOf(g,reach(g,[r.x],-1)),...tracksOf(g,reach(g,[r.y],1))])}
  const x={before:before.map(i=>T[nodeById(g,i).track]),after:after.map(i=>T[nodeById(g,i).track])};
  const rows=TRACKS.filter(c=>ready(c)&&!ban.has(c.id)&&!isMissing(c.id)&&(r.type!=='start'||(c.artist+' '+c.title).toLowerCase().includes(U.libQ.toLowerCase()))).map(c=>({c,s:score(x,c).score}));
  rows.sort((a,b)=>a.s==null||!x.before.length&&!x.after.length||a.s===b.s?a.c.title.localeCompare(b.c.title):b.s-a.s);return {x,rows,banned:ban.size}}
function place(g,r,trackId){const n={id:nid('n'),track:trackId};g.nodes.push(n);
  if(r.type==='out')r.xs.forEach(x=>addLink(g,x,n.id));if(r.type==='in')addLink(g,n.id,r.y);
  if(r.type==='between'){g.links=g.links.filter(l=>!(l[0]===r.x&&l[1]===r.y));addLink(g,r.x,n.id);addLink(g,n.id,r.y)}
  U.ws.sel=n.id;U.ws.link=null;U.ws.req=null;U.center={k:'ws',id:n.id,smooth:true};saveGraph(g)}
function wsCentreHead(g){if(!g)return '';const here=playingHere();const free=g.id==='FREE';
  if(g.id==='AUTO')return `<b style="color:var(--ink)">Last set</b><span>autosaved ${fmtT(g.at)} · from ${esc(g.from)} · ${g.nodes.length} tracks</span><span class="sp"></span><button class="pri savebtn" data-act="keepauto">Keep as graph</button>`;
  const ea=U.armed==='endset';
  return `${free?'<b style="color:var(--ink)">Free play</b><span>not saved</span>':`<input id="gName" value="${esc(g.name)}" aria-label="Graph name" style="width:220px">`}
  <span class="sp"></span>${here?`<button class="${ea?'armd':'ghost'}" data-act="stop" data-arm="endset">${ea?'End set? Click again':'End set'}</button>${free&&g.nodes.length?'<button class="pri savebtn" data-act="savefree">Save as graph</button>':''}`:`<span>${g.nodes.length} tracks · ${g.links.length} links</span>`}`}
function drawCanvas(g){
  const cb=$('#zCb');const keep=$('#canvas');const sl=keep?keep.scrollLeft:0,st=keep?keep.scrollTop:0;const here=playingHere();
  cb.innerHTML=`${here?stripHTML()+`<div class="maph"><span>Route</span><span class="sp"></span><label class="row small" style="gap:4px;cursor:pointer"><input type="checkbox" data-act="lens" ${U.lens?'checked':''} style="min-height:0"> Focus lens</label>`+zoomCtl('ws')+'</div>':''}<div id="canvas"><div id="zw"><div id="nodes"></div></div></div><div id="pend"><span id="pendTxt"></span><button data-act="cancel">Cancel (Esc)</button></div>`;
  const box=$('#nodes'),zw=$('#zw');const free=g&&g.id==='FREE';
  if(!g){zw.innerHTML='<div class="emptyhint">No graph yet</div>';zw.style.width=zw.style.height='100%';return}
  if(!g.nodes.length){zw.innerHTML=`<div class="emptyhint">${free?'Pick a first track on the right.':'Empty graph. Pick a first track on the right.'}</div>`;zw.style.width=zw.style.height='100%';if(!free)U.ws.req={type:'start'};return}
  // play state
  const cur=here?pCur():null;let curN=cur?.n||null;const pkN=here&&P.pick?P.pick.n:null;
  const go=here?graphOpts(g):{ids:[]};const playedN=new Set(here?P.route.slice(0,-1).map(r=>r.n).filter(Boolean):[]);
  const ahead=!here?null:curN?reach(g,[curN],1):cur?new Set(go.ids.flatMap(i=>[...reach(g,[i],1)])):new Set(g.nodes.map(n=>n.id));
  const seq=here?P.route.map(r=>r.n):[];
  const bm=here?branchMap(g,go.ids):{};
  // tint each branch ahead until it rejoins another
  const own={};if(here)go.ids.forEach(o=>{const others=new Set();go.ids.filter(z=>z!==o).forEach(z=>reach(g,[z],1).forEach(v=>others.add(v)));reach(g,[o],1).forEach(v=>{if(!others.has(v))own[v]=o})});
  // free play: top suggestions branch off the current track (not part of the graph)
  let gv=g;if(here&&free&&curN){const gh=freeSugg(4).lib;const lp=P.pick&&!P.pick.n?P.pick.t:null;const inTop=lp&&gh.some(({tt})=>tt.id===lp);
    /* the four suggestions stay where they are; picking one only highlights it */
    gv={nodes:[...g.nodes,...gh.map(({tt},i)=>({id:'gh'+i,track:tt.id,ghost:true,pick:tt.id===lp})),...(lp&&!inTop?[{id:'pk~',track:lp,ghost:true,pick:true}]:[])],links:[...g.links]};
    gv.nodes.filter(n=>n.ghost).forEach(n=>gv.links.push([curN,n.id]))}
  if(here&&!free&&cur&&!cur.n){const lg=[...P.route].reverse().find(x=>x.n);gv={nodes:[...gv.nodes,{id:'off~',track:cur.t,off:true}],links:[...gv.links,...(lg?[[lg.n,'off~']]:[])]};curN='off~'}
  const ghost=new Set(gv.nodes.filter(n=>n.ghost).map(n=>n.id));
  const r=U.ws.req;const Z=U.zoom.ws;const lens=here&&U.lens;
  const base=geo(gv,null,lens?0:11);U.dim.ws={W:base.W,H:base.H};
  let W,H,BOX,ROUTE;
  if(lens){const c2=$('#canvas');W=c2.clientWidth-4;H=c2.clientHeight-4;const R=520;const fid=curN||pkN||null;const fp=fid&&base.pos[fid];
    const cx=fp?fp.x+NW/2:base.W/2,cy=fp?fp.y+NH/2:base.H/2;const ox=fp?W*.42:W/2;
    const TF=(x,y)=>{const dx=x-cx,dy=y-cy,d=Math.hypot(dx,dy);const k=d<.01?1:R*Math.log(1+d/R)/d;return [ox+dx*k*Z,H/2+dy*k*Z]};
    const SC=(x,y)=>Z*Math.max(.18,1/(1+Math.hypot(x-cx,y-cy)/R));
    BOX={};gv.nodes.forEach(n=>{const p=base.pos[n.id],x=p.x+NW/2,y=p.y+NH/2;const[X,Y]=TF(x,y),s=SC(x,y);BOX[n.id]={x:X-NW*s/2,y:Y-NH*s/2,s,cx:X,cy:Y}});
    ROUTE=(a,b)=>{const pts=base.routes[a+'|'+b];const A=BOX[a],B=BOX[b];return [[A.x+NW*A.s,A.cy],...pts.slice(1,-1).map(([x,y])=>TF(x,y)),[B.x,B.cy]]}}
  else{W=base.W;H=base.H;BOX={};gv.nodes.forEach(n=>{const p=base.pos[n.id];BOX[n.id]={x:p.x,y:p.y,s:1,cx:p.x+NW/2,cy:p.y+NH/2}});ROUTE=(a,b)=>base.routes[a+'|'+b]}
  const SZ=lens?1:Z;box.style.width=W+'px';box.style.height=H+'px';box.style.transform=`scale(${SZ})`;zw.style.width=W*SZ+'px';zw.style.height=H*SZ+'px';
  let svg=`<svg class="links" width="${W}" height="${H}">`,chips='';
  gv.links.forEach(([a,b])=>{const pts=ROUTE(a,b);const gh=ghost.has(b);const d=routePath(pts);
    const A=nodeById(gv,a).track,B=nodeById(gv,b).track;const rt=gh||b==='off~'?null:transOf(A,B)?.rating??null;const hasN=gh?0:notesOn('x:'+tk(A,B)).length;
    const on=U.ws.link&&U.ws.link[0]===a&&U.ws.link[1]===b;
    let col=on?'oklch(.74 .085 255)':rcol(rt),w=on?3:2;
    if(here){const i=seq.indexOf(a);const walked=i>=0&&seq[i+1]===b;const nx=curN===a&&(pkN===b||!!nodeById(gv,b)?.pick);const liv=ahead.has(a)&&ahead.has(b);
      const bo=own[b]!=null&&(own[a]===own[b]||a===curN)?own[b]:null;const bcol=bo!=null?BC[bm[bo]%BC.length]:null;
      if(bcol&&(a===curN||own[a]===own[b])){col=bcol;w=a===curN?2.5:1.8;if(a!==curN&&!(pkN&&own[b]===pkN))col=bcol.replace(')',' / .55)')}else if(nx){col='oklch(.74 .085 255)';w=2.5}else if(walked){col='#bbb';w=2.5}else if(gh){col='#555';w=1.4}else if(!liv){col='#4d4d4d';w=1.4}}
    const gh2=gh||b==='off~';svg+=`${gh2||lens?'':`<path class="hit" data-act="link" data-l="${a}|${b}" d="${d}"/>`}<path class="ln" d="${d}" stroke="${col}" stroke-width="${w}" ${gh?'stroke-dasharray="4 4"':''} ${lens?'':'marker-end="url(#ah)"'}/>`;
    if(!gh2){const[x1,y1]=pts[0],[x2,y2]=pts[1];const ls=lens?Math.max(.5,Math.min(BOX[a].s,BOX[b].s)):1;chips+=`<button class="lk ${lens?'lensb':''} ${on?'on':''} ${rt||hasN?'':'empty'}" data-act="link" data-l="${a}|${b}" style="left:${(x1+x2)/2}px;top:${(y1+y2)/2}px;--c:${rcol(rt)};--s:${ls.toFixed(2)}" title="This transition">${rt?'★'+rt:'☆'}${hasN?' ✎':''}</button>`}});
  svg+=`<defs><marker id="ah" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L8,4 L0,8z" fill="#777"/></marker></defs></svg>`;
  const src=new Set(r?.type==='out'?r.xs:r?.type==='in'?[r.y]:r?.type==='between'?[r.x,r.y]:[]);const pending=r&&(r.type==='out'||r.type==='in');
  box.innerHTML=svg+chips+gv.nodes.map(n=>{const t=T[n.track],b=BOX[n.id];
    const isBr=here&&go.ids.includes(n.id);const ps=!here?'':n.off?'cur ghost':n.pick?'pk ghost':ghost.has(n.id)?'ghost':curN===n.id?'cur':isBr?('br'+(pkN===n.id?' pk':'')):pkN===n.id?'pk':playedN.has(n.id)?'pl':ahead.has(n.id)?'':'gone';
    const cls=['node',lens?'lensn':'',isMissing(n.track)?'miss':'',ps,U.ws.sel===n.id?'on':'',src.has(n.id)?'src':'',pending&&!src.has(n.id)?(targetOK(g,n.id)?'tgt':'dim'):''].join(' ');
    const act=n.off?'title="Off the graph"':ghost.has(n.id)?`data-act="pick" data-pn="" data-pt="${t.id}"`:`data-act="node" data-n="${n.id}"`;
    const bcs=isBr?`--bc:${BC[bm[n.id]%BC.length]};`:'';const inner=nodeInner(t,ps==='pl'?'✓ ':'')+(isBr?`<span class="bn">${bm[n.id]+1}</span>`:'')+(here&&(curN===n.id)?`<i class="nprog" style="width:${P.pos/durOf(t)*100}%"></i>`:'');
    const hz=lens?`z-index:${Math.round(b.s*100)+1};`:'';const hy=b.y+NH*b.s/2-11;
    return `<div class="${cls}" ${act} style="${bcs}left:${b.x.toFixed(1)}px;top:${b.y.toFixed(1)}px;${lens?`transform:scale(${b.s.toFixed(3)});z-index:${Math.round(b.s*100)}`:''}" title="${esc(t.artist+' – '+t.title)}${isMissing(n.track)?' (file missing)':''}">${inner}</div>`+
      (ghost.has(n.id)||n.off?'':`<button class="hd ${r?.type==='in'&&r.y===n.id?'on':''}" data-act="hin" data-n="${n.id}" style="${hz}left:${(b.x-27).toFixed(1)}px;top:${hy.toFixed(1)}px" aria-label="Connect a track before" title="Connect a track before">${ICON.plus}</button><button class="hd ${r?.type==='out'&&r.xs.includes(n.id)?'on':''}" data-act="hout" data-n="${n.id}" style="${hz}left:${(b.x+NW*b.s+5).toFixed(1)}px;top:${hy.toFixed(1)}px" aria-label="Connect a track after" title="Connect a track after">${ICON.plus}</button>`)}).join('');
  if(pending){$('#pend').style.display='flex';$('#pendTxt').innerHTML=r.type==='out'?`Connecting from <b>${r.xs.map(i=>esc(T[nodeById(g,i).track].title)).join(' + ')}</b>: click a highlighted track (or its +), or add one from the right.`:`Connecting into <b>${esc(T[nodeById(g,r.y).track].title)}</b>: click a highlighted track (or its +), or add one from the right.`}
  const c2=$('#canvas');if(lens){c2.scrollLeft=0;c2.scrollTop=0;U.center=null;return}
  c2.scrollLeft=sl;c2.scrollTop=st;
  if(U.center&&U.center.k==='ws'){const id=U.center.id||curN||pkN;const b=id&&BOX[id];if(b)centerOn(c2,(b.cx+(here&&!U.center.id?(NW+GAP)/2:0))*Z,b.cy*Z,U.center.smooth);U.center=null}
}
function wsRight(g){
  const r=U.ws.req;if(!g)return ['',''];
  if(r){const nm=i=>`<b>${esc(T[nodeById(g,i).track].title)}</b>`;const {x,rows,banned}=wsCands(g,r);
    return [`<span>${r.type==='start'?'First track':r.type==='out'?(r.xs.length>1?'Merging track':'Next track'):r.type==='in'?'Track before':'Track between'}</span><span class="sp"></span><button class="ghost small" data-act="cancel">Cancel</button>`,
      `<div class="pad small" style="border-bottom:1px solid var(--line)">${r.type==='start'?`<input id="libQ" placeholder="Search library" value="${esc(U.libQ)}" style="width:100%">`:r.type==='out'?`After ${r.xs.map(nm).join(' + ')}`:r.type==='in'?`Before ${nm(r.y)}`:`Between ${nm(r.x)} and ${nm(r.y)}`}${banned?`<div class="mute" style="margin-top:3px">${banned} left out: already on this route</div>`:''}</div>${r.type==='start'?'':filtersBlock()}`+rows.slice(0,40).map(({c})=>rowHTML({n:null,t:c},x,'lb','',false,'place')).join('')]}
  if(U.ws.link){const[a,c]=U.ws.link,A=T[nodeById(g,a).track],B=T[nodeById(g,c).track];
    return ['Selected transition',`<div class="pad"><div style="font-weight:700;font-size:16px">${esc(A.title)} → ${esc(B.title)}</div><div class="small mute" style="margin:4px 0 8px">${A.cam}→${B.cam} · ${A.bpm}→${B.bpm} BPM · E ${A.energy.toFixed(1)}→${B.energy.toFixed(1)}</div>
      <div class="li one">${plus('between','Insert a track between')}<span class="nm">Insert a track between</span></div><div class="li one">${minus('unlink','Remove link',`data-l="${a}|${c}"`)}<span class="nm">Remove this link from the graph</span></div>${layerHTML({kind:'x',a:A.id,b:B.id})}</div>`]}
  if(U.ws.sel){const t=T[nodeById(g,U.ws.sel).track];const here=playingHere();const isCur=here&&pCur()?.n===U.ws.sel;const isPk=here&&P.pick?.n===U.ws.sel;
    return [`<span>Selected track</span><span class="sp"></span>${here?'<button class="ghost small" data-act="desel">← Next track list</button>':''}`,`<div class="pad">${!here&&g.id!=='FREE'&&g.id!=='AUTO'?`<button class="pri playb startb" data-act="starthere" data-n="${U.ws.sel}">▶ Start here${live()?' (ends the current set)':''}</button>`:''}${here?`<div style="margin-bottom:8px">${isCur?'<div class="small mute">Playing now.</div>':isPk?'<button class="pri playb" disabled>✓ Next up</button>':`<button class="pri playb" data-act="pick" data-pn="${U.ws.sel}" data-pt="${t.id}">Play next</button>`}</div>`:''}${trackHead(t)}
      <div class="li one">${plus('hout','Connect a track after',`data-n="${U.ws.sel}"`)}<span class="nm">Connect a track after</span></div><div class="li one">${plus('hin','Connect a track before',`data-n="${U.ws.sel}"`)}<span class="nm">Connect a track before</span></div>${here&&P.route.some(r=>r.n===U.ws.sel)?'<div class="li small mute" style="cursor:default">In tonight\'s route</div>':`<div class="li one">${minus('rmnode','Remove from graph',`data-n="${U.ws.sel}"`)}<span class="nm">Remove from this graph</span></div>`}${layerHTML({kind:'t',id:t.id})}</div>`]}
  if(playingHere())return playRight();
  return ['Selected','<div class="pad mute">Pick a track, then Start here</div>'];
}

/* ---------- Play ---------- */
const PG=()=>P.free?P.fg:S.graphs.find(g=>g.id===P.gid);
const live=()=>!!(P.free||P.gid);
const playingHere=()=>live()&&U.tab==='ws'&&G()&&G()===PG();
const newFree=()=>({id:'FREE',name:'Free play',nodes:[],links:[]});
function pReset(id){if(id!==undefined){P.gid=id;P.free=false}if(typeof npStop==='function')npStop();P.route=[];P.pick=null;P.pos=0;P.hist=[];P.bfix=null;U.center={k:'ws',smooth:false}}
const pCur=()=>P.route[P.route.length-1]||null;
const played=()=>new Set(P.route.map(r=>r.t));
function graphOpts(g){const c=pCur(),pl=played();const ok=id=>!pl.has(nodeById(g,id).track);
  if(!c){const ins=new Set(g.links.map(l=>l[1]));return {rejoin:false,ids:g.nodes.filter(n=>!ins.has(n.id)).map(n=>n.id).filter(ok)}}
  if(c.n){const nx=succs(g,c.n).filter(ok);if(nx.length)return {rejoin:false,ids:nx};
    // dead end (e.g. a track you added to the graph while playing): offer a way back in, nearest first
    const behind=reach(g,[c.n],-1);const dist=new Map();const seeds=[...behind].flatMap(b=>succs(g,b)).filter(x=>!behind.has(x));let qq=seeds.map(x=>[x,0]);
    while(qq.length){const[x,d]=qq.shift();if(dist.has(x))continue;dist.set(x,d);succs(g,x).forEach(y=>qq.push([y,d+1]))}
    g.nodes.forEach(n=>{if(!dist.has(n.id)&&!behind.has(n.id))dist.set(n.id,9)});
    return {rejoin:true,ids:[...dist.keys()].filter(ok).sort((a,b)=>dist.get(a)-dist.get(b)).slice(0,6),dist}}
  const lg=[...P.route].reverse().find(r=>r.n);const start=lg?succs(g,lg.n):[];const dist=new Map();let q=start.map(x=>[x,0]);
  while(q.length){const[x,d]=q.shift();if(dist.has(x))continue;dist.set(x,d);succs(g,x).forEach(y=>q.push([y,d+1]))}
  return {rejoin:true,ids:[...dist.keys()].filter(ok).sort((a,b)=>dist.get(a)-dist.get(b)).slice(0,6),dist}}
function optInfo(g,o,opts){const others=new Set();opts.filter(x=>x!==o).forEach(x=>reach(g,[x],1).forEach(v=>others.add(v)));
  let meet=null;const seen=new Set([o]);let q=[[o,0]];while(q.length){const[x,d]=q.shift();if(others.has(x)){meet=[x,d];break}for(const y of succs(g,x))if(!seen.has(y)){seen.add(y);q.push([y,d+1])}}
  const ends=[...reach(g,[o],1)].filter(x=>!succs(g,x).length).length;return {meet,ends}}
/* real: per-section harmonic matching from the analysis, scored by harmonic-meshing/score2.js (unchanged): each
   section of the incoming track against the section of the playing track under the playhead. Sections are the
   analysis' phrases at the chosen grid (4, 8, 16 or 32 bars). Key "Normal" shows the scorer's score, "Strict" its
   strict score (also a sliding score). Colour: 40 or less red, 65 yellow, 90 or more green, as in the harmonic-meshing page. */
const secs=t=>{const d=det(t);return d?d.phrases[String(S.harm.grid)]||null:null};
function secAt(t,pos){const ps=secs(t);if(!ps||!ps.length)return -1;let i=ps.findIndex(p=>pos>=p.t0&&pos<p.t1);if(i<0)i=pos<ps[0].t0?0:ps.length-1;return i}
const MC={};const mcTrim=()=>{if(Object.keys(MC).length>400)for(const k in MC)delete MC[k]};
function meshRow(cur,inc){const a=secs(cur),b=secs(inc);if(!a||!b)return null;const i=Math.max(0,secAt(cur,P.pos));const k=cur.id+'|'+inc.id+'|'+S.harm.grid+'|'+i;
  if(!MC[k])mcTrim();return MC[k]||(MC[k]=b.map(pb=>HM2.score(DET[cur.id],a[i],DET[inc.id],pb)))}
const meshCol=v=>scol((v-40)/50);
function meshIn(cur,inc){const b=secs(inc),row=meshRow(cur,inc);if(!b||!row)return '<span style="background:#222"></span>';const ph=phrases(inc);
  return b.map((pb,j)=>{const r=row[j];const v=S.harm.mode==='strict'?r.st:r.s;const pz=j===0||ph.some(x=>x>=pb.b0&&x<pb.b1);
    return `<span class="${pz?'pz':''}" style="flex:${pb.b1-pb.b0} 1 0;background:${meshCol(v)}" title="Bars ${pb.b0+1}–${pb.b1}: ${v}"></span>`}).join('')}

/* fixed blocks: played | now playing | next + meshing + mix */
function isJump(){if(!P.pick?.n||!PG())return false;const c=pCur();if(!c)return false;return !graphOpts(PG()).ids.includes(P.pick.n)}
const BC=[65,300,25,215,130,345].map(h=>`oklch(.76 .08 ${h})`);
/* options numbered top to bottom as they sit on the graph */
function branchMap(g,ids){const y=layoutRaw(g).y;const o=[...ids].sort((a,b)=>(y[a]??0)-(y[b]??0));
  if(!live()||g!==PG())return Object.fromEntries(o.map((id,i)=>[id,i]));
  /* while a set runs, a branch keeps the number it first got, even if the graph is edited */
  const key=(pCur()?.n||pCur()?.t||'start')+'@'+P.route.length;if(!P.bfix||P.bfix.key!==key)P.bfix={key,map:{}};const m=P.bfix.map;
  o.forEach(id=>{if(m[id]==null){const used=new Set(Object.values(m));let k=0;while(used.has(k))k++;m[id]=k}});return Object.fromEntries(ids.map(id=>[id,m[id]]))}
const pickBC=()=>{if(!playingHereOrLive()||!P.pick?.n)return null;const g=PG();const go=graphOpts(g);if(!go.ids.includes(P.pick.n))return null;return BC[branchMap(g,go.ids)[P.pick.n]%BC.length]};
const playingHereOrLive=()=>live()&&PG();
function stripHTML(){
  const c=pCur(),t=c?T[c.t]:null,pk=P.pick?T[P.pick.t]:null;const pv=P.route.length>1?T[P.route[P.route.length-2].t]:null;const r=pv?transOf(pv.id,t.id)?.rating:0;
  const meta=x=>x?`${esc(x.artist)} · ${x.cam} · ${x.bpm}${bpmQ(x)} BPM · E ${x.energy.toFixed(1)}`:'';
  const kf=t&&pk?camScore(t.cam,pk.cam):null;const bc=pickBC();
  return `<div class="strip">
  <div class="c c1"><div class="lb"><span>Played</span><span class="sp"></span>${P.route.length>1?`<span>${P.route.length-1} so far</span>`:''}</div><div class="tt">${pv?esc(pv.title):'<span class="mute">—</span>'}</div><div class="mt">${meta(pv)}</div>${pv?ebars(pv,0,34,0,40):'<div class="eb"></div>'}<div class="mrow"></div>
    <div class="act">${P.hist.length?`<button class="undo" data-act="undo" title="Put ${esc(pv?.title||'')} back as Now playing">${ICON.undo} Undo mix</button>`:''}</div></div>
  <div class="c c2"><div class="lb"><span>Now playing${t&&!P.free&&!c.n?' · off graph':''}</span>${t&&!P.free&&!c.n?'<button class="ghost small" data-act="addcur" style="min-height:16px;padding:0 4px;color:var(--sel)">+ Add to graph</button>':''}<span class="sp"></span><span class="tm">${t?timeHTML(t):''}</span></div><div class="tt">${t?esc(t.title):'<span class="mute">Nothing yet: choose a first track</span>'}</div><div class="mt">${meta(t)}</div>${t?`${npWave(t,34)}`:'<div class="eb"></div>'}
    <div class="mrow">${t?`<div class="mesh gridn" id="gnow" data-seek="1">${gridNow(t)}</div>`:'<div class="mesh empty"></div>'}</div><div class="act">${t?`${npBtn()}${zoomBtn()}<span class="small mute" id="nphr">${phraseShort(t)}</span>`:''}</div></div>
  <div class="c c3" ${bc?`style="--bc:${bc}"`:''}><div class="lb"><span>Next${isJump()?' · jump':''}</span><span class="sp"></span>${kf!=null?`<span class="kf" style="color:${scol(kf)}">${t.cam} → ${pk.cam} · ${kf>=.85?'fits':kf>=.5?'workable':'clashes'}</span>`:''}</div><div class="tt">${pk?esc(pk.title):'<span class="mute">Choose a track</span>'}</div><div class="mt">${meta(pk)}</div>${pk?ebars(pk,0,34):'<div class="eb"></div>'}
    <div class="mrow">${t&&pk?`<div class="mesh" id="mesh" title="How each ${S.harm.grid}-bar section of ${esc(pk.title)} would sit over the section of ${esc(t.title)} playing now. Updates when the playhead enters a new section.">${meshIn(t,pk)}</div>`:'<div class="mesh empty"></div>'}</div>
    <div class="act"><button class="pri mixin ${bc?'br':''}" style="flex:1" ${pk?`data-act="mix" title="${esc(pk.title)}"`:'disabled'}>${pk?`${c?'Mix in':'Start with'} ${esc(pk.title)} →`:c?'Mix in':'Start'}</button></div></div>
  </div>
  <div class="hset"><span>Harmonic matching</span><span class="sp" style="flex:1"></span><span>Grid</span><span class="seg">${[4,8,16,32].map(n=>`<button data-act="grid" data-v="${n}" aria-pressed="${S.harm.grid===n}">${n}</button>`).join('')}</span><span>bars</span><span style="width:12px"></span><span>Key</span><span class="seg">${['normal','strict'].map(m=>`<button data-act="hmode" data-v="${m}" aria-pressed="${S.harm.mode===m}">${m[0].toUpperCase()+m.slice(1)}</button>`).join('')}</span></div>`}
const curDiv=t=>secAt(t,P.pos);
function gridNow(t){const ps=secs(t);const ph=`<i class="ph" style="left:${P.pos/durOf(t)*100}%"></i>`;if(!ps)return ph;const i=secAt(t,P.pos);
  return ps.map((p,j)=>`<span class="${j<i?'old':j===i?'now':''}" style="flex:${p.b1-p.b0} 1 0"></span>`).join('')+ph}
function nextPhrase(t){const nx=phrases(t).find(b=>barTime(t,b)>P.pos+.05);return nx==null?null:{bar:nx,sec:barTime(t,nx)-P.pos}}
function phraseShort(t){const n=nextPhrase(t);return n?`Phrase in ${fmt(n.sec)}`:'Last phrase'}
/* v2: elapsed time large, time left smaller; ▶/■ previews the track from the cursor */
const timeHTML=t=>`<b>${fmt(P.pos)}</b><small>-${fmt(Math.max(0,durOf(t)-P.pos))}</small>`;
const npBtn=()=>`<button class="npb" data-act="pause" aria-label="${P.playing?'Stop':'Play from here'}" title="${P.playing?'Stop':'Play from here'}">${P.playing?ICON.stop:ICON.play}</button>`;
function nextPhraseTxt(t){const n=nextPhrase(t);return n?`Next phrase in ${fmt(n.sec)} · bar ${n.bar+1}`:'No phrase change left in this track'}
function playRight(){
  const g=PG();const c=pCur(),t=c?T[c.t]:null;const go=graphOpts(g);const x={before:t?[t]:[],after:[]};const pl=played();const gT=new Set(go.ids.map(i=>nodeById(g,i).track));const free=g.id==='FREE';
  const isOn=(n,tid)=>P.pick&&P.pick.t===tid&&(P.pick.n||'')===(n||'');const bm=branchMap(g,go.ids);
  let h='';
  if(!free||go.ids.length)h+=`<div class="lh"><span>${go.rejoin?'Rejoin the graph':free?'In your route':'In this graph'}</span><span>${go.ids.length?'':go.rejoin?'nothing to rejoin':'end of route'}</span></div>`+
    go.ids.map(o=>{let info='';if(go.rejoin){const d=go.dist.get(o);info=d===9?'elsewhere in the graph':d?`${d} step${d>1?'s':''} further along`:'next on the graph'}else if(t){const {meet,ends}=optInfo(g,o,go.ids);info=(meet?`rejoins at ${esc(T[nodeById(g,meet[0]).track].title)}`:'own route')+` · ${ends} ending${ends===1?'':'s'}`}
      const tr=T[nodeById(g,o).track];const bi=bm[o];return rowHTML({n:o,t:tr},x,'gr',info,isOn(o,tr.id),'pick',bi)}).join('');
  /* library block: heading, search, filters, then the list (search results replace the suggestions) */
  h+=`<div class="lh libh"><span>From your library</span></div><div class="nxs"><input id="nxQ" type="search" placeholder="Search" value="${esc(U.nxQ)}" aria-label="Search the whole library"></div>`+filtersBlock().replace('class="lh" style="top:0"','class="lh fl" style="position:static"');
  const q=U.nxQ.trim().toLowerCase();
  if(q){const hits=TRACKS.filter(tt=>ready(tt)&&tt.id!==t?.id&&(tt.artist+' '+tt.title).toLowerCase().includes(q)).map(tt=>({tt,s:score(x,tt).score})).sort((a,b)=>(b.s??-1)-(a.s??-1)||a.tt.title.localeCompare(b.tt.title)).slice(0,40);
    h+=(hits.length?'':'<div class="pad small mute">No match.</div>')+hits.map(({tt})=>{const gn=g.nodes.find(n=>n.track===tt.id);return rowHTML({n:gn?.id||null,t:tt},x,'lb',[pl.has(tt.id)?'played tonight':'',gn?'in this graph':''].filter(Boolean).join(' · '),isOn(gn?.id||'',tt.id),'pick')}).join('');
    return ['Next track',h]}
  const lib=TRACKS.filter(tt=>ready(tt)&&!pl.has(tt.id)&&!gT.has(tt.id)&&!isMissing(tt.id)).map(tt=>({tt,s:score(x,tt).score})).sort((a,b)=>a.s==null||!t||a.s===b.s?a.tt.title.localeCompare(b.tt.title):b.s-a.s).slice(0,25);
  h+=lib.map(({tt})=>rowHTML({n:null,t:tt},x,'lb','',isOn('',tt.id),'pick')).join('');
  return ['Next track',h];
}

function freeSugg(k){const c=pCur(),t=c?T[c.t]:null;const x={before:t?[t]:[],after:[]};const pl=played();
  const lib=TRACKS.filter(tt=>ready(tt)&&!pl.has(tt.id)&&!isMissing(tt.id)).map(tt=>({tt,s:score(x,tt).score})).sort((a,b)=>a.s==null||!t||a.s===b.s?a.tt.title.localeCompare(b.tt.title):b.s-a.s).slice(0,k);return {x,t,lib}}

/* free play draws the route itself as a little graph */

function nowbar(){const b=$('#nowbar');if(!b)return;const c=pCur();b.classList.toggle('on',live());if(!live())return;
  const t=c?T[c.t]:null;b.innerHTML=`<span class="livedot"></span><span class="lvl">LIVE</span><span class="mute">Now playing</span><b>${t?esc(t.title):'nothing yet'}</b><span class="mute">· ${P.free?'Free play':esc(PG()?.name||'')}${t?` · ${fmt(Math.max(0,durOf(t)-P.pos))} left`:''}${playingHere()?'':' · back to the set'}</span>`}
/* ---------- the running set survives a reload; every ended set goes to the autosaved slot ---------- */
/* real: the running set is kept by the backend (settings "live"), so it survives a quit or crash */
let RES=null;let liveTimer=0;
function savLive(){if(RES||liveTimer)return;liveTimer=setTimeout(()=>{liveTimer=0;API.call('set_setting',{key:'live',value:live()&&P.route.length?{P,at:now()}:null})},1000)}
function autosave(p){if(!p.route.length)return;const src=p.free?p.fg:S.graphs.find(g=>g.id===p.gid);const ids=p.route.map(()=>nid('a'));
  if(S.auto?.dbid)API.call('delete_graph',{id:S.auto.dbid});
  S.auto={id:'AUTO',dbid:nid('G'),name:'Last set',at:now(),from:p.free?'free play':(src?.name||'a graph'),nodes:p.route.map((r,i)=>({id:ids[i],track:r.t})),links:ids.slice(1).map((id,i)=>[ids[i],id])};
  API.call('sync_graph',{id:S.auto.dbid,name:'Last set',kind:'autosave',meta:{from:S.auto.from,at:S.auto.at},nodes:S.auto.nodes,links:S.auto.links})}
function endSet(){if(live())autosave(P)}
/* ---------- compact mode: the same live pieces, stacked in one narrow column ---------- */
function compactHTML(){const c=pCur(),t=c?T[c.t]:null,pk=P.pick?T[P.pick.t]:null;const ea=U.armed==='endset';const bc=pickBC();
  const meta=x=>`${esc(x.artist)} · ${x.cam} · ${x.bpm}${bpmQ(x)} BPM · E ${x.energy.toFixed(1)}`;const kf=t&&pk?camScore(t.cam,pk.cam):null;
  return `<div class="cph"><span class="livedot"></span><span class="lvl">LIVE</span><b>${P.free?'Free play':esc(PG()?.name||'')}</b><span class="sp" style="flex:1"></span><span class="csl" title="Size"><input type="range" class="sl" data-cs="1" min="60" max="130" step="5" value="${Math.round((U.cscale||1)*100)}" aria-label="Size"><span>${Math.round((U.cscale||1)*100)}%</span></span><button class="${ea?'armd':'ghost'}" data-act="stop" data-arm="endset">${ea?'End set?':'End set'}</button><button class="ghost" data-act="compact">Expand</button></div>
  <div class="cpn"><div class="cpl"><span>Now playing${P.route.length>1?` · ${P.route.length-1} played`:''}</span></div>
    <div class="cpr"><span class="cpt">${t?esc(t.title):'<span class="mute">Choose a first track below</span>'}</span><span class="tm">${t?timeHTML(t):''}</span></div>${t?`<div class="cpm">${meta(t)}</div>${npWave(t,26)}<div class="cpg">${npBtn()}${zoomBtn()}<div class="mesh gridn" id="gnow" data-seek="1">${gridNow(t)}</div><span id="nphrc">${phraseShort(t)}</span></div>`:''}</div>
  <div class="cpx" ${bc?`style="--bc:${bc}"`:''}><div class="cpl"><span>Next${isJump()?' · jump':''}</span><span class="sp"></span>${kf!=null?`<span style="color:${scol(kf)}">${t.cam} → ${pk.cam} · ${kf>=.85?'fits':kf>=.5?'workable':'clashes'}</span>`:''}</div>
    <div class="cpt" style="font-size:16px">${pk?esc(pk.title):'<span class="mute">Pick from the list</span>'}</div>${pk?`<div class="cpm">${meta(pk)}</div>`:''}${t&&pk?`<div class="mesh" id="mesh">${meshIn(t,pk)}</div>`:''}
    <div class="cpa">${P.hist.length?'<button class="undo" data-act="undo">'+ICON.undo+' Undo</button>':''}<button class="pri mixin ${bc?'br':''}" ${pk?'data-act="mix"':'disabled'}>${pk?`${c?'Mix in':'Start with'} →`:c?'Mix in':'Start'}</button>${P.free&&P.route.length?'<button class="ghost" data-act="savefree">Save as graph</button>':''}</div></div>
  <div class="cpl2">${playRight()[1]}</div>`}
/* ---------- one layout: browser tree ---------- */
const L=()=>U.layout;
/* v2: compact mode has its own size; the app window shrinks to the compact column and grows back on Expand */
function cscale(){const cp=$('#compact'),z=U.cscale||1;cp.style.zoom=z;cp.style.height=`calc((100vh - 42px) / ${z})`}
/* v2: the explanations live here instead of in hint texts on the screen */
const HELP=[
  ['#zL','Your music','Folders on disk, playlists, tags and your graphs. Click one to show its tracks.'],
  ['#compact .cpn','Now playing','Click or drag the waveform to move. ▶ plays from there. Yellow marks are phrase changes.'],
  ['#compact .cpx','Next','The coloured bar shows how each section would sit over the section playing now: green fits, red clashes.'],
  ['.strip .c1','Played','The last track. Undo mix puts it back as now playing.'],
  ['.strip .c2','Now playing','Click or drag the waveform to move. ▶ plays from there. Waveform colours: red lows, green mids, blue highs. Yellow marks are phrase changes.'],
  ['.strip .c3','Next','The coloured bar shows how each section of this track would sit over the section playing now: green fits, red clashes.'],
  ['.hset','Harmonic matching','Section length in bars, and how strict the key match is.','r'],
  ['#canvas','Graph','Your route and where it can go. Click a track to pick it next. Hover a track and click + to connect another.'],
  ['.fbox','Filters','Each slider is what you want. Key and BPM: how close to what plays. Energy: the level. Far left switches a filter off. The list shows the closest overall match.'],
  ['#zR .nr','Suggestion','Score from your filters, 0 to 100. ▶ previews it.'],
  ['#zCb table','Library','All tracks in what you picked on the left. Click a column to sort.'],
  ['#pv','Preview','What you are previewing, separate from the set.','up'],
];
function drawHelp(){const h=$('#help');h.classList.toggle('on',!!U.help);if(!U.help){h.innerHTML='';return}let out='';const W=innerWidth,H=innerHeight;
  HELP.forEach(([sel,t,txt,pl])=>{const el=[...document.querySelectorAll(sel)].find(e=>e.offsetParent!==null&&e.getBoundingClientRect().width>0);if(!el)return;const r=el.getBoundingClientRect();if(r.bottom<42||r.top>H)return;
    const top=Math.max(r.top,42)-42,mw=Math.max(170,Math.min(280,r.width-20));const lx=pl==='r'?r.right-mw-10:Math.min(r.left+10,W-mw-10);
    const pos=pl==='up'?`bottom:${H-r.top+6}px`:pl==='r'?`top:${top+r.height+4}px`:`top:${top+10}px`;
    out+=`<div class="hb" style="left:${r.left+2}px;top:${top+2}px;width:${r.width-4}px;height:${Math.min(r.bottom,H)-Math.max(r.top,42)-4}px"></div><div class="hl" style="left:${lx}px;${pos};max-width:${mw}px"><b>${t}</b>${txt}</div>`});
  h.innerHTML=out}
addEventListener('resize',()=>{if(U.help)drawHelp()});
function render(){if(U.drag){U.pend=true;return}U.zoomR=0;queueMicrotask(()=>{if(U.help)drawHelp()});
  if(U.compact&&!live())U.compact=false;document.body.classList.toggle('cmp',!!U.compact);$('#cmpB').classList.toggle('on',live()&&!U.compact);
  if(U.compact){$('#zCb').innerHTML='';$('#zRb').innerHTML='';const cp=$('#compact');const l2=cp.querySelector('.cpl2');const st=l2?l2.scrollTop:0;cp.innerHTML=compactHTML();cscale();cp.querySelector('.cpl2').scrollTop=st;nowbar();savLive();return}
  $('#compact').innerHTML='';
  $('#frame').className='lay-B';
  const zl=$('#zLb');const lst=zl.scrollTop;
  $('#zLh').innerHTML='Browser';
  zl.innerHTML=`<div class="pad">${playHTML()}<div class="sh big"><span>Graphs</span><span class="sp"></span>${plus('open','New graph','data-what="graph"')}</div>${graphsHTML()}<div class="sh big"><span>Library</span></div>${libCollHTML()}</div>`;
  zl.scrollTop=lst;
  let rh='',rb='';
  if(U.tab==='lib'){$('#zCh').innerHTML=libCentreHead();$('#zCb').innerHTML=libTable();[rh,rb]=libRight()}
  if(U.tab==='ws'){const g=G();$('#zCh').innerHTML=wsCentreHead(g);drawCanvas(g);[rh,rb]=wsRight(g)}
  nowbar();savLive();
  $('#zRh').innerHTML=rh;const zr=$('#zRb');const rst=zr.scrollTop;zr.innerHTML=rb;zr.scrollTop=rst;
  statusLine();
}
/* real: what the scan and analysis are doing, in the header where the mockup said "Mock data" */
function statusLine(){const st=STATUS||{};const el=$('#anaSt');if(!el)return;const n=TRACKS.length,a=TRACKS.filter(t=>t.analysed).length,f=TRACKS.filter(t=>t.failed&&!t.analysed).length,m=TRACKS.filter(t=>t.missing).length;
  el.textContent=st.phase==='scanning'?`Scanning folders ${st.scan_done||0}/${st.scan_total||'…'}`:st.phase==='analysing'?`Analysing ${st.done}/${st.total} · ${st.workers} at a time`:
    !n?'No music yet':`${n} tracks${a<n?` · ${a} analysed`:''}${f?` · ${f} failed`:''}${m?` · ${m} missing`:''}`}
/* ---------- events ---------- */
document.addEventListener('click',e=>{
  const el=e.target.closest('[data-act]');if(!el)return;const d=el.dataset,a=d.act;const g=G();
  if(d.arm){if(U.armed!==d.arm){U.armed=d.arm;clearTimeout(U.armT);U.armT=setTimeout(()=>{U.armed=null;render()},3000);render();e.stopPropagation();return}U.armed=null}
  else if(U.armed){U.armed=null}
  switch(a){
    case 'tab':U.tab=d.tab;U.open=null;break;
    case 'open':U.open=d.what;break;
    case 'close':U.open=null;break;
    case 'addfolder':pickFolder().then(p=>{if(p)API.call('add_folder',{path:p}).then(r=>{if(r){FOLDERS.push(r);toast('Added. Scanning and analysing in the background.');render()}})});return;
    case 'rescan':API.call('rescan',{});toast('Scanning your folders.');return;
    case 'coll':U.coll={type:d.type,id:d.id||''};U.tab='lib';break;
    case 'fold':e.stopPropagation();U.fold[d.id]=!U.fold[d.id];break;
    case 'sort':U.sort=U.sort.k===d.k?{k:d.k,dir:-U.sort.dir}:{k:d.k,dir:['rating','energy','bpm','tags'].includes(d.k)?-1:1};break;
    case 'libsel':U.libSel=d.id;U.open=null;break;
    case 'tagsave':{const name=$('#ntName').value.trim();if(!U.ntS&&!name){toast('Pick a shape or give it a name.');return}const id=nid('g');const tg={id,shape:U.ntS||null,color:U.ntC||'grey',sym:'',name};S.tags.push(tg);API.call('create_tag',{id,symbol:tg.shape?tg.shape+':'+tg.color:null,name});U.open=null;U.ntS=U.ntC=U.ntN=null;break}
    case 'tshape':U.ntN=$('#ntName')?.value||'';U.ntS=U.ntS===d.v?null:d.v;break;
    case 'tcol':U.ntN=$('#ntName')?.value||'';U.ntC=d.v;break;
    case 'tagdel':S.tags=S.tags.filter(t=>t.id!==d.id);S.assign=S.assign.filter(x=>x.tag!==d.id);if(U.coll.type==='tag'&&U.coll.id===d.id)U.coll={type:'all'};API.call('delete_tag',{id:d.id});break;
    case 'cratesave':{const nm=$('#crNew').value.trim();if(!nm)return;const id=nid('c');S.crates.push({id,name:nm,tracks:[]});API.call('create_crate',{id,name:nm});U.open=null;break}
    case 'cratedel':S.crates=S.crates.filter(c=>c.id!==d.id);if(U.coll.type==='crate'&&U.coll.id===d.id)U.coll={type:'all'};API.call('delete_crate',{id:d.id});break;
    case 'tocrate':{const v=$('#crSel').value;if(!v)return;S.crates.find(c=>c.id===v).tracks.push(d.t);API.call('add_to_crate',{crate:v,track:d.t});U.open=null;break}
    case 'uncrate':{const c=S.crates.find(c=>c.id===d.id);c.tracks=c.tracks.filter(x=>x!==d.t);API.call('remove_from_crate',{crate:d.id,track:d.t});break}
    /* your layer, wherever it is shown */
    case 'rate':{const on=d.on;const r=+d.r;if(on.startsWith('t:')){const id=on.slice(2);S.trackRating[id]=S.trackRating[id]===r?undefined:r;API.call('set_track_rating',{track:id,rating:S.trackRating[id]??null})}else{const[x,y]=on.slice(2).split('>');setTransRating(x,y,transOf(x,y)?.rating===r?null:r)}save();break}
    case 'ltagr':{const x=S.assign.find(z=>z.tag===d.tag&&z.on===d.on);const r=+d.r;x.rating=x.rating===r?null:r;API.call('assign_tag',{tag:d.tag,target:targetOf(d.on),rating:x.rating});break}
    case 'ltagdel':S.assign=S.assign.filter(z=>!(z.tag===d.tag&&z.on===d.on));API.call('unassign_tag',{tag:d.tag,target:targetOf(d.on)});break;
    case 'ltagsave':{const v=$('#ltSel').value;if(!v)return;S.assign.push({tag:v,on:d.on,rating:null,at:now()});API.call('assign_tag',{tag:v,target:targetOf(d.on),rating:null});U.open=null;break}
    case 'notesave':{const v=$('#noteTx').value.trim();if(!v)return;const id=nid('n');S.notes.push({id,on:d.on,text:v,at:now()});API.call('add_note',{id,target:targetOf(d.on),text:v});U.open=null;break}
    case 'notedel':S.notes=S.notes.filter(n=>n.id!==d.id);API.call('delete_note',{id:d.id});break;
    /* filters */
    case 'ftog':U.fOpen=!U.fOpen;break;
    case 'presave':{const nm=$('#preName').value.trim();if(!nm)return;const id=nid('p'),fl=S.filters.map(f=>({type:f.type,tag:f.tag,w:f.w}));S.presets.push({id,name:nm,filters:fl});API.call('save_preset',{id,name:nm,settings:{filters:fl}});U.open=null;toast('Saved preset "'+nm+'".');break}
    case 'predel':S.presets=S.presets.filter(x=>x.id!==d.id);API.call('delete_preset',{id:d.id});break;
    case 'fdel':S.filters=S.filters.filter(f=>f.id!==d.id);saveFilters();break;
    case 'fsave':{const v=$('#fSel').value;if(!v)return;S.filters.push(v.startsWith('tag:')?{id:nid('f'),type:'tag',tag:v.slice(4),w:50}:{id:nid('f'),type:v,w:50});U.open=null;saveFilters();break}
    /* workspace */
    case 'gsel':S.cur=d.id;U.tab='ws';U.ws={sel:null,link:null,req:null};break;
    case 'gsave':{const nm=$('#gNew').value.trim()||'New graph '+(S.graphs.length+1);const ng={id:nid('G'),name:nm,nodes:[],links:[]};S.graphs.push(ng);S.cur=ng.id;U.tab='ws';U.ws={sel:null,link:null,req:{type:'start'}};U.open=null;saveGraph(ng);break}
    case 'gdel':if(d.id==='AUTO'){if(S.auto?.dbid)API.call('delete_graph',{id:S.auto.dbid});S.auto=null;if(S.cur==='AUTO')S.cur=S.graphs[0]?.id||null;break}if(!P.free&&P.gid===d.id){toast('That graph is playing. Stop the set first.');return}S.graphs=S.graphs.filter(x=>x.id!==d.id);if(S.cur===d.id)S.cur=S.graphs[0]?.id||null;if(P.gid===d.id)pReset(null);U.ws={sel:null,link:null,req:null};clearTimeout(gTimers[d.id]);API.call('delete_graph',{id:d.id});break;
    case 'hout':{const id=d.n;const r=U.ws.req;U.ws.link=null;if(r?.type==='in'&&targetOK(g,id)){linkTo(g,id);break}U.ws.sel=null;if(r?.type==='out'){r.xs=r.xs.includes(id)?r.xs.filter(x=>x!==id):[...r.xs,id];if(!r.xs.length)U.ws.req=null}else U.ws.req={type:'out',xs:[id]};U.open=null;break}
    case 'hin':{const id=d.n;const r=U.ws.req;U.ws.link=null;if(r?.type==='out'&&targetOK(g,id)){linkTo(g,id);break}U.ws.sel=null;U.ws.req=r?.type==='in'&&r.y===id?null:{type:'in',y:id};U.open=null;break}
    case 'node':{const id=d.n;const r=U.ws.req;
      if(r&&(r.type==='out'||r.type==='in')){if(targetOK(g,id)){linkTo(g,id);break}if(r.type==='out'?r.xs.includes(id):id===r.y)return;if(r.type==='out'?r.xs.every(x=>linked(g,x,id)):linked(g,id,r.y)){toast('Already linked.');return}const bad=r.type==='out'?r.xs.map(x=>linkOK(g,x,id)).find(z=>z!==true):linkOK(g,id,r.y);if(bad&&bad!==true)toast(`Can't link: "${bad.title}" would be played twice on one route.`);return}
      if(playingHere()){U.ws.req=null;U.ws.link=null;U.open=null;const tid=nodeById(g,id).track;if(isMissing(tid))toast('That file is missing. Relink it in Library, or pick another track.');else if(pCur()?.n!==id)P.pick={n:id,t:tid};U.ws.sel=id;break}
      U.ws.req=null;U.ws.link=null;U.ws.sel=U.ws.sel===id?null:id;U.open=null;break}
    case 'link':U.ws.link=d.l.split('|');U.ws.sel=null;U.ws.req=null;U.open=null;break;
    case 'cancel':U.ws.req=g&&g.nodes.length?null:U.ws.req;break;
    case 'between':U.ws.req={type:'between',x:U.ws.link[0],y:U.ws.link[1]};U.ws.link=null;break;
    case 'unlink':{const[x,y]=d.l.split('|');{const sq=P.route.map(r=>r.n);const i=sq.indexOf(x);if(PG()===g&&i>=0&&sq[i+1]===y){toast('You already played this mix tonight, so the link stays until you stop the set.');return}}g.links=g.links.filter(l=>!(l[0]===x&&l[1]===y));U.ws.link=null;saveGraph(g);break}
    case 'rmnode':{const id=d.n;if(PG()===g&&P.route.some(r=>r.n===id)){toast(pCur()?.n===id?'That track is playing. It can be removed once you have moved on and stopped the set.':'That track is already in tonight\'s route, so it stays until you stop the set.');return}if(P.pick?.n===id)P.pick=null;g.nodes=g.nodes.filter(n=>n.id!==id);g.links=g.links.filter(l=>l[0]!==id&&l[1]!==id);U.ws.sel=null;saveGraph(g);break}
    case 'place':place(g,U.ws.req,d.pt);break;
    /* play */
    case 'follow':{e.stopPropagation();if(live()&&P.route.length&&U.sw!=='sw'+d.id&&!(P.gid===d.id&&!P.free)){U.sw='sw'+d.id;setTimeout(()=>{U.sw=null},4000);toast('A set is playing. Press ▶ again to stop it and play this graph.');return}U.sw=null;pReset(d.id);S.cur=d.id;U.tab='ws';U.ws={sel:null,link:null,req:null};break}
    case 'playnow':{if(isMissing(d.id)){toast('That file is missing. Relink it first.');return}if(live()&&P.route.length&&U.sw!=='pn'+d.id){U.sw='pn'+d.id;clearTimeout(U.swT);U.swT=setTimeout(()=>{U.sw=null;render()},4000);toast('A set is playing. Press again to end it and start free play.');break}U.sw=null;endSet();P.gid=null;P.free=true;P.fg=newFree();pReset();const n={id:nid('n'),track:d.id};P.fg.nodes.push(n);P.route=[{n:n.id,t:d.id}];P.playing=true;S.cur='FREE';U.tab='ws';U.ws={sel:null,link:null,req:null};break}
    case 'free':{e.stopPropagation();if(live()&&P.route.length&&U.sw!=='swfree'){U.sw='swfree';setTimeout(()=>{U.sw=null},4000);toast('A set is playing. Press Free play again to stop it and start fresh.');return}U.sw=null;endSet();P.gid=null;P.free=true;P.fg=newFree();pReset();S.cur='FREE';U.tab='ws';U.ws={sel:null,link:null,req:null};break}
    case 'gonow':S.cur=P.free?'FREE':P.gid;U.tab='ws';U.ws={sel:null,link:null,req:null};U.center={k:'ws',smooth:false};break;
    case 'stop':endSet();toast(P.route.length?'Set ended. It is kept as "Last set" under Graphs.':'Set ended.');pReset();P.gid=null;P.free=false;if(S.cur==='FREE')S.cur=S.graphs[0]?.id||null;break;
    case 'desel':U.ws.sel=null;break;
    case 'starthere':{if(live()&&P.route.length&&U.sw!=='sh'+d.n){U.sw='sh'+d.n;setTimeout(()=>{U.sw=null},4000);toast('A set is playing. Press Start here again to end it and start from this track.');return}U.sw=null;endSet();
      const gid=G().id;pReset(gid);P.route=[{n:d.n,t:nodeById(G(),d.n).track}];npStop();U.ws={sel:null,link:null,req:null};U.center={k:'ws',smooth:true};break}
    case 'savefree':{const ng={id:nid('G'),name:'Free play '+new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}),nodes:P.fg.nodes.map(n=>({...n})),links:P.fg.links.map(l=>[...l])};S.graphs.push(ng);P.free=false;P.gid=ng.id;S.cur=ng.id;P.fg=null;P.hist=[];saveGraph(ng);toast('Saved as "'+ng.name+'". You keep playing it.');break}
    case 'addcur':{const g2=PG();const c=pCur();const lg=[...P.route].slice(0,-1).reverse().find(r=>r.n);const n={id:nid('n'),track:c.t};g2.nodes.push(n);if(lg)addLink(g2,lg.n,n.id);c.n=n.id;saveGraph(g2);toast('Added to the graph.');break}
    case 'zoom':{const k=d.k;U.zoom[k]=d.d==='0'?1:clampZ(U.zoom[k]+(+d.d)*.1);break}
    case 'zfit':{const k=d.k,dm=U.dim[k],box=$('#canvas');if(dm&&box)U.zoom[k]=clampZ(Math.min(box.clientWidth/dm.W,box.clientHeight/dm.H)-.02);break}
    case 'lens':U.lens=el.checked;U.ws.req=null;U.center={k:'ws',smooth:false};break;
    case 'grid':S.harm.grid=+d.v;U.lastPh=null;saveHarm();break;
    case 'hmode':S.harm.mode=d.v;U.lastPh=null;saveHarm();break;
    case 'pick':P.pick={n:d.pn||null,t:d.pt};U.ws.sel=null;break;
    case 'missing':toast('That file is missing. Relink it in Library, or pick another track.');return;
    case 'undo':{const h=P.hist.pop();if(!h)return;npStop();const last=P.route.pop();if(h.fg)P.fg=JSON.parse(h.fg);P.pick=h.pick;P.pos=h.pos;U.center={k:'ws',smooth:true};toast('Undid the mix. '+T[last.t].title+' is Next again.');break}
    case 'resume':{const r=RES.P;if(!r.free&&!S.graphs.some(g=>g.id===r.gid)){toast('That graph no longer exists, so the set can\'t be resumed.');return}Object.assign(P,r,{playing:false,hist:r.hist||[],bfix:null});RES=null;S.cur=P.free?'FREE':P.gid;U.tab='ws';U.ws={sel:null,link:null,req:null};U.center={k:'ws',smooth:false};toast('Set resumed, paused at '+fmt(P.pos)+'. Press Play when you are ready.');break}
    case 'resend':{autosave(RES.P);RES=null;API.call('set_setting',{key:'live',value:null});toast('Ended. It is kept as "Last set" under Graphs.');break}
    case 'keepauto':{const a=S.auto;const ng={id:nid('G'),name:'Set '+fmtT(a.at),nodes:a.nodes.map(n=>({...n})),links:a.links.map(l=>[...l])};S.graphs.push(ng);S.cur=ng.id;saveGraph(ng);toast('Kept as "'+ng.name+'".');break}
    case 'relink':pickFile().then(p=>{if(p)API.call('relink',{track:d.id,path:p}).then(r=>{if(r!==undefined){toast('Relinked.');poll()}})});return;
    case 'editsave':{const id=d.id,o=ORIG[id];const cam=$('#edCam').value,bpm=+$('#edBpm').value,en=+$('#edEn').value;if(!(bpm>40&&bpm<250)||!(en>=0&&en<=10)){toast('BPM 40–250, energy 0–10.');return}
      const e={};if(cam!==o.cam)e.cam=cam;if(bpm!==o.bpm)e.bpm=bpm;if(en!==o.energy)e.energy=en;if(Object.keys(e).length)S.edit[id]=e;else delete S.edit[id];applyEdits();U.open=null;API.call('set_track_edit',{track:id,camelot:e.cam??null,bpm:e.bpm??null,energy:e.energy??null});toast('Saved. Your values are used everywhere.');break}
    case 'editreset':delete S.edit[d.id];applyEdits();U.open=null;API.call('set_track_edit',{track:d.id});break;
    case 'mix':{if(!P.pick)return;const pk={...P.pick};const gg=PG();if(P.route.length)P.hist.push({pick:{...P.pick},pos:P.pos,fg:P.free?JSON.stringify(P.fg):null});
      if(P.free&&!pk.n){const n={id:nid('n'),track:pk.t};gg.nodes.push(n);const c=pCur();if(c?.n)gg.links.push([c.n,n.id]);pk.n=n.id}
      else if(P.free&&pk.n){const c=pCur();if(c?.n&&!linked(gg,c.n,pk.n)&&linkOK(gg,c.n,pk.n)===true)gg.links.push([c.n,pk.n])}
      P.route.push(pk);P.pick=null;P.pos=0;npStop();U.ws.sel=null;U.center={k:'ws',smooth:true};break}
    case 'help':U.help=!U.help;$('#helpB').classList.toggle('on',U.help);drawHelp();return;
    case 'pause':npToggle();break;
    case 'npzoom':U.npZoom=!U.npZoom;break;
    case 'compact':U.compact=!U.compact;winCompact(U.compact,440*(U.cscale||1)+2);if(!U.compact){S.cur=P.free?'FREE':P.gid;U.tab='ws';U.center={k:'ws',smooth:false}}U.ws={sel:null,link:null,req:null};break;
    case 'restart':endSet();pReset();if(P.free)P.fg=newFree();break;
    case 'preview':e.stopPropagation();preview(d.id);return;
    default:return;
  }
  render();
});
document.addEventListener('click',e=>{if(U.tab==='ws'&&(e.target.id==='nodes'||e.target.id==='canvas')){U.ws={sel:null,link:null,req:G()?.nodes.length?null:U.ws.req};render()}});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){if(U.open){U.open=null;render()}else if(U.tab==='ws'&&(U.ws.req||U.ws.sel||U.ws.link)&&G()?.nodes.length){U.ws={sel:null,link:null,req:null};render()}}
  if((e.key==='Enter'||e.key===' ')&&e.target.matches('.nr,.li,tr[data-act],.node[data-act]')){e.preventDefault();e.target.click()}
});
document.addEventListener('change',e=>{const t=e.target;
  if(t.id==='preSel'&&t.value){const pr=S.presets.find(x=>x.id===t.value);S.filters=pr.filters.filter(f=>f.type!=='tag'||tagById(f.tag)).map(f=>({...f,id:nid('f')}));saveFilters();render();return}
  if(t.id==='collPick'){const[type,...id]=t.value.split(':');U.coll={type,id:id.join(':')};render()}
  if(t.id==='graphPick'){S.cur=t.value;U.ws={sel:null,link:null,req:null};render()}
  if(t.id==='followPick'){pReset(t.value||null);render()}
});
/* v2: no redraw while a slider is held, so the slider can't be pulled out from under the mouse */
document.addEventListener('pointerdown',e=>{if(e.target.matches('input[type=range]'))U.drag=true},true);
/* v2: a row with one action does it when clicked anywhere, not only on its button */
document.addEventListener('click',e=>{const row=e.target.closest('.li.one');if(row&&!e.target.closest('button')){const b=row.querySelector('button[data-act]');if(b){e.stopPropagation();b.click()}}},true);
document.addEventListener('pointerup',()=>{if(U.drag){U.drag=false;if(U.pend){U.pend=false;render()}}},true);
document.addEventListener('input',e=>{
  const t=e.target;
  if(t.dataset.zoom){const k=t.dataset.zoom,old=U.zoom[k];U.zoom[k]=clampZ(+t.value/100);t.nextElementSibling.textContent=Math.round(U.zoom[k]*100)+'%';if(k==='ws'){const z=$('#zw');if(z){z.style.transformOrigin='50% 50%';z.style.transform=`scale(${U.zoom[k]/(U.zoomR||old)})`;U.zoomR=U.zoomR||old}}U.pend=true;return}
  if(t.dataset.cs){U.cscale=+t.value/100;t.nextElementSibling.textContent=t.value+'%';cscale();clearTimeout(U.csT);U.csT=setTimeout(()=>winCompact(true,440*U.cscale+2),150);return}
  if(t.id==='q'){U.q=t.value;const p=t.selectionStart;$('#zCb').innerHTML=libTable();const n=$('#q');n.focus();n.setSelectionRange(p,p)}
  else if(t.id==='gName'){const g=G();if(g){g.name=t.value;saveGraph(g)}}
  else if(t.id==='nxQ'){U.nxQ=t.value;const p=t.selectionStart;render();const n=$('#nxQ');n.focus();n.setSelectionRange(p,p)}
  else if(t.id==='libQ'){U.libQ=t.value;const p=t.selectionStart;render();const n=$('#libQ');n.focus();n.setSelectionRange(p,p)}
  else if(t.dataset.w){const f=S.filters.find(f=>f.id===t.dataset.w);f.w=+t.value;t.nextElementSibling.value=f.w?FT[f.type].out(f):'off';saveFilters();clearTimeout(U.wT);U.wT=setTimeout(()=>{const id=f.id;render();document.querySelector(`[data-w="${id}"]`)?.focus()},90)}
});

/* real: preview plays the track's audio (served by the backend) */
let pvT=null,pvRaf=0;const AUD=new Audio();AUD.preload='auto';
AUD.addEventListener('ended',()=>{if(pvT){pvT=null;cancelAnimationFrame(pvRaf);$('#pv').innerHTML='<span>Preview: nothing playing</span>'}});
AUD.addEventListener('error',()=>{if(pvT){toast('Could not play this file.');pvT=null;cancelAnimationFrame(pvRaf);$('#pv').innerHTML='<span>Preview: nothing playing</span>'}});
function preview(id){const t=T[id];cancelAnimationFrame(pvRaf);
  if(pvT===id){pvT=null;AUD.pause();$('#pv').innerHTML='<span>Preview: nothing playing</span>';return}
  if(isMissing(id)){toast('That file is missing. Relink it in Library.');return}
  if(P.playing){npStop();render()}pvT=id;AUD.src=API.audioURL(id);AUD.currentTime=0;AUD.play().catch(()=>{});
  $('#pv').innerHTML=`<button class="npb" data-act="preview" data-id="${id}" aria-label="Stop">${ICON.stop}</button><span><b style="color:var(--ink)">${esc(t.title)}</b> ${esc(t.artist)}</span><canvas id="pvc"></canvas><span id="pvTime"></span>`;
  const cv=$('#pvc'),dpr=devicePixelRatio||1;cv.width=cv.clientWidth*dpr;cv.height=cv.clientHeight*dpr;const cx=cv.getContext('2d');const curve=curveOf(t);
  (function fr(){const dur=AUD.duration||durOf(t),el=AUD.currentTime||0;const w=cv.width,h=cv.height;cx.clearRect(0,0,w,h);
    curve.forEach((v,i)=>{const x=i/curve.length*w;cx.fillStyle=(i/curve.length<el/dur)?'#bbb':'#444';const bh=v/10*h;cx.fillRect(x,h-bh,w/curve.length-1,bh)});
    $('#pvTime').textContent=`${fmt(el)} / ${fmt(dur)}`;pvRaf=requestAnimationFrame(fr)})()}

/* playback tick */
let pB=-1;
/* v2: no set clock. Now playing is a cursor you move by clicking or dragging its waveform; ▶ plays the real audio
   from the cursor and the cursor follows it; ■ stops. Only one sound plays at a time (this or the footer preview). */
const NPA=new Audio();NPA.preload='auto';let npId=null;
NPA.addEventListener('ended',()=>{P.playing=false;render()});
NPA.addEventListener('error',()=>{if(P.playing){P.playing=false;toast('Could not play this file.');render()}});
function npStop(){NPA.pause();P.playing=false}
function npToggle(){const c=pCur();if(!c)return;if(P.playing){npStop();savLive();return}
  if(isMissing(c.t)){toast('That file is missing. Relink it in Library.');return}
  if(pvT)preview(pvT);   /* stop the footer preview */
  if(npId!==c.t){npId=c.t;NPA.src=API.audioURL(c.t)}const go=()=>{try{NPA.currentTime=P.pos}catch(e){}NPA.play().catch(()=>{P.playing=false;render()})};
  if(NPA.readyState>=1)go();else NPA.addEventListener('loadedmetadata',go,{once:true});P.playing=true}
let lvT=0;setInterval(()=>{if(!live()||!P.playing)return;const c=pCur();if(!c)return;P.pos=Math.min(durOf(T[c.t]),NPA.currentTime||P.pos);if(++lvT%5===0)savLive();tickUI()},200);
/* v2: click or drag on the now-playing waveform or section strip moves the cursor */
let seekEl=null;
function seekTo(e){const r=seekEl.getBoundingClientRect();const c=pCur();if(!c)return;const t=T[c.t];const f=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width));
  const [a,b]=seekEl.dataset.seek==='z'?zoomRange(t):[0,durOf(t)];P.pos=a+f*(b-a);if(P.playing){try{NPA.currentTime=P.pos}catch(_){}}tickUI()}
document.addEventListener('pointerdown',e=>{const el=e.target.closest('[data-seek]');if(!el||!live())return;seekEl=el;el.setPointerCapture?.(e.pointerId);seekTo(e);e.preventDefault()});
document.addEventListener('pointermove',e=>{if(seekEl)seekTo(e)});
document.addEventListener('pointerup',()=>{if(seekEl){seekEl=null;savLive();if(U.npZoom)render()}});
function tickUI(){const c=pCur();if(!c)return;const t=T[c.t];nowbar();
  if(U.npZoom){const [a,b]=zoomRange(t);if(P.pos<a||P.pos>b){render();return}document.querySelectorAll('#zCb .phz-z,#compact .phz-z').forEach(x=>x.style.left=((P.pos-a)/(b-a)*100)+'%')}
  document.querySelectorAll('#zCb .ph:not(.phz-z),#compact .ph:not(.phz-z)').forEach(x=>x.style.left=(P.pos/durOf(t)*100)+'%');document.querySelectorAll('#zCb .tm,#compact .tm').forEach(x=>x.innerHTML=timeHTML(t));
  const gn=$('#gnow');if(gn)gn.innerHTML=gridNow(t);const np=$('#nphr');if(np)np.textContent=phraseShort(t);const nc=$('#nphrc');if(nc)nc.textContent=phraseShort(t);document.querySelectorAll('.nprog').forEach(x=>x.style.width=(P.pos/durOf(t)*100)+'%');
  const k=curDiv(t)+':'+S.harm.grid+':'+(P.pick?.t||'');if(P.pick&&k!==U.lastPh){U.lastPh=k;const m=$('#mesh');if(m)m.innerHTML=meshIn(t,T[P.pick.t])}}

document.addEventListener('wheel',e=>{if(!(e.ctrlKey||e.metaKey))return;const box=e.target.closest('#canvas');if(!box)return;e.preventDefault();const k='ws';U.zoom[k]=clampZ(U.zoom[k]*(e.deltaY<0?1.1:1/1.1));render()},{passive:false});
/* ---------- real: start-up, and keeping up with the background scan and analysis ---------- */
async function boot(){
  try{const st=await API.state();loadState(st,true);
    const lv=st.settings.live;if(lv&&lv.P&&lv.P.route&&lv.P.route.length&&lv.P.route.every(r=>T[r.t]))RES=lv;
    if(!U.libSel)U.libSel=TRACKS[0]?.id||null;render()}
  catch(e){$('#zCb').innerHTML=`<div class="emptyhint">Can't reach the DJ Graph background process: ${esc(e.message)}<br><br>Details are in ~/Library/Logs/DJ Graph/backend.log</div>`;console.error(e);return}
  setInterval(poll,1500)}
let lastSt='';
async function poll(){let r;try{r=await API.status()}catch(e){return}STATUS=r.status;const k=JSON.stringify([r.status.phase,r.status.done,r.status.failed,r.status.scan_total,r.status.last_scan]);
  if(k!==lastSt){lastSt=k;try{const st=await API.state();loadTracks(st,false)}catch(e){}if(!document.activeElement||!document.activeElement.matches('input,textarea,select'))render();else statusLine()}else statusLine()}
boot();
})();
