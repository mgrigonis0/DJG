/* SHP-Harmo, harmonic mixing (small window). Branch harmonic-mixing, 18 Dec 2026: only on-the-fly play with harmonic
   matching. Kept from the alpha: library scan and analysis, search, key / BPM / energy matching, your star ratings for
   tracks and for transitions, per-section harmonic matching, the now-playing waveform. Removed: graphs, tags, notes,
   playlists, filter presets, compact mode. A set is recorded as a plain list of what you played, kept until you delete it.
   Scoring lives in scoring.js, the backend client in api.js. */
(function(){   /* a function scope, not a bare block: older Safari (macOS 12) resolves names wrongly in async functions declared inside a block */
const CAMK={'1A':'G# minor','2A':'D# minor','3A':'A# minor','4A':'F minor','5A':'C minor','6A':'G minor','7A':'D minor','8A':'A minor','9A':'E minor','10A':'B minor','11A':'F# minor','12A':'C# minor','1B':'B major','2B':'F# major','3B':'C# major','4B':'G# major','5B':'D# major','6B':'A# major','7B':'F major','8B':'C major','9B':'G major','10B':'D major','11B':'A major','12B':'E major'};
let TRACKS=[],T={};
/* key shown as Camelot (8A) or Open Key (1m, as in Traktor); the header switch picks, stored as setting 'keyfmt' */
const kd=c=>S.keyfmt==='open'?DJGScoring.openKey(c):c;
const $=s=>document.querySelector(s);
/* icons from Lucide (open source, ISC licence), the shapes people already know from other apps */
const ic=(d,f)=>`<svg class="ic" viewBox="0 0 24 24" width="1em" height="1em" fill="${f?'currentColor':'none'}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
const ICON={play:ic('<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',1),stop:ic('<rect width="16" height="16" x="4" y="4" rx="2"/>',1),
  undo:ic('<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5 5.5 5.5 0 0 1-5.5 5.5H11"/>'),plus:ic('<path d="M5 12h14"/><path d="M12 5v14"/>'),minus:ic('<path d="M5 12h14"/>'),
  zoomIn:ic('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6"/><path d="M8 11h6"/>'),zoomOut:ic('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M8 11h6"/>'),
  pin:ic('<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>'),
  chevR:ic('<path d="m9 18 6-6-6-6"/>'),chevD:ic('<path d="m6 9 6 6 6-6"/>')};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const now=()=>new Date().toISOString();
const fmtT=iso=>new Date(iso).toLocaleString([], {day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
/* quality colours: red -> yellow -> green at even brightness */
const scol=s=>`hsl(${Math.round(120*Math.max(0,Math.min(1,s)))} 50% 47%)`;
const nid=p=>p+(crypto.randomUUID?crypto.randomUUID():Math.random().toString(36).slice(2)+Date.now().toString(36)).replace(/-/g,'').slice(0,12);
const fmt=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
function toast(m){const t=$('#toast');t.textContent=m;t.style.display='block';clearTimeout(toast.h);toast.h=setTimeout(()=>t.style.display='none',3000)}

/* ---------- data, mirrored from the backend ---------- */
/* the five filters, always in this order. 0 = off. Key and BPM: how close to what is playing. Energy: the level.
   A→B: the stars you gave the transition from what is playing. Track: the stars you gave the track. */
const FILTERS=['key','bpm','energy','harm','arating','trating'];
const FDEF={key:100,bpm:100,energy:70,harm:0,arating:0,trating:0};
let S={trackRating:{},trans:{},edit:{},filters:[],harm:{grid:16,mode:'normal'},sets:[],ontop:true,scope:null,excluded:[]};
let FOLDERS=[],STATUS={};
/* _orig: the analysed values, kept for "Use analysed"; your corrections apply on top */
function prepTrack(t){t._orig={cam:t.cam,key:t.key,bpm:t.bpm,energy:t.energy};const e=t.edit;if(e){if(e.camelot){t.cam=e.camelot;t.key=CAMK[e.camelot]}if(e.bpm!=null)t.bpm=e.bpm;if(e.energy!=null)t.energy=e.energy;t.edited=true}}
let REV=0;
function loadTracks(st,initial){
  TRACKS=st.tracks;T=Object.fromEntries(TRACKS.map(t=>[t.id,t]));TRACKS.forEach(prepTrack);REV=st.rev;
  if(initial)S.trackRating=Object.fromEntries(TRACKS.filter(t=>t.rating).map(t=>[t.id,t.rating]));
  FOLDERS=st.folders;STATUS=st.status;S.excluded=st.settings.excluded||[];
}
/* during analysis only the tracks that just finished come in (not the whole library each time) */
function mergeTracks(list){list.forEach(t=>{prepTrack(t);const i=TRACKS.findIndex(x=>x.id===t.id);if(i>=0)TRACKS[i]=t;else TRACKS.push(t);T[t.id]=t;
  delete DET[t.id];delete detWait[t.id];delete HV[t.id];for(const k in PS)if(k.split('|').includes(t.id))delete PS[k]})}
function loadState(st){
  loadTracks(st,true);
  S.trans=Object.fromEntries(st.transitions.filter(x=>x.rating).map(x=>[x.from+'>'+x.to,x.rating]));
  const saved=st.settings.filters||[];
  S.filters=FILTERS.map(type=>{const f=saved.find(x=>x.type===type);let w=f?f.w:FDEF[type];if(type==='harm')w=Math.round(w/25)*25;return {id:type,type,w}});
  S.harm=st.settings.harm||{grid:16,mode:'normal'};
  S.ontop=st.settings.ontop!==false;
  S.keyfmt=st.settings.keyfmt==='open'?'open':'camelot';
  S.scope=st.settings.scope||null;
  /* a set is stored as a list of tracks in play order */
  S.sets=st.graphs.filter(g=>g.kind==='set').map(g=>({id:g.id,at:(g.meta&&g.meta.at)||g.created_at,tracks:g.nodes.map(n=>n.track)})).sort((a,b)=>b.at.localeCompare(a.at));
}
const isMissing=id=>!!T[id]?.missing;
/* a track is in the library while it has a file in it; one whose folder you removed keeps your ratings (sets still name it) */
const inLib=t=>!!(t&&t.files&&t.files.length);
const libTracks=()=>TRACKS.filter(inLib);
/* folders: the linked ones and every subfolder under them that holds music, each with the tracks in it (all depths) */
const baseName=p=>p.split('/').filter(Boolean).pop()||p;
let TREE=null,TREEK='';
function tree(){const k=REV+':'+TRACKS.length+':'+FOLDERS.map(f=>f.path).join('|');if(TREE&&TREEK===k)return TREE;
  const N={};const roots=FOLDERS.map(f=>N[f.path]={path:f.path,name:baseName(f.path),root:true,kids:[],ids:new Set()});
  TRACKS.forEach(t=>(t.files||[]).forEach(p=>{const r=roots.find(r=>p.startsWith(r.path.replace(/\/$/,'')+'/'));if(!r)return;r.ids.add(t.id);
    const parts=p.slice(r.path.replace(/\/$/,'').length+1).split('/');parts.pop();let cur=r,acc=r.path.replace(/\/$/,'');
    for(const seg of parts){acc+='/'+seg;let n=N[acc];if(!n){n=N[acc]={path:acc,name:seg,kids:[],ids:new Set()};cur.kids.push(n)}n.ids.add(t.id);cur=n}}));
  const srt=n=>{n.kids.sort((a,b)=>a.name.localeCompare(b.name));n.kids.forEach(srt)};roots.forEach(srt);
  TREE={roots,N};TREEK=k;return TREE}
/* the Play list's folder: all tracks, or one folder with its subfolders */
const scopeNode=()=>S.scope?tree().N[S.scope]||null:null;
const inScope=t=>{const n=scopeNode();return !n||n.ids.has(t.id)};
const ready=t=>!!t&&t.cam!=null&&t.bpm!=null&&t.energy!=null;
/* "?" next to the BPM when the beat grid and the energy model disagree on the tempo (not after a correction) */
const bpmQ=t=>{if(!t||t.bpm_energy==null||t.edit&&t.edit.bpm!=null)return '';const a=t.bpm,b=t.bpm_energy;return Math.abs(a-b)/a>0.03?`<span class="bq" title="Two tempo readings disagree: beat grid ${a}, energy ${b}">?</span>`:''};
const tk=(a,b)=>a+'>'+b;
const transOf=(a,b)=>S.trans[tk(a,b)];
let fTimer=0;const saveFilters=()=>{clearTimeout(fTimer);fTimer=setTimeout(()=>API.call('set_setting',{key:'filters',value:S.filters.map(({type,w})=>({type,w}))}),300)};
const saveHarm=()=>API.call('set_setting',{key:'harm',value:S.harm});

/* ---------- UI state ---------- */
const U={tab:'play',fOpen:false,q:'',libQ:'',open:{},armed:null,npZoom:true,help:false,fo:{},libDir:null,sugN:0,dd:null,ddv:{}};
const PAGE=60;
/* P: the set being played. route = track ids in play order, pick = the chosen next track, pos = cursor in seconds */
const P={set:null,route:[],pick:null,pos:0,playing:false,hist:[]};
const live=()=>P.route.length>0;
const pCur=()=>P.route.length?T[P.route[P.route.length-1]]:null;
const played=()=>new Set(P.route);

/* ---------- shared bits ---------- */
const minus=(act,label,extra='',ask='Delete?')=>{const id=act+'|'+extra;const on=U.armed===id;return `<button class="del ${on?'armed':''}" data-act="${act}" data-arm="${esc(id)}" ${extra} aria-label="${esc(label)}" title="${esc(label)}">${on?ask:ICON.minus}</button>`};
function starsHTML(val,attr,label){let h=`<span class="stars" role="group" aria-label="${esc(label)}">`;for(let i=1;i<=5;i++)h+=`<button ${attr} data-r="${i}" class="${val>=i?'on':''}" aria-label="${i} of 5">★</button>`;return h+'</span>'}
const durOf=t=>t.dur||300;
const curveOf=t=>t.curve||[];
/* bars and phrases come from the analysis, loaded per track when needed; at most 40 kept (memory) */
const DET={},detWait={};
function trimDet(){const ks=Object.keys(DET);if(ks.length<=40)return;const keep=new Set([...P.route.slice(-2),P.pick].filter(Boolean));
  for(const k of ks){if(Object.keys(DET).length<=40)break;if(!keep.has(k))delete DET[k]}}
/* at most 4 loads at a time, the playing and picked tracks first; one redraw for a burst of arrivals */
const detQ=[];let detN=0,detR=0;
function detPump(){while(detN<4&&detQ.length){const id=detQ.shift();detN++;API.detail(id).then(x=>{if(x){DET[id]=x;trimDet();clearTimeout(detR);detR=setTimeout(render,120)}}).catch(()=>{}).finally(()=>{detN--;setTimeout(()=>delete detWait[id],5000);detPump()})}}
function det(t){if(!t)return null;const d=DET[t.id];if(d)return d;if(!detWait[t.id]&&ready(t)&&!isMissing(t.id)){detWait[t.id]=1;const first=P.route.includes(t.id)||P.pick===t.id;if(first)detQ.unshift(t.id);else detQ.push(t.id);detPump()}return null}
/* phrase changes: start bars of the detected phrases, after the first, and the subtle changes; phSoft: bars of the subtle
   ones (dashed mark, they don't cut sections) */
function phrases(t){const d=det(t);if(!d)return [];return [...(d.phrases.auto||[]).filter(p=>!p.sub&&p.b0>0).map(p=>p.b0),...(d.phrase_subtle||[])].sort((x,y)=>x-y)}
function phSoft(t){const d=det(t);return new Set(d&&d.phrase_subtle||[])}
const barTime=(t,b)=>{const d=det(t);return d&&d.bars[b]!=null?d.bars[b]:b*240/(t.bpm||120)};
const phz=t=>{const sf=phSoft(t);return phrases(t).map(b=>`<i class="phz${sf.has(b)?' soft':''}" style="left:${barTime(t,b)/durOf(t)*100}%"></i>`).join('')};

/* waveform, Traktor style: one shape whose height follows loudness; every thin slice gets one saturated colour from
   where its energy sits: bass and kicks red-orange, mids yellow-green, highs blue-purple. Nothing covers anything.
   Drawn on canvases after each render (drawWaves) from the bass, mid and high levels the analysis already saves. */
const p98=a=>{const v=Array.from(a).sort((x,y)=>x-y);return v[Math.floor((v.length-1)*.98)]||1};
/* each band to its own 98th percentile across these columns: means over long columns sit well below single frames */
const renorm=cols=>{const nm=[0,1,2].map(k=>p98(cols.map(c=>c[k])));return cols.map(c=>c.map((v,k)=>v/nm[k]))};
function wfOf(t){const d=det(t);if(!d||!d.waveform)return null;if(!d._wf){const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));const w={rate:d.waveform.rate,lo:dec(d.waveform.lo),mi:dec(d.waveform.mi),hi:dec(d.waveform.hi)};
  w.norm=[p98(w.lo),p98(w.mi),p98(w.hi)];d._wf=w}return d._wf}
/* n columns of [low, mid, high] 0-1 between a and b seconds, from the full-resolution waveform (43 frames a second) */
function wfCols(w,a,b,n){const cols=[];for(let k=0;k<n;k++){const i0=Math.floor((a+(b-a)*k/n)*w.rate),i1=Math.max(i0+1,Math.floor((a+(b-a)*(k+1)/n)*w.rate));let l=0,m=0,hh=0,c=0;
  for(let i=i0;i<i1&&i<w.lo.length;i++){l+=w.lo[i];m+=w.mi[i];hh+=w.hi[i];c++}c=c||1;cols.push([l/c/w.norm[0],m/c/w.norm[1],hh/c/w.norm[2]])}return cols}
/* one slice's colour: 0 = all bass .. 1 = all highs, mapped red > orange > green > blue/purple; bands are weighted by
   the cube of their level so the strongest one decides (an average of the three looked washed out) */
function sliceHue(l,m,h){const wl=l*l*l*2,wm=m*m*m,wh=h*h*h*1.2,s=wl+wm+wh+1e-6,x=(wm*.5+wh)/s;
  return x<.45?2+x/.45*38:x<.7?40+(x-.45)/.25*90:200+(x-.7)/.3*80}
function paintWave(cv,cols,ex){const dpr=devicePixelRatio||1,Wd=Math.max(1,Math.round(cv.clientWidth*dpr)),Hd=Math.max(1,Math.round(cv.clientHeight*dpr));
  if(cv.width!==Wd)cv.width=Wd;if(cv.height!==Hd)cv.height=Hd;const g=cv.getContext('2d');g.clearRect(0,0,Wd,Hd);const mid=Hd/2,n=cols.length;if(!n)return;
  /* colour from the slices around this one (about 1/100 of the width), so it doesn't flicker slice to slice; height from this slice */
  const r=Math.max(1,Math.round(n/100)),hs=cols.map((_,i)=>{let a=0,b=0,c=0,k=0;for(let j=Math.max(0,i-r);j<=Math.min(n-1,i+r);j++){a+=Math.min(1,cols[j][0]);b+=Math.min(1,cols[j][1]);c+=Math.min(1,cols[j][2]);k++}return sliceHue(a/k,b/k,c/k).toFixed(0)});
  for(let x=0;x<Wd;x++){const i=Math.min(n-1,Math.floor(x/Wd*n)),c=cols[i];const l=Math.min(1,c[0]),m=Math.min(1,c[1]),h=Math.min(1,c[2]);
    const amp=Math.pow(Math.max(l,m*.9,h*.75),ex)*mid*.95;if(amp<.3)continue;const hue=hs[i];
    const gr=g.createLinearGradient(0,mid-amp,0,mid+amp);gr.addColorStop(0,`hsla(${hue},95%,55%,.35)`);gr.addColorStop(.5,`hsl(${hue},100%,62%)`);gr.addColorStop(1,`hsla(${hue},95%,55%,.35)`);
    g.fillStyle=gr;g.fillRect(x,mid-amp,1,amp*2)}}
/* the whole track: from the full-resolution waveform once it has loaded (kept with the track's details, per width),
   else the 120 columns in the list */
function ovCols(t,n){const d=det(t),w=wfOf(t);if(w){if(!d._ovc||d._ovc.n!==n){const c=renorm(wfCols(w,0,durOf(t),n));
    d._ovc={n,c:c.map((r,i)=>r.map((v,k)=>((c[i-1]||r)[k]+v*2+(c[i+1]||r)[k])/4))}}return d._ovc.c}
  const b=t.bands;return b?renorm(b):curveOf(t).map(v=>[v/10,0,0])}
function drawWaves(){document.querySelectorAll('canvas.wfc').forEach(cv=>{const t=T[cv.dataset.t];if(!t)return;const n=Math.max(1,Math.round(cv.clientWidth*(devicePixelRatio||1)));
  if(cv.dataset.z){const w=wfOf(t);if(w)paintWave(cv,wfCols(w,+cv.dataset.a,+cv.dataset.b,n),1.25)}else paintWave(cv,ovCols(t,n),1.5)})}
addEventListener('resize',()=>drawWaves());
function ebars(t,ph,h,seek){const pp=P.pos/durOf(t)*100;
  return `<div class="eb wf" style="height:${h}px" ${seek?'data-seek="1"':''}><canvas class="wfc" data-t="${esc(t.id)}" aria-hidden="true"></canvas>${ph?`<i class="pd" style="width:${pp}%"></i><i class="ph" style="left:${pp}%"></i>`:''}${phz(t)}</div>`}
/* the section of the chosen grid size (4/8/16/32 bars) that the cursor is in, as [start s, end s] */
function zoomRange(t){const ps=secs(t);const i=secAt(t,P.pos);if(ps&&i>=0)return [ps[i].t0,ps[i].t1];const L=S.harm.grid*240/(t.bpm||120);const a=Math.floor(P.pos/L)*L;return [a,Math.min(durOf(t),a+L)]}
/* Next's close-up: the section you picked, else its first section (where it comes in) */
function nzRange(t){const ps=secs(t);const i=U.rsel!=null&&ps&&ps[U.rsel]?U.rsel:0;if(ps&&ps[i])return [ps[i].t0,ps[i].t1];return [0,Math.min(durOf(t),S.harm.grid*240/(t.bpm||120))]}
function zwave(t,a,b,h,seek,head){const w=wfOf(t);
  const sf=phSoft(t),marks=phrases(t).map(bb=>[barTime(t,bb),sf.has(bb)]).filter(([x])=>x>a&&x<b).map(([x,so])=>`<i class="phz${so?' soft':''}" style="left:${(x-a)/(b-a)*100}%"></i>`).join('');
  const bl=[];const d=det(t);if(d)d.bars.forEach(x=>{if(x>a&&x<b)bl.push(`<i class="zbl" style="left:${(x-a)/(b-a)*100}%"></i>`)});
  return `<div class="eb wf zm" style="height:${h}px" ${seek?'data-seek="z"':''}>${w?`<canvas class="wfc" data-t="${esc(t.id)}" data-z="1" data-a="${a}" data-b="${b}" aria-hidden="true"></canvas>`:''}${bl.join('')}${marks}${head||''}</div>`}
function zbars(t,h){const [a,b]=zoomRange(t);U.zr=[a,b];return zwave(t,a,b,h,1,`<i class="ph phz-z" style="left:${(P.pos-a)/(b-a)*100}%"></i>`)}
function nzbars(t,h){const [a,b]=nzRange(t);return zwave(t,a,b,h,0,'')}
const zoomBtn=()=>`<button class="npb ${U.npZoom?'on':''}" data-act="npzoom" aria-label="${U.npZoom?'Hide close-ups':'Show close-ups'}" title="${U.npZoom?'Hide the close-ups':'Show a close-up of the section playing now and of Next\'s section'}">${U.npZoom?ICON.zoomOut:ICON.zoomIn}</button>`;
/* bars in a section, shown on its button: faint when it is the full grid length, white when a phrase change cut it short.
   Left out where the button is too narrow for the number (its tooltip still says the bars), and on a lead-in or tail
   (bars before the first full phrase or after the last one, which aren't a phrase). */
function secN(t,p){if(p.edge)return '';const n=p.b1-p.b0,px=(p.t1-p.t0)/durOf(t)*410,need=String(n).length*6+2;return px<need?'':`<b class="sn${n<S.harm.grid?' cut':''}${px<need+6?' c':''}">${n}</b>`}

/* ---------- suggestions ---------- */
const {camRaw}=DJGScoring;
const SCORER=DJGScoring.makeScorer({trackRating:id=>S.trackRating[id],transRating:(a,b)=>transOf(a,b),tagOn:()=>undefined,tagById:()=>undefined});
const FT=SCORER.FT;
const FSHORT={key:'Key',bpm:'BPM',energy:'Energy',harm:'Harmony',arating:'Mix',trating:'Track'};
const FLABEL={key:'Key',bpm:'BPM',energy:'Energy',harm:'Harmonic match',arating:'A→B rating',trating:'Track rating'};
/* harmonic match, in bars: the longest run where the two tracks, playing together and moving forward bar by bar from any
   drop point, stay green (right key and no chord clash; 70-80 counts partly, 80+ fully, below 70 ends it; quiet bars
   are skipped; up to 64),
   at the chosen grid and key setting. Worked out in the background for every pair of tracks and saved, so here it is
   only looked up: one request per playing track. Until a pair is done the track counts as no match. */
const HV={},hvWait={};const GI={4:0,8:1,16:2,32:3};
function hvRow(id){const r=HV[id];if(r&&(r.complete||Date.now()-r.at<10000))return r;
  if(!hvWait[id]){hvWait[id]=1;API.harmony(id).then(x=>{HV[id]={values:x.values,complete:x.complete,at:Date.now()};
    for(const k in HV)if(k!==id&&!P.route.includes(k))delete HV[k];render()}).catch(()=>{}).finally(()=>delete hvWait[id])}
  return r||null}
function harmAvg(cur,c){if(!cur||!c)return null;const r=hvRow(cur.id);const v=r&&r.values[c.id];if(!v)return null;
  return v[GI[S.harm.grid]*2+(S.harm.mode==='strict'?1:0)]}
/* the slider asks for at least this many green bars: off, 8, 16, 32, 64 */
const HBARS=[0,8,16,32,64];const hMin=f=>HBARS[Math.max(0,Math.min(4,Math.round(f.w/25)))];
FT.harm={label:()=>'Harmonic match',rel:1,step:25,out:f=>'≥'+hMin(f),val:(c,x)=>{const h=harmAvg(x.before[0],c);return h==null?'H –':'H '+Math.round(h)},
  fit:(c,x,f)=>{const h=harmAvg(x.before[0],c);return h==null?0:Math.min(1,h/hMin(f))}};
const score=(x,c)=>SCORER.score(S.filters,x,c);
const ctx=()=>{const t=pCur();return {before:t?[t]:[],after:[]}};
function filtersBlock(){const on=S.filters.filter(f=>f.w>0).length;const ns=!!S.harm.noSame,sp=!!S.harm.showPlayed;
  /* two columns, one row per filter (name, slider, value); "Show played" and "Hide same key" are switches in the header */
  return `<div class="lh lhb" data-act="ftog"><span>Filters</span><span class="sp"></span><button class="swb ${sp?'on':''}" data-act="showpl" role="switch" aria-checked="${sp}" title="Show tracks already played in this set, greyed at the bottom, to play one again"><i></i>Show played</button><button class="swb ${ns?'on':''}" data-act="nosame" role="switch" aria-checked="${ns}" title="Leave out tracks in the playing key"><i></i>Hide same key</button><span class="fsum">${U.fOpen?ICON.chevD:`${on} on ${ICON.chevR}`}</span></div>`+
  (U.fOpen?`<div class="fgrid">${S.filters.map(f=>`<div class="fi ${f.w?'':'off'}"><span>${FSHORT[f.type]}</span><input type="range" min="0" max="100" step="${FT[f.type].step||(FT[f.type].st?20:1)}" value="${f.w}" data-w="${f.id}" aria-label="${FLABEL[f.type]}"><output>${f.w?FT[f.type].out(f):'off'}</output></div>`).join('')}</div>`:'');
}

/* a suggestion row: title and artist, key / BPM / energy with how well each fits, the score, preview */
function rowHTML(t,x,info){const {fs,parts,score:sc}=score(x,t);const pld=P.route.includes(t.id);if(pld)info=info?'Played · '+info:'Played';const show=['key','bpm','energy',...(S.filters.some(f=>f.type==='harm'&&f.w>0)?['harm']:[])];const a=x.before[0];const tr=a?transOf(a.id,t.id):null;const miss=isMissing(t.id);
  const pi=type=>fs.findIndex(f=>f.type===type);
  return `<div class="nr ${P.pick===t.id?'on':''} ${miss?'miss':''} ${pld?'pld':''}" data-act="${miss?'missing':'pick'}" data-id="${t.id}" role="button" tabindex="0">
    <div><span class="t">${esc(t.title)}</span><span class="a">${esc(t.artist)}</span></div>
    <div class="fc-row">${show.map(type=>{const i=pi(type);const p=i>=0?parts[i]:null;return `<span class="fc"><span>${type==='key'?kd(t.cam):type==='bpm'?t.bpm:type==='harm'?FT.harm.val(t,x):'E '+t.energy.toFixed(1)}</span><i>${p!=null?`<b style="width:${p*100}%;background:${scol(p)}"></b>`:''}</i></span>`}).join('')}</div>
    <div class="sc" style="color:${sc==null?'var(--mute)':scol(sc)}">${sc==null?'':Math.round(sc*100)}</div>
    <button class="pv" data-act="preview" data-id="${t.id}" aria-label="Preview" title="Preview">${ICON.play}</button>
    ${tr||info||miss?`<div class="ex">${tr?`<span class="lkb" style="color:var(--star)">A→B ★${tr}</span>`:''}${miss?'<span class="mute">File missing</span>':info?`<span class="mute">${info}</span>`:''}</div>`:''}
  </div>`}
/* every ready track in the chosen folder (or the whole library), best first; the list shows them a page at a time.
   Tracks already played in this set are left out; with "Show played" on they come back greyed, below the rest
   (never the one playing now). Earlier sets don't count: another set is another set. */
function suggestions(){const x=ctx(),t=pCur(),pl=played(),sp=!!S.harm.showPlayed;const q=U.q.trim().toLowerCase();
  const ok=tt=>!pl.has(tt.id)||sp&&tt!==t;const pd=(a,b)=>(pl.has(a.tt.id)?1:0)-(pl.has(b.tt.id)?1:0);
  if(q)return TRACKS.filter(tt=>ready(tt)&&inLib(tt)&&inScope(tt)&&ok(tt)&&(tt.artist+' '+tt.title).toLowerCase().includes(q)).map(tt=>({tt,s:score(x,tt).score})).sort((a,b)=>pd(a,b)||(b.s??-1)-(a.s??-1)||a.tt.title.localeCompare(b.tt.title));
  return TRACKS.filter(tt=>ready(tt)&&inLib(tt)&&inScope(tt)&&ok(tt)&&!isMissing(tt.id)&&!(S.harm.noSame&&t&&tt.cam===t.cam)).map(tt=>({tt,s:score(x,tt).score})).sort((a,b)=>{if(pd(a,b))return pd(a,b);if(a.s==null||!t)return a.tt.title.localeCompare(b.tt.title);
    /* equal scores (e.g. every track past the Harmony minimum): more green bars first */
    return (b.s-a.s)||((harmAvg(x.before[0],b.tt)??-1)-(harmAvg(x.before[0],a.tt)??-1))||a.tt.title.localeCompare(b.tt.title)})}

/* ---------- per-section harmonic matching (harmonic-meshing/score2.js, unchanged) ---------- */
const secs=t=>{const d=det(t);return d?d.phrases[String(S.harm.grid)]||null:null};
function secAt(t,pos){const ps=secs(t);if(!ps||!ps.length)return -1;let i=ps.findIndex(p=>pos>=p.t0&&pos<p.t1);if(i<0)i=pos<ps[0].t0?0:ps.length-1;return i}
/* every section pair of two tracks, all grids, Normal and Strict: worked out by the background process on request
   (a few ms), kept for the last few pairs */
const PS={},psWait={};
function pairS(cur,inc){const k=cur.id+'|'+inc.id;if(PS[k])return PS[k][S.harm.grid]||null;
  if(!psWait[k]){psWait[k]=1;API.pair(cur.id,inc.id).then(x=>{const ks=Object.keys(PS);if(ks.length>=12)delete PS[ks[0]];PS[k]=x;render()}).catch(()=>{}).finally(()=>delete psWait[k])}
  return null}
function meshRow(cur,inc){const a=secs(cur),b=secs(inc);if(!a||!b)return null;const m=pairS(cur,inc);const i=Math.max(0,secAt(cur,P.pos));
  if(!m||!m.s[i]||m.s[i].length!==b.length)return null;return b.map((pb,j)=>({s:m.s[i][j],st:m.st[i][j]}))}
const meshCol=v=>scol((v-40)/50);
const secPos=(t,p)=>`left:${p.t0/durOf(t)*100}%;width:${(p.t1-p.t0)/durOf(t)*100}%`;
const vOf=r=>S.harm.mode==='strict'?r.st:r.s;
/* drums only (agreed 20 Dec 2026): sections with no notes in any bar are marked with grey stripes and "DRUMS" and left
   out of the harmony scores; a section pair with nothing to compare (null from the backend) gets the stripes alone */
const isDrm=(t,j)=>{const d=det(t);const g=d&&d.drums&&d.drums[String(S.harm.grid)];return !!(g&&g[j])};
const DRM_TIP='Drums only: no notes, left out of the harmony scores';
const NN_TIP='No notes to compare (one side is drums only)';
const drmCls=(t,j,nn)=>isDrm(t,j)?' drm':nn?' nn':'';
const drmLbl=(t,j,p)=>isDrm(t,j)&&(p.t1-p.t0)/durOf(t)*410>=62?'<b class="dl">DRUMS</b>':'';   // only where it fits beside the bar count
const drmTip=(t,j,nn)=>isDrm(t,j)?': '+DRM_TIP:nn?': '+NN_TIP:'';
/* Next's sections. Normal: each coloured by how it sits over the section playing now. Click one to pick it (reverse mode). */
function meshIn(cur,inc){const b=secs(inc);if(!b)return '';const rv=U.rsel!=null&&U.rsel<b.length;const row=rv?null:meshRow(cur,inc);if(!rv&&!row)return '';
  return b.map((pb,j)=>{const v=rv?null:vOf(row[j]);const nn=!rv&&v==null;
    return `<span class="${rv?(j===U.rsel?'sel':'off'):''}${drmCls(inc,j,nn)}" data-act="rsec" data-i="${j}" style="${secPos(inc,pb)}${v!=null?`;background:${meshCol(v)}`:''}" title="Bars ${pb.b0+1}–${pb.b1}${v!=null?': '+v:drmTip(inc,j,nn)}">${drmLbl(inc,j,pb)}${secN(inc,pb)}</span>`}).join('')}
/* reverse mode: the picked section of Next against every section of Now playing */
function revRow(cur,inc){const a=secs(cur),b=secs(inc);if(!a||!b||!b[U.rsel])return null;const m=pairS(cur,inc);
  if(!m||m.s.length!==a.length)return null;return a.map((pa,i)=>({s:m.s[i][U.rsel],st:m.st[i][U.rsel]}))}
/* bass clash meter: Now playing's bass against Next's bass (harmony/bassclash.py), for the section playing now against
   the picked section of Next, or else Next as a whole. The strips assume a bass swap (Now playing scored without its
   bass), so this is the one place that says whether the two basslines can run together. Small on purpose. */
function bassMeter(cur,inc){const m=pairS(cur,inc),bm=m&&m.bass;if(!bm)return '';const i=Math.max(0,secAt(cur,P.pos)),b=secs(inc);
  const pk=U.rsel!=null&&b&&U.rsel<b.length;const at=k=>pk?(bm[k][i]||[])[U.rsel]:((bm.w[k][i]||[])[0]);
  const v=at('b');if(v==null)return '';const a=DJGScoring.bassMeter(v,at('bp'));
  const tip=`Both basslines together: ${v} (40 red, 90 green), for the section playing now against ${pk?'the picked section of Next':'Next as a whole'}. The coloured sections assume you swap the basses.`;
  return `<div class="bassm" title="${tip}"><span class="bl">Bass</span><span class="bmv" style="background:${meshCol(a.v)}">${a.v}</span>${a.notes?`<span class="bmn">${a.notes}</span>`:''}</div>`}
function gridNow(t){const ps=secs(t);const ph=`<i class="ph" style="left:${P.pos/durOf(t)*100}%"></i>`;if(!ps)return ph;const i=secAt(t,P.pos);
  const pk=P.pick?T[P.pick]:null;const rv=U.rsel!=null&&pk?revRow(t,pk):null;
  return ps.map((p,j)=>{const v=rv?vOf(rv[j]):null;const nn=!!rv&&v==null;return `<span class="${rv?'':j<i?'old':''} ${j===i?'now':''}${drmCls(t,j,nn)}" style="${secPos(t,p)}${v!=null?`;background:${meshCol(v)}`:''}" title="Bars ${p.b0+1}–${p.b1}${v!=null?': '+v:drmTip(t,j,nn)}">${drmLbl(t,j,p)}${secN(t,p)}</span>`}).join('')+ph}
function nextPhrase(t){const sf=phSoft(t),nx=phrases(t).find(b=>!sf.has(b)&&barTime(t,b)>P.pos+.05);return nx==null?null:{bar:nx,sec:barTime(t,nx)-P.pos}}
function phraseShort(t){const n=nextPhrase(t);return n?`Phrase in ${fmt(n.sec)}`:'Last phrase'}
const timeHTML=t=>`<b>${fmt(P.pos)}</b><small>-${fmt(Math.max(0,durOf(t)-P.pos))}</small>`;
const npBtn=()=>`<button class="npb" data-act="pause" aria-label="${P.playing?'Stop':'Play from here'}" title="${P.playing?'Stop':'Play from here'}">${P.playing?ICON.stop:ICON.play}</button>`;
const meta=x=>`${esc(x.artist)} · ${kd(x.cam)} · ${x.bpm}${bpmQ(x)} BPM · E ${x.energy.toFixed(1)}`;

/* ---------- Play ---------- */
function playHTML(){const t=pCur(),pk=P.pick?T[P.pick]:null;const pv=P.route.length>1?T[P.route[P.route.length-2]]:null;const kf=t&&pk?camRaw(t.cam,pk.cam):null;const ea=U.armed==='endset';
  let h='';
  if(RES)h+=`<div class="resume"><b>A set was still running when the app closed</b><span class="mute">${RES.route.length} track${RES.route.length===1?'':'s'} · last: ${esc(T[RES.route[RES.route.length-1]].title)}</span><div class="row"><button class="pri" data-act="resume">Resume</button><button class="ghost" data-act="resend">End it</button></div></div>`;
  h+=`<div class="blk now"><div class="hd"><span class="tg">Now</span><span class="tt">${t?esc(t.title):'<span class="mute">Pick a first track below</span>'}</span><span class="sp"></span><span class="tm">${t?timeHTML(t):''}</span></div>
    ${t?`<div class="mt2"><span class="mtx">${meta(t)}</span>${P.route.length>1?`<span class="sp"></span><span class="mtr">${P.route.length-1} before</span>`:''}</div>${ebars(t,1,30,1)}<div class="mesh gridn ${U.rsel!=null&&P.pick?'rv':''}" id="gnow" data-seek="1">${gridNow(t)}</div>${U.npZoom?zbars(t,40):''}
    <div class="ctl">${npBtn()}${zoomBtn()}<span id="nphr">${phraseShort(t)}</span><span class="sp"></span><span class="rp"><span class="rl">Track</span>${starsHTML(S.trackRating[t.id]||0,`data-act="rate" data-t="${t.id}"`,'Your rating of this track')}</span>${pv?`<span class="rsep"></span><span class="rp"><span class="rl" title="Mix from ${esc(pv.title)} → ${esc(t.title)}">Mix</span>${starsHTML(transOf(pv.id,t.id)||0,`data-act="rate" data-a="${pv.id}" data-b="${t.id}"`,'Your rating of the mix from '+esc(pv.title)+' into this track')}</span>`:''}</div>`:''}</div>`;
  const pks=U.rsel!=null&&pk&&secs(pk)&&secs(pk)[U.rsel];
  h+=`<div class="blk nxt"><div class="hd"><span class="tg">Next</span><span class="tt">${pk?esc(pk.title):'<span class="mute">Pick from the list</span>'}</span><span class="sp"></span>${kf!=null?`<span class="kf" style="color:${scol(kf)}">${kd(t.cam)} → ${kd(pk.cam)} · ${kf>=.85?'fits':kf>=.5?'workable':'clashes'}</span>`:''}</div>
    ${pk?`<div class="mt2"><span class="mtx">${meta(pk)}</span><span class="sp"></span>${pks?`<span class="mtr">bars ${pks.b0+1}–${pks.b1}</span>`:''}${t?bassMeter(t,pk):''}</div>${ebars(pk,0,30,0)}`:''}${t&&pk?`<div class="mesh nx ${U.rsel!=null?'rv':''}" id="mesh">${meshIn(t,pk)}</div>`:''}${pk&&U.npZoom?nzbars(pk,40):''}
    <div class="act">${P.hist.length?`<button class="undo" data-act="undo" title="Put ${esc(pv?.title||'')} back as Now playing">${ICON.undo} Undo</button>`:''}<button class="pri mixin" ${pk?`data-act="mix" title="${esc(pk.title)}"`:'disabled'}>${t?'Mix in':'Start'}</button>${live()?`<button class="${ea?'armd':'ghost'} endb" data-act="endset" data-arm="endset">${ea?'End set?':'End set'}</button>`:''}</div></div>`;
  h+=`<div class="hset"><span>Grid</span><span class="seg">${[4,8,16,32].map(n=>`<button data-act="grid" data-v="${n}" aria-pressed="${S.harm.grid===n}">${n}</button>`).join('')}</span><span>bars</span><span class="sp"></span><span>Key</span><span class="seg">${['normal','strict'].map(m=>`<button data-act="hmode" data-v="${m}" aria-pressed="${S.harm.mode===m}">${m[0].toUpperCase()+m.slice(1)}</button>`).join('')}</span></div>`;
  h+=`<div class="nxs">${scopeSel()}<input id="q" type="search" placeholder="Search" value="${esc(U.q)}" aria-label="Search your library"></div>`+filtersBlock();
  h+=`<div id="list">${listHTML()}</div>`;
  return h}
/* a themed drop-down in place of the native <select> (which draws in the system's light style on macOS).
   opts: [{v,l,d}] value, label, indent depth. Open state lives in U.dd so it survives re-renders; the chosen value is in data-v. */
function ddHTML(id,cur,opts,aria,title){const sel=opts.find(o=>o.v===cur)||opts[0];const open=U.dd===id;
  return `<span class="dd${open?' open':''}" id="${id}" data-v="${esc(sel.v)}"><button type="button" class="ddb" data-act="dd" data-dd="${id}" aria-haspopup="listbox" aria-expanded="${open}" aria-label="${esc(aria)}" title="${esc(title||aria)}"><span class="ddt">${esc(sel.l)}</span>${ICON.chevD}</button>`+
    (open?`<div class="ddl" role="listbox" aria-label="${esc(aria)}">${opts.map(o=>`<button type="button" role="option" class="ddo" data-act="ddpick" data-dd="${id}" data-v="${esc(o.v)}" aria-selected="${o.v===sel.v}" style="padding-left:${10+(o.d||0)*14}px" title="${esc(o.l)}">${esc(o.l)}</button>`).join('')}</div>`:'')+'</span>'}
function ddPick(id,v){if(id==='scope')setScope(v||null);else U.ddv[id]=v}
function ddFocus(id,sel){queueMicrotask(()=>{const r=$('#'+id);if(!r)return;const b=sel?r.querySelector('.ddo[aria-selected="true"]')||r.querySelector('.ddo'):r.querySelector('.ddb');if(b){b.focus();if(sel)b.scrollIntoView({block:'nearest'})}})}
/* which part of the library the list and the search look in: all tracks, or a folder (with its subfolders) */
function scopeSel(){const tr=tree();const o=[{v:'',l:`All tracks (${libTracks().length})`,d:0}];const add=(n,d)=>{o.push({v:n.path,l:`${n.name} (${n.ids.size})`,d});n.kids.forEach(k=>add(k,d+1))};tr.roots.forEach(r=>add(r,0));
  return ddHTML('scope',S.scope||'',o,'Look in','Look in all tracks or one folder')}
/* the list, a page at a time: more come in as you scroll down */
function listHTML(){const x=ctx();const rows=suggestions();const n=U.sugN||PAGE;
  if(!rows.length)return `<div class="pad small mute">${U.q?'No match.':!libTracks().length?'No music yet. Add a folder in Library.':scopeNode()?'Nothing ready in this folder yet.':'Waiting for analysis.'}</div>`;
  return rows.slice(0,n).map(({tt})=>rowHTML(tt,x,'')).join('')+(rows.length>n?`<button class="ghost more" data-act="sugmore">Show more · ${rows.length-n} left</button>`:`<div class="pad small mute lend">${rows.length} track${rows.length===1?'':'s'}</div>`)}
function moreRows(){U.sugN=(U.sugN||PAGE)+PAGE*2;const l=$('#list');if(l)l.innerHTML=listHTML()}

/* ---------- Sets ---------- */
function setsHTML(){if(!S.sets.length)return '<div class="pad mute">No sets yet. A set is recorded as you play.</div>';
  return S.sets.map(s=>{const open=U.open[s.id];const cur=P.set===s.id;
    return `<div class="li one" data-act="setopen" data-id="${s.id}"><span class="tw">${open?ICON.chevD:ICON.chevR}</span><span class="nm">${fmtT(s.at)}</span><span class="ct">${cur?'<span class="playing">playing</span>':s.tracks.length+(s.tracks.length===1?' track':' tracks')}</span>${cur?'':minus('setdel','Delete set',`data-id="${s.id}"`)}</div>`+
      (open?`<ol class="setl">${s.tracks.map((id,i)=>{const t=T[id];return `<li><span class="n">${i+1}</span>${t?`<span class="t">${esc(t.title)}</span> <span class="a">${esc(t.artist)}</span>`:'<span class="mute">Removed track</span>'}</li>`}).join('')}</ol>`:'')}).join('')}

/* ---------- Library ---------- */
/* a folder row: open it to see its subfolders, click it to list only its tracks, − removes it (a linked folder) or
   leaves it out (a subfolder; Include brings it back). Files on disk are never touched. */
function folderRows(n,d){const has=n.kids.length,open=U.fo[n.path],sel=U.libDir===n.path;const pa=`data-p="${esc(n.path)}"`;
  const ex=n.root?S.excluded.filter(e=>e.startsWith(n.path.replace(/\/$/,'')+'/')):[];
  let h=`<div class="li fo ${sel?'sel':''}" style="padding-left:${6+d*16}px" data-act="libdir" ${pa} title="${esc(n.path)}"><span class="tw" ${has||ex.length?`data-act="fopen" ${pa}`:''}>${has||ex.length?(open?ICON.chevD:ICON.chevR):''}</span><span class="nm">${esc(n.name)}</span><span class="ct">${n.ids.size}</span>${
    n.root?minus('fdel','Remove this folder from the library (the files stay on disk)',pa,'Remove?'):minus('fout','Leave this folder out of the library (the files stay on disk)',pa,'Leave out?')}</div>`;
  if(open){n.kids.forEach(k=>h+=folderRows(k,d+1));
    ex.forEach(e=>h+=`<div class="li fo out" style="padding-left:${6+(d+1)*16}px" title="${esc(e)}"><span class="tw"></span><span class="nm">${esc(e.slice(n.path.replace(/\/$/,'').length+1))}</span><span class="ct">left out</span><button class="ghost small" data-act="fin" ${`data-p="${esc(e)}"`}>Include</button></div>`)}
  return h}
function libHTML(){const q=U.libQ.trim().toLowerCase();const tr=tree();const dn=U.libDir?tr.N[U.libDir]:null;if(!dn)U.libDir=null;
  const rows=TRACKS.filter(t=>inLib(t)&&(!dn||dn.ids.has(t.id))&&(!q||(t.artist+' '+t.title).toLowerCase().includes(q))).sort((a,b)=>(a.artist+a.title).localeCompare(b.artist+b.title));
  return `<div class="sh"><span>Folders</span><span class="sp"></span><button class="ghost small" data-act="rescan" title="Look for new, moved or removed files">Rescan</button><button class="add" data-act="addfolder" aria-label="Add a music folder" title="Add a music folder">${ICON.plus}</button></div>
  ${tr.roots.map(r=>folderRows(r,0)).join('')||'<div class="small mute">Add the folder your music is in.</div>'}
  <div class="sh"><span>Tracks${dn?` in ${esc(dn.name)}`:''}</span>${dn?`<button class="ghost small" data-act="libdir" data-p="${esc(dn.path)}" title="Show all tracks">All</button>`:''}<span class="sp"></span><span class="ct">${rows.length}</span></div><input id="libQ" type="search" placeholder="Search" value="${esc(U.libQ)}" aria-label="Search tracks" style="width:100%">
  <div class="lib">${rows.slice(0,U.libN||200).map(t=>`<div class="lr ${isMissing(t.id)?'miss':''} ${U.libOpen===t.id?'open':''}" data-act="libopen" data-id="${t.id}"><div class="ln"><span class="t">${esc(t.title)}</span><span class="a">${esc(t.artist)}</span></div>
    <span class="lm">${ready(t)?`${kd(t.cam)} · ${t.bpm}${bpmQ(t)} · E ${t.energy.toFixed(1)}${t.edited?' · <span class="edf">edited</span>':''}`:t.failed?'failed':'waiting'}</span>${isMissing(t.id)?`<button class="small" data-act="relink" data-id="${t.id}">Relink</button>`:starsHTML(S.trackRating[t.id]||0,`data-act="rate" data-t="${t.id}"`,'Your rating')}</div>${U.libOpen===t.id&&ready(t)?editForm(t):''}`).join('')}
  ${rows.length>(U.libN||200)?`<button class="ghost" data-act="more" style="width:100%">Show more</button>`:''}</div>`}

/* correcting the analysis: your values are used everywhere; the analysed ones are kept */
function editForm(t){const o=t._orig;return `<div class="edf2"><label>Key ${ddHTML('edCam',U.ddv.edCam??t.cam,Object.keys(CAMK).sort((a,b)=>parseInt(a)-parseInt(b)||a.localeCompare(b)).map(k=>({v:k,l:kd(k)})),'Key')}</label><label>BPM <input id="edBpm" type="number" step="0.1" value="${t.bpm}"></label><label>Energy <input id="edEn" type="number" step="0.1" min="0" max="10" value="${t.energy.toFixed(1)}"></label>
  ${t.edited&&o?`<span class="small mute">Analysed: ${kd(o.cam)} · ${o.bpm} · E ${o.energy.toFixed(1)}</span>`:''}<div class="row"><button class="pri" data-act="editsave" data-id="${t.id}">Save</button>${t.edited?`<button class="ghost" data-act="editreset" data-id="${t.id}">Use analysed</button>`:''}<span class="sp"></span><button class="ghost" data-act="libopen" data-id="${t.id}">Cancel</button></div></div>`}
/* ---------- the "?" layer ---------- */
const HELP=[
  ['.blk.now','Now playing','Click or drag the waveform to move. ▶ plays from there. Colour: red-orange bass and kicks, yellow-green mids, blue-purple highs. Yellow marks: phrase changes (fainter dashed: a subtle change, the harmony or a layer, with little change in level). Numbers: bars in each section, white when a phrase change cuts it short. The close-up below shows the section playing now. Stars: your rating of the track and of the mix into it.'],
  ['.blk.nxt','Next','Its sections show how each sits over the section playing now, with Now playing\'s bass cut as in a bass swap: how much of the time it fits, wherever in the section you drop it. Green: right key and no chord clashes; yellow: right key, chords clash; red: wrong key. Click a section to see instead where it fits on Now playing; click it again to go back. The close-up shows the picked section, or else where it comes in.'],
  ['.bassm','Bass vs bass','How Now playing\'s bass and Next\'s bass sound together, if you let them cross: green, they can run together for a while; red, swap them quickly. Clashing notes are shown when it isn\'t green. It follows the section playing now, against the section of Next you picked or else all of Next.'],
  ['#anaSt','Library','How many tracks you have. While it works: the scan, the analysis (done/total) or the harmony matching (%).'],
  ['#keyB','Key notation','Camelot (8A, as in Mixed In Key and rekordbox) or Open Key (1m, as in Traktor). Same keys, only the labels change.'],
  ['.hset','Harmonic matching','Section length in bars, and how strict the key match is.'],
  ['.fgrid','Filters','Each slider is what you want; far left switches it off. Harmony: at least this many bars in a row where the two tracks, played together from any drop point, stay green bar by bar: right key and no chord clashes (H on each row: their longest green stretch, up to 64). Tracks past the minimum are ranked by H. Mix and Track: your stars. Hide same key: leave out tracks in the playing key. Show played: tracks already played in this set come back, greyed at the bottom, so you can play one again (off: they are left out).'],
  ['#scope','Look in','All tracks, or one folder with its subfolders. The list and the search only show tracks from here. Scroll down for more.'],
  ['#list .nr','Suggestion','Score 0 to 100 from your filters. ▶ previews it.'],
  ['#pv','Preview','What you are previewing, separate from the set.','up'],
];
function drawHelp(){const h=$('#help');h.classList.toggle('on',!!U.help);if(!U.help){h.innerHTML='';return}let out='';const W=innerWidth,H=innerHeight,top0=$('#main').getBoundingClientRect().top;h.style.top=top0+'px';
  HELP.forEach(([sel,t,txt,pl])=>{const el=[...document.querySelectorAll(sel)].find(e=>e.offsetParent!==null&&e.getBoundingClientRect().width>0);if(!el)return;const r=el.getBoundingClientRect();if(r.bottom<top0||r.top>H)return;
    const top=Math.max(r.top,top0)-top0,mw=Math.min(280,W-24);const lx=Math.max(8,Math.min(r.left+10,W-mw-10));
    const pos=pl==='up'?`bottom:${H-r.top+6}px`:`top:${top+8}px`;
    out+=`<div class="hb" style="left:${r.left+2}px;top:${top+2}px;width:${r.width-4}px;height:${Math.min(r.bottom,H)-Math.max(r.top,top0)-4}px"></div><div class="hl" style="left:${lx}px;${pos};max-width:${mw}px"><b>${t}</b>${txt}</div>`});
  h.innerHTML=out;
  /* labels must not cover each other: move a later one clear of the ones placed before it */
  const ls=[...h.querySelectorAll('.hl')];ls.forEach((l,i)=>{for(let j=0;j<i;j++){const r=l.getBoundingClientRect(),q=ls[j].getBoundingClientRect();
    if(r.left<q.right&&q.left<r.right&&r.top<q.bottom&&q.top<r.bottom){if(l.style.bottom){l.style.bottom='';l.style.top=(q.top-top0-r.height-6)+'px'}else l.style.top=(q.bottom-top0+6)+'px'}}})}
addEventListener('resize',()=>{if(U.help)drawHelp()});

/* ---------- render ---------- */
function render(){if(U.drag){U.pend=true;return}queueMicrotask(()=>{if(U.help)drawHelp()});
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-selected',b.dataset.tab===U.tab));
  const pb=$('#pinB');if(!pb.firstChild)pb.innerHTML=ICON.pin;pb.classList.toggle('on',S.ontop);
  const kb=$('#keyB');kb.innerHTML=`<span${S.keyfmt!=='open'?' class="on"':''}>8A</span><span${S.keyfmt==='open'?' class="on"':''}>1m</span>`;
  const m=$('#main');const st=m.scrollTop,ls=$('#list')?.scrollTop||0;m.classList.toggle('playv',U.tab==='play');
  m.innerHTML=U.tab==='play'?playHTML():U.tab==='sets'?`<div class="pad">${setsHTML()}</div>`:`<div class="pad">${libHTML()}</div>`;
  m.scrollTop=st;const l=$('#list');if(l)l.scrollTop=ls;drawWaves();savLive();statusLine()}
function statusLine(){const st=STATUS||{};const el=$('#anaSt');if(!el)return;const lt=libTracks(),n=lt.length,a=lt.filter(t=>t.analysed).length;
  /* short, to fit the one-line header; the tooltip and the "?" layer say what it is */
  el.textContent=st.phase==='scanning'?`${st.scan_done||0}/${st.scan_total||'…'}`:st.phase==='analysing'?`${st.done}/${st.total}`:st.phase==='harmony'&&st.harm_total?`${Math.floor(100*st.harm_done/st.harm_total)}%`:!n?'':a<n?`${a}/${n}`:`${n}`;
  el.classList.toggle('busy',['scanning','analysing','harmony'].includes(st.phase));
  el.title=st.phase==='scanning'?'Scanning your folders':st.phase==='analysing'?`Analysing ${st.done} of ${st.total}, ${st.workers} at a time`:st.phase==='harmony'?'Working out how well every pair of tracks fits harmonically (once; new tracks add their own)':!n?'No music yet':a<n?`${a} of ${n} tracks analysed`:`${n} tracks`}

/* ---------- the set: recorded as you play, kept until you delete it ---------- */
let RES=null,liveTimer=0;
function savLive(){if(RES||liveTimer)return;liveTimer=setTimeout(()=>{liveTimer=0;API.call('set_setting',{key:'live',value:live()?{P:{set:P.set,route:P.route,pick:P.pick,pos:P.pos,hist:P.hist},at:now()}:null})},1000)}
function syncSet(){const s=S.sets.find(x=>x.id===P.set);if(!s)return;s.tracks=[...P.route];clearTimeout(syncSet.h);
  syncSet.h=setTimeout(()=>{const ids=s.tracks.map((_,i)=>s.id+'n'+i);API.call('sync_graph',{id:s.id,name:'Set '+fmtT(s.at),kind:'set',meta:{at:s.at},nodes:s.tracks.map((t,i)=>({id:ids[i],track:t})),links:ids.slice(1).map((id,i)=>[ids[i],id])})},250)}
function endSet(){npStop();P.set=null;P.route=[];P.pick=null;P.pos=0;P.hist=[];API.call('set_setting',{key:'live',value:null})}

/* ---------- events ---------- */
document.addEventListener('click',e=>{
  if(U.dd&&!e.target.closest('#'+U.dd)){U.dd=null;if(!e.target.closest('[data-act]')){render();return}}
  const el=e.target.closest('[data-act]');if(!el)return;const d=el.dataset,a=d.act;
  if(d.arm){if(U.armed!==d.arm){U.armed=d.arm;clearTimeout(U.armT);U.armT=setTimeout(()=>{U.armed=null;render()},3000);render();e.stopPropagation();return}U.armed=null}
  else if(U.armed){U.armed=null}
  switch(a){
    case 'tab':U.tab=d.tab;break;
    case 'addfolder':pickFolder().then(p=>{if(p)API.call('add_folder',{path:p}).then(r=>{if(r){toast(r.included?'Included again. Scanning in the background.':'Added. Scanning and analysing in the background.');reload()}})});return;
    case 'fdel':API.call('remove_folder',{path:d.p}).then(r=>{if(r){if(S.scope&&(S.scope+'/').startsWith(d.p.replace(/\/$/,'')+'/'))setScope(null);toast(`Removed ${baseName(d.p)}. ${r.files} file${r.files===1?'':'s'} left the library; nothing was deleted from disk.`);reload()}});return;
    case 'fout':API.call('remove_folder',{path:d.p}).then(r=>{if(r){if(S.scope&&(S.scope+'/').startsWith(d.p+'/'))setScope(null);toast(`Left out ${baseName(d.p)}. Include it again under its folder.`);reload()}});return;
    case 'fin':API.call('include_folder',{path:d.p}).then(r=>{if(r!==undefined){toast('Included again. Scanning in the background.');reload()}});return;
    case 'fopen':e.stopPropagation();U.fo[d.p]=!U.fo[d.p];break;
    case 'libdir':U.libDir=U.libDir===d.p?null:d.p;U.libN=0;break;
    case 'sugmore':moreRows();return;
    case 'rescan':API.call('rescan',{});toast('Scanning your folders.');return;
    case 'relink':pickFile().then(p=>{if(p)API.call('relink',{track:d.id,path:p}).then(r=>{if(r!==undefined){toast('Relinked.');poll()}})});return;
    case 'more':U.libN=(U.libN||200)+200;break;
    case 'libopen':if(e.target.closest('.edf2')&&!e.target.closest('button'))return;U.libOpen=U.libOpen===d.id?null:d.id;delete U.ddv.edCam;break;
    case 'dd':{const o=U.dd!==d.dd;U.dd=o?d.dd:null;render();ddFocus(d.dd,o);return}
    case 'ddpick':U.dd=null;ddPick(d.dd,d.v);render();ddFocus(d.dd,false);return;
    case 'editsave':{const t=T[d.id];const cam=$('#edCam').dataset.v,bpm=+$('#edBpm').value,en=+$('#edEn').value;if(!(bpm>40&&bpm<250)||!(en>=0&&en<=10)){toast('BPM 40–250, energy 0–10.');return}
      if(!t._orig)t._orig={cam:t.cam,key:t.key,bpm:t.bpm,energy:t.energy};Object.assign(t,{cam,key:CAMK[cam],bpm,energy:en});const o=t._orig;t.edited=cam!==o.cam||bpm!==o.bpm||en!==o.energy;t.edit=t.edited?{camelot:cam!==o.cam?cam:null,bpm:bpm!==o.bpm?bpm:null,energy:en!==o.energy?en:null}:null;
      API.call('set_track_edit',{track:t.id,camelot:cam!==o.cam?cam:null,bpm:bpm!==o.bpm?bpm:null,energy:en!==o.energy?en:null});U.libOpen=null;delete U.ddv.edCam;toast('Saved. Your values are used everywhere.');break}
    case 'editreset':{const t=T[d.id];if(t._orig)Object.assign(t,t._orig);t.edited=false;t.edit=null;API.call('set_track_edit',{track:t.id});U.libOpen=null;delete U.ddv.edCam;break}
    case 'rate':{const r=+d.r;if(d.t){const id=d.t;S.trackRating[id]=S.trackRating[id]===r?undefined:r;API.call('set_track_rating',{track:id,rating:S.trackRating[id]??null})}
      else{const k=tk(d.a,d.b);const v=S.trans[k]===r?null:r;if(v)S.trans[k]=v;else delete S.trans[k];API.call('set_transition_rating',{a:d.a,b:d.b,rating:v})}break}
    case 'ftog':U.fOpen=!U.fOpen;break;
    case 'nosame':S.harm.noSame=!S.harm.noSame;saveHarm();break;
    case 'showpl':S.harm.showPlayed=!S.harm.showPlayed;U.sugN=0;saveHarm();break;
    case 'grid':S.harm.grid=+d.v;U.rsel=null;U.lastPh=null;saveHarm();break;
    case 'hmode':S.harm.mode=d.v;U.lastPh=null;saveHarm();break;
    case 'pick':P.pick=P.pick===d.id?null:d.id;U.rsel=null;break;
    case 'rsec':U.rsel=U.rsel===+d.i?null:+d.i;U.lastPh=null;break;
    case 'missing':toast('That file is missing. Relink it in Library.');return;
    case 'mix':{if(!P.pick)return;U.sugN=0;if(!P.set){const s={id:nid('S'),at:now(),tracks:[]};S.sets.unshift(s);P.set=s.id}
      if(P.route.length)P.hist.push({pick:P.pick,pos:P.pos});P.route.push(P.pick);P.pick=null;U.rsel=null;P.pos=0;npStop();syncSet();U.q='';break}
    case 'undo':{const h=P.hist.pop();if(!h)return;npStop();const last=P.route.pop();P.pick=h.pick;P.pos=h.pos;syncSet();toast('Undid the mix. '+T[last].title+' is Next again.');break}
    case 'endset':{const n=P.route.length;endSet();toast(n?'Set ended. It is kept under Sets.':'Set ended.');break}
    case 'resume':{Object.assign(P,RES,{playing:false,hist:RES.hist||[]});if(!S.sets.some(s=>s.id===P.set))P.set=null;RES=null;toast('Resumed at '+fmt(P.pos)+'. Press ▶ when you are ready.');break}
    case 'resend':RES=null;API.call('set_setting',{key:'live',value:null});break;
    case 'setopen':U.open[d.id]=!U.open[d.id];break;
    case 'setdel':S.sets=S.sets.filter(s=>s.id!==d.id);API.call('delete_graph',{id:d.id});break;
    case 'help':U.help=!U.help;$('#helpB').classList.toggle('on',U.help);drawHelp();return;
    case 'keyfmt':S.keyfmt=S.keyfmt==='open'?'camelot':'open';API.call('set_setting',{key:'keyfmt',value:S.keyfmt});break;
    case 'pin':S.ontop=!S.ontop;winOnTop(S.ontop);API.call('set_setting',{key:'ontop',value:S.ontop});break;
    case 'pause':npToggle();break;
    case 'npzoom':U.npZoom=!U.npZoom;break;
    case 'preview':e.stopPropagation();preview(d.id);return;
    default:return;
  }
  render();
});
document.addEventListener('keydown',e=>{if((e.key==='Enter'||e.key===' ')&&e.target.matches('.nr,.li')){e.preventDefault();e.target.click()}});
/* drop-down keys: arrows open it and move through the options, Escape or Tab closes it */
document.addEventListener('keydown',e=>{const r=e.target.closest&&e.target.closest('.dd');if(!r)return;const id=r.id,k=e.key;
  if(!U.dd&&(k==='ArrowDown'||k==='ArrowUp')&&e.target.matches('.ddb')){e.preventDefault();U.dd=id;render();ddFocus(id,true);return}
  if(U.dd!==id)return;
  if(k==='Escape'){e.preventDefault();U.dd=null;render();ddFocus(id,false)}
  else if(k==='Tab'){U.dd=null;render()}
  else if(k==='ArrowDown'||k==='ArrowUp'||k==='Home'||k==='End'){e.preventDefault();const os=[...r.querySelectorAll('.ddo')];let i=os.indexOf(document.activeElement);
    i=k==='Home'?0:k==='End'?os.length-1:Math.max(0,Math.min(os.length-1,i+(k==='ArrowDown'?1:-1)));os[i]?.focus();os[i]?.scrollIntoView({block:'nearest'})}});
/* no redraw while a slider is held, so the slider can't be pulled out from under the mouse */
document.addEventListener('pointerdown',e=>{if(e.target.matches('input[type=range]'))U.drag=true},true);
document.addEventListener('pointerup',()=>{if(U.drag){U.drag=false;if(U.pend){U.pend=false;render()}}},true);
document.addEventListener('input',e=>{const t=e.target;
  if(t.id==='q'){U.q=t.value;U.sugN=0;const l=$('#list');l.innerHTML=listHTML();l.scrollTop=0}
  else if(t.id==='libQ'){U.libQ=t.value;const p=t.selectionStart;render();const n=$('#libQ');n.focus();n.setSelectionRange(p,p)}
  else if(t.dataset.w){const f=S.filters.find(f=>f.id===t.dataset.w);f.w=+t.value;t.nextElementSibling.value=f.w?FT[f.type].out(f):'off';t.parentElement.classList.toggle('off',!f.w);saveFilters();U.pend=true}
});

function setScope(p){S.scope=p;U.sugN=0;API.call('set_setting',{key:'scope',value:p})}
/* the Play list fills in as you scroll to its end */
/* the Play list scrolls on its own (the analysis above stays put); load more rows near its end. Scroll doesn't bubble, so listen in the capture phase: #list is rebuilt on every render */
$('#main').addEventListener('scroll',e=>{const l=e.target;if(U.tab==='play'&&l.id==='list'&&l.scrollTop+l.clientHeight>l.scrollHeight-300&&$('#list .more'))moreRows()},{passive:true,capture:true});
/* after a folder change: the whole library again */
async function reload(){try{const st=await API.state();loadTracks(st,false)}catch(e){return}render()}

/* preview plays the track's audio (served by the backend) */
let pvT=null,pvRaf=0;const AUD=new Audio();AUD.preload='auto';
const pvIdle=()=>{pvT=null;cancelAnimationFrame(pvRaf);$('#pv').innerHTML='<span>Preview: nothing playing</span>'};
AUD.addEventListener('ended',()=>{if(pvT)pvIdle()});
AUD.addEventListener('error',()=>{if(pvT){toast('Could not play this file.');pvIdle()}});
function preview(id){const t=T[id];cancelAnimationFrame(pvRaf);
  if(pvT===id){AUD.pause();pvIdle();return}
  if(isMissing(id)){toast('That file is missing. Relink it in Library.');return}
  if(P.playing){npStop();render()}pvT=id;AUD.src=API.audioURL(id);AUD.currentTime=0;AUD.play().catch(()=>{});
  $('#pv').innerHTML=`<button class="npb" data-act="preview" data-id="${id}" aria-label="Stop">${ICON.stop}</button><span class="pvn"><b>${esc(t.title)}</b> ${esc(t.artist)}</span><canvas id="pvc"></canvas><span id="pvTime"></span>`;
  const cv=$('#pvc'),dpr=devicePixelRatio||1;cv.width=cv.clientWidth*dpr;cv.height=cv.clientHeight*dpr;const cx=cv.getContext('2d');const curve=curveOf(t);
  (function fr(){const dur=AUD.duration||durOf(t),el=AUD.currentTime||0;const w=cv.width,h=cv.height;cx.clearRect(0,0,w,h);
    curve.forEach((v,i)=>{const x=i/curve.length*w;cx.fillStyle=(i/curve.length<el/dur)?'#bbb':'#444';const bh=v/10*h;cx.fillRect(x,h-bh,w/curve.length-1,bh)});
    $('#pvTime').textContent=`${fmt(el)} / ${fmt(dur)}`;pvRaf=requestAnimationFrame(fr)})()}

/* Now playing is a cursor you move by clicking or dragging its waveform; ▶ plays the real audio from the cursor and
   the cursor follows it; ■ stops. Only one sound plays at a time (this or the preview). */
const NPA=new Audio();NPA.preload='auto';let npId=null;
NPA.addEventListener('ended',()=>{P.playing=false;render()});
NPA.addEventListener('error',()=>{if(P.playing){P.playing=false;toast('Could not play this file.');render()}});
function npStop(){NPA.pause();P.playing=false}
function npToggle(){const t=pCur();if(!t)return;if(P.playing){npStop();savLive();return}
  if(isMissing(t.id)){toast('That file is missing. Relink it in Library.');return}
  if(pvT){AUD.pause();pvIdle()}
  if(npId!==t.id){npId=t.id;NPA.src=API.audioURL(t.id)}const go=()=>{try{NPA.currentTime=P.pos}catch(e){}NPA.play().catch(()=>{P.playing=false;render()})};
  if(NPA.readyState>=1)go();else NPA.addEventListener('loadedmetadata',go,{once:true});P.playing=true}
let lvT=0;setInterval(()=>{if(!P.playing)return;const t=pCur();if(!t)return;P.pos=Math.min(durOf(t),NPA.currentTime||P.pos);if(++lvT%5===0)savLive();tickUI()},200);
let seekEl=null;
function seekTo(e){const r=seekEl.getBoundingClientRect();const t=pCur();if(!t)return;const f=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width));
  const [a,b]=seekEl.dataset.seek==='z'?(U.zr||zoomRange(t)):[0,durOf(t)];P.pos=a+f*(b-a);if(P.playing){try{NPA.currentTime=P.pos}catch(_){}}tickUI()}
document.addEventListener('pointerdown',e=>{const el=e.target.closest('[data-seek]');if(!el||!live())return;seekEl=el;el.setPointerCapture?.(e.pointerId);seekTo(e);e.preventDefault()});
document.addEventListener('pointermove',e=>{if(seekEl)seekTo(e)});
document.addEventListener('pointerup',()=>{if(seekEl){seekEl=null;savLive();if(U.npZoom)render()}});
function tickUI(){const t=pCur();if(!t||U.tab!=='play')return;
  /* zoomed: once the section the cursor is in is not the one on screen (U.zr, kept by zbars), draw it. This used to
     test the cursor against zoomRange(), which is always the cursor's own section, so the view never moved on. */
  if(U.npZoom){const z=zoomRange(t),[a,b]=U.zr||z;if(z[0]!==a||z[1]!==b){render();return}document.querySelectorAll('.phz-z').forEach(x=>x.style.left=((P.pos-a)/(b-a)*100)+'%')}
  document.querySelectorAll('.blk.now .ph:not(.phz-z)').forEach(x=>x.style.left=(P.pos/durOf(t)*100)+'%');document.querySelectorAll('.blk.now .pd').forEach(x=>x.style.width=(P.pos/durOf(t)*100)+'%');document.querySelectorAll('.blk.now .tm').forEach(x=>x.innerHTML=timeHTML(t));
  const gn=$('#gnow');if(gn)gn.innerHTML=gridNow(t);const np=$('#nphr');if(np)np.textContent=phraseShort(t);
  const k=secAt(t,P.pos)+':'+S.harm.grid+':'+(P.pick||'');if(P.pick&&U.rsel==null&&k!==U.lastPh){U.lastPh=k;const m=$('#mesh');if(m)m.innerHTML=meshIn(t,T[P.pick])}}

/* ---------- start-up, and keeping up with the background scan and analysis ---------- */
async function boot(){
  try{const st=await API.state();loadState(st);
    const lv=st.settings.live;const r=lv&&lv.P;if(r&&Array.isArray(r.route)&&r.route.length&&r.route.every(id=>T[id]))RES=r;
    winOnTop(S.ontop);render()}
  catch(e){$('#main').innerHTML=`<div class="emptyhint">Can't reach the background process: ${esc(e.message)}<br><br>Details are in ~/Library/Logs/SHP-Harmo/backend.log</div>`;console.error(e);return}
  setInterval(poll,1500)}
let lastSt='';
async function poll(){let r;try{r=await API.status()}catch(e){return}STATUS=r.status;const k=JSON.stringify([r.status.phase,r.status.done,r.status.failed,r.status.scan_total,r.status.last_scan]);
  /* the playing track's Harmony values are still being worked out: look again now and then */
  const cur=pCur();if(cur&&HV[cur.id]&&!HV[cur.id].complete)hvRow(cur.id);
  if(k!==lastSt){lastSt=k;try{const c=await API.tracksSince(REV);if(c.full){const st=await API.state();loadTracks(st,false)}else{REV=c.rev;mergeTracks(c.tracks)}}catch(e){}
    if(!document.activeElement||!document.activeElement.matches('input'))render();else statusLine()}else statusLine()}
boot();
})();

