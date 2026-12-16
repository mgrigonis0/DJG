import json, numpy as np, itertools, sys
raw=json.load(open('/tmp/work/raw.json'))
N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
SC={'major':[0,2,4,5,7,9,11],'natural minor':[0,2,3,5,7,8,10],'harmonic minor':[0,2,3,5,7,8,11],
    'melodic minor':[0,2,3,5,7,9,11],'dorian':[0,2,3,5,7,9,10],'mixolydian':[0,2,4,5,7,9,10],
    'lydian':[0,2,4,6,7,9,11],'phrygian':[0,1,3,5,7,8,10]}
PRIOR={'major':.03,'natural minor':.03,'harmonic minor':0,'melodic minor':0,'dorian':.01,'mixolydian':.01,'lydian':0,'phrygian':0}
# interval-class roughness: 0 unison/oct,1 m2/M7,2 M2/m7,3 m3/M6,4 M3/m6,5 P4/P5,6 tritone
D=np.array([0,1.0,.45,.12,.08,0,.8])
IC=np.array([[D[min((i-j)%12,(j-i)%12)] for j in range(12)] for i in range(12)])
KK_MAJ=np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KK_MIN=np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
CAM_MAJ={0:'8B',7:'9B',2:'10B',9:'11B',4:'12B',11:'1B',6:'2B',1:'3B',8:'4B',3:'5B',10:'6B',5:'7B'}
CAM_MIN={9:'8A',4:'9A',11:'10A',6:'11A',1:'12A',8:'1A',3:'2A',10:'3A',5:'4A',0:'5A',7:'6A',2:'7A'}
def key(c):
    best=None
    for r in range(12):
        for prof,mode in((KK_MAJ,'maj'),(KK_MIN,'min')):
            s=np.corrcoef(c,np.roll(prof,r))[0,1]
            if best is None or s>best[0]: best=(s,r,mode)
    _,r,m=best
    return dict(name=N[r]+(' major' if m=='maj' else ' minor'),camelot=(CAM_MAJ if m=='maj' else CAM_MIN)[r])
def notes(c):
    c=np.asarray(c,float)
    s=np.clip(c-np.median(c),0,None)
    return s/(s.sum()+1e-9)
def tonal(c):
    c=np.asarray(c,float); c=c/(c.max()+1e-9)
    # peakiness: 1 when few notes dominate, 0 when flat
    return float(np.clip((c.max()-np.median(c))/0.6,0,1))
def scale(p):
    best=None
    for r in range(12):
        for n,iv in SC.items():
            m=np.zeros(12); m[[(r+i)%12 for i in iv]]=1
            s=(p*m).sum()+.12*p[r]+.06*p[(r+7)%12]+PRIOR[n]
            if best is None or s>best[0]: best=(s,r,n,m)
    return best[1],best[2],best[3]
def chord(p):
    best=None
    for r in range(12):
        for q,iv in (('',[0,4,7]),('m',[0,3,7])):
            s=p[[(r+i)%12 for i in iv]].sum()
            if best is None or s>best[0]: best=(s,N[r]+q)
    return best[1]
LAM=float(sys.argv[5]);TH=float(sys.argv[6]);RT=float(sys.argv[7])
def segment(bc,be,bf,o8):
    n=len(bc)
    C=bc/(np.linalg.norm(bc,axis=1,keepdims=True)+1e-9)
    F=(bf-bf.mean(0))/(bf.std(0)+1e-9)
    E=np.log(be+1e-4)[:,None]; E=(E-E.mean())/(E.std()+1e-9)
    X=np.hstack([C*2.5,F*0.6,E*1.2])
    nov=np.zeros(n)
    for K,wt in ((4,1.0),(8,1.0)):
        for i in range(1,n):
            a=X[max(0,i-K):i];b=X[i:i+K]
            if len(a)<2 or len(b)<2: continue
            # distance between window means, relative to within-window spread
            d=np.linalg.norm(a.mean(0)-b.mean(0))/(0.5*(a.std(0).mean()+b.std(0).mean())+0.5)
            nov[i]+=wt*d
    nov=nov/(np.percentile(nov[nov>0],90)+1e-9)
    grid=np.array([1.0 if (i-o8)%8==0 else .85 if (i-o8)%4==0 else .45 for i in range(n)])
    g=nov*grid
    # DP: boundaries maximise sum(g) - lam per segment, lengths 4..32 bars
    lam=LAM; best=np.full(n+1,-1e9); prev=np.zeros(n+1,int); best[0]=0
    for e in range(1,n+1):
        for L in range(2 if e==n else 4,33):
            s0=e-L
            if s0<0: break
            if s0>0 and s0<4 and s0!=o8%8 and s0!=(o8%8 or 8): pass
            v=best[s0]+(g[s0] if s0>0 else 0)-lam-(0 if L%8==0 or e==n or s0==0 else .25)
            if v>best[e]: best[e]=v; prev[e]=s0
    # allow a short first segment (pickup before first grid line)
    b=[];e=n
    while e>0: s0=prev[e]; b.append(s0); e=s0
    return sorted(int(x) for x in b),nov
data={'tracks':[],'pairs':{}}
LENS=['auto','auto4',4,8,16]
for path,t in raw.items():
    nm=path.split('/')[-1][:-4]
    artist,title=(nm.replace('The-Hacker-The-Beach','The Hacker - The Beach').replace('_',' ').split(' - ',1))
    bars=np.array(t['bars']); bc=np.array(t['barC']); be=np.array(t['barE'])
    nov=np.zeros(len(bars))
    for i in range(4,len(bars)-4):
        a=bc[i-4:i].mean(0); b=bc[i:i+4].mean(0)
        nov[i]=np.linalg.norm(a/(a.sum()+1e-9)-b/(b.sum()+1e-9))*3+abs(np.log((be[i:i+4].mean()+1e-4)/(be[i-4:i].mean()+1e-4)))
    ph={}
    bf=np.array(t['barF']); o8=int(np.argmax([nov[o::8].sum() for o in range(8)]))
    for L in LENS:
        if L in('auto','auto4'):
            SPL=16 if L=='auto' else 4
            det,_=segment(bc,be,bf,o8);starts=[]
            for k,s0 in enumerate(det):
                e0=det[k+1] if k+1<len(det) else len(bars)
                x=s0
                while True:
                    starts.append(x)
                    if e0-(x+SPL)>=min(4,SPL): x+=SPL
                    else: break
            detset=set(det)
        else:
            off=int(np.argmax([nov[o::L].sum() for o in range(L)]))
            if L==4: off=o8%4
            if L in(16,32): off=max(range(o8,L,8),key=lambda o:nov[o::L].sum())
            starts=([0] if off>0 else [])+list(range(off,len(bars),L))
        lst=[]
        for k,s in enumerate(starts):
            e=starts[k+1] if k+1<len(starts) else len(bars)
            if e-s<2 and lst: lst[-1]['b1']=e; continue
            w=be[s:e]+1e-6
            c=(bc[s:e]*w[:,None]).sum(0)/w.sum()
            p=notes(c); r,sn,_=scale(p)
            lst.append(dict(b0=s,b1=e,sub=int(L in('auto','auto4') and s not in detset),t0=float(bars[s]),t1=float(bars[e]) if e<len(bars) else t['dur'],
                chroma=[round(x,3) for x in (c/(c.max()+1e-9))],tonal=round(tonal(c),2),
                scale=N[r]+' '+sn,chord=chord(p),energy=round(float(be[s:e].mean()),4)))
        # recompute last bar end
        ph[str(L)]=lst
    print(nm,'auto lengths',[(p['b1']-p['b0'],p['sub']) for p in ph['auto']],file=sys.stderr)
    k=key(np.array(t['G']))
    data['tracks'].append(dict(id=len(data['tracks']),artist=artist,title=title,file='audio/t%d.mp3'%len(data['tracks']),
        dur=round(t['dur'],2),bpm=round(t['bpm'],1),key=k['name'],camelot=k['camelot'],
        bars=[round(b,3) for b in t['bars']],peaks=t['peaks'],phrases=ph))
CL=(float(sys.argv[1]),float(sys.argv[2]));FL=(float(sys.argv[3]),float(sys.argv[4]))
def pair_score(pa,pb):
    a=notes(pa['chroma']); b=notes(pb['chroma'])
    diss=float(a@IC@b)-0.5*(float(a@IC@a)+float(b@IC@b))
    cons=float(np.clip(1-(diss-CL[0])/(CL[1]-CL[0]),0,1))
    _,_,ma=scale(a); _,_,mb=scale(b)
    outB=float((b*(1-ma)).sum())-float((b*(1-mb)).sum()); outA=float((a*(1-mb)).sum())-float((a*(1-ma)).sum())
    out=(outB+.5*outA)/1.5
    fit=float(np.clip(1-(out-FL[0])/(FL[1]-FL[0]),0,1))
    h=.5*cons+.5*fit
    te=min(pa['tonal'],pb['tonal'])
    s=te*h+(1-te)*0.85
    # strict: any real note outside the other's scale that forms a semitone/tritone with a real note of the other track
    worst=0
    ra=np.array(pa['chroma']);rb=np.array(pb['chroma'])
    for x,y,sx,rx,ry in [(b,a,ma,rb,ra),(a,b,mb,ra,rb)]:
        for k in range(12):
            if x[k]<TH or rx[k]<RT or sx[k]: continue
            for d,wgt in ((1,1.0),(11,1.0),(6,.8)):
                q=(k+d)%12
                if y[q]>=TH and ry[q]>=RT: worst=max(worst,wgt*min(1,min(x[k],y[q])/(2*TH)))
    st=s
    if worst>0 and te>=.35: st=min(s,0.45-0.3*worst)
    return round(100*s),round(100*cons),round(100*fit),round(100*st)
allS=[]
for i,j in ([] if True else itertools.permutations(range(len(data["tracks"])),2)):
    A=data['tracks'][i];B=data['tracks'][j];d={}
    for L in LENS:
        d[str(L)]=[[pair_score(pa,pb) for pb in B['phrases'][str(L)]] for pa in A['phrases'][str(L)]]
        if L==8: allS+= [x for r in d[str(L)] for x in r]
    data['pairs'][f'{i}-{j}']=d
allS=np.zeros((1,4))
for c,nm in enumerate(['score','cons','fit','strict']):
    print(nm,np.percentile(allS[:,c],[0,10,25,50,75,90,100]).round(3),file=sys.stderr)
for k,v in data['pairs'].items():
    m=np.array([x for r in v['8'] for x in r]); print(k,data['tracks'][int(k[0])]['key'],data['tracks'][int(k[2])]['key'],m.mean(0).round(1),(m[:,3]<m[:,0]).mean().round(2),file=sys.stderr)
for t in []:
    print(t['artist'],t['title'],t['bpm'],t['key'],t['camelot'],len(t['phrases'][8]),[p['scale'] for p in t['phrases'][8]][:12],[p['tonal'] for p in t['phrases'][8]][:12],file=sys.stderr)
json.dump(data,open('/tmp/work/data.json','w'),separators=(',',':'))
