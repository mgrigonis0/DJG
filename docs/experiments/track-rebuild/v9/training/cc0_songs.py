"""CC0 songs with known notes. test: the real recordings, for checking only. train: only the notes, played with our own generated sounds; no recorded sound is used"""
import sys,json,os,numpy as np,mido,soundfile as sf,scipy.signal as ss; sys.path.insert(0,'/home/user/w/v5')
from concurrent.futures import ProcessPoolExecutor
A=sys.argv[1:]; sys.argv=['x']; from made_many import noise,patch,play,wide_drums,drums,db,SR
W='/home/user/w/'; G=json.load(open(W+'cc0/oga/good.json')); TRAIN=sorted([q for q in G if q['author']=='Tozan'],key=lambda q:q['mid']); TEST=sorted([q for q in G if q['author']!='Tozan' and q['sec']>=20],key=lambda q:q['mid'])
KIT={35:'kick',36:'kick',38:'snare',39:'snare',40:'snare',37:'perc',42:'hat',44:'hat',46:'open',49:'open',51:'open',57:'open',59:'open',55:'open',41:'tom',43:'tom',45:'tom',47:'tom',48:'tom',50:'tom',54:'hat',69:'hat',70:'hat',82:'hat'}
def read(f):
    m=mido.MidiFile(f,clip=True); t=0; on={}; N=[]; pr={}; bpm=120.
    for q in m:
        t+=q.time
        if q.type=='set_tempo': bpm=60e6/q.tempo
        elif q.type=='program_change': pr[q.channel]=q.program
        elif q.type=='note_on' and q.velocity>0: on.setdefault((q.channel,q.note),[]).append((t,q.velocity))
        elif q.type in('note_off','note_on') and on.get((q.channel,q.note)): a,v=on[(q.channel,q.note)].pop(0); N.append((a,t,q.note,q.channel,pr.get(q.channel,0),v))
    return sorted(N),bpm
def struck(r,role):
    """an instrument-like sound: every overtone fades at its own speed, a body that colours it, a short attack noise. Plucked, struck, blown or bowed"""
    H=int(r.integers(6,36)); h=np.arange(1,H+1); kind=str(r.choice(['pluck','strike','blow','bow'])); f=np.geomspace(20,20000,24); body=np.interp(np.arange(24),np.arange(0,24,2),r.normal(0,r.uniform(1,8),12)); a=h**-r.uniform(.6,2.4)*np.exp(r.normal(0,.5,H))
    if kind=='blow' and r.random()<.5: a[1::2]*=r.uniform(.02,.3)
    if kind in('pluck','strike'): a=a*abs(np.sin(np.pi*h*r.uniform(.08,.45)))+a*.05
    return dict(kind=kind,a=a/np.sqrt((a**2).sum()),f=f,body=body,inh=np.exp(r.uniform(np.log(1e-6),np.log(8e-4))) if kind in('pluck','strike') else 0,tau=np.exp(r.uniform(np.log(.15),np.log(4))),damp=r.uniform(.02,.6),att=r.uniform(.001,.006) if kind in('pluck','strike') else r.uniform(.01,.09),rel=np.exp(r.uniform(np.log(.03),np.log(.5))),hiss=r.uniform(0,.12),vib=r.uniform(0,.3)*(kind in('blow','bow'))*(r.random()<.6),rate=r.uniform(4,7),wide=r.uniform(0,.6),two=r.random()<.4,soft=r.uniform(0,1.2))
def sound(r,s,f0,dur,vel):
    """vel 0..1: softer notes are also darker"""
    n=int((dur+s['rel']*2+.02)*SR); t=np.arange(n)/SR; o=np.zeros((n,2)); depth=np.clip((t-.25)/.4,0,1)*s['vib']; ph=2*np.pi*np.cumsum(f0*2**(depth*np.sin(2*np.pi*s['rate']*t+r.uniform(0,6))/12))/SR; held=s['kind'] in('blow','bow')
    for i,a in enumerate(s['a'],1):
        f=f0*i*np.sqrt((1+s['inh']*i*i)/(1+s['inh']))
        if f>15000: break
        g=a*db(np.interp(np.log(f),np.log(s['f']),s['body']))*i**(-s['soft']*(1-vel)); tau=s['tau']*(200/max(f0,60))**.4/(1+s['damp']*(i-1)); e=(np.minimum(1,t/(s['att']*(1+.1*i))) if held else np.exp(-t/tau)*np.minimum(1,t/s['att'])); x=g*e*np.sin(ph*f/f0+r.uniform(0,6.28))
        if s['two'] and not held: x=x*.6+.4*g*e*np.sin(ph*f/f0*(1+r.uniform(2e-4,1.5e-3))+r.uniform(0,6.28))
        p=r.uniform(-1,1)*s['wide']; o[:,0]+=x*np.sqrt(1-p); o[:,1]+=x*np.sqrt(1+p)
    m=min(n,int(.4*SR)); z=noise(r,n if held else m,200,9000)*s['hiss']*(.12 if held else np.exp(-np.arange(m)/SR/.012)); o[:len(z)]+=z[:,None]
    o*=np.exp(-np.maximum(0,t-dur)/s['rel']*4)[:,None]; k=min(n,200); o[-k:]*=np.linspace(1,0,k)[:,None]; return o
def arranged(r,loose=False,low=False):
    """a made-up arrangement, no song behind it: layers that play together the way bands, game music and electronic music do. Same list as read() gives"""
    bpm=float(np.exp(r.uniform(np.log(65),np.log(185)))); ib=60/bpm; bars=int(np.ceil(40/(4*ib))); N=[]; root=int(r.integers(0,12)); sc=[int(v) for v in ([0,2,3,5,7,8,10],[0,2,4,5,7,9,11],[0,2,3,5,7,9,10],[0,1,3,5,7,8,10],[0,2,4,7,9,12,14])[int(r.integers(5))]]; L=int(r.choice([2,4,4,8])); deg=[0]+[int(v) for v in r.integers(0,7,L-1)]
    nt=lambda d,base:root+base+12*(d//len(sc))+sc[d%len(sc)]; chan=0
    hum=0
    def put(b,l,p,v,late=0.):
        t=max(0.,b*ib+(r.normal(0,hum) if hum else 0)+late); N.append((t,t+l*ib,int(p),chan,0,int(np.clip(v+r.normal(0,5),20,127))))
    parts=list(r.permutation(['bass','power','block','arp','lead','hold','ostinato','run'])[:int(r.integers(2,7))])
    if low: parts=['bass']+[q for q in parts if q!='bass'][:int(r.integers(1,5))]
    for part in parts:
        chan+=1+(chan==8); hum=r.choice([0,0,.004,.01,.018]) if loose else 0; strum=r.choice([0,0,0,.008,.02]) if loose else 0; long_=loose and r.random()<.25; base={'bass':24,'power':24+12*int(r.integers(0,2)),'block':48+12*int(r.integers(-1,2)),'arp':48+12*int(r.integers(0,3)),'lead':60+12*int(r.integers(0,2)),'hold':48+12*int(r.integers(-1,2)),'ostinato':48+12*int(r.integers(0,3)),'run':60+12*int(r.integers(0,2))}[part]; V=r.uniform(60,115); step=float(r.choice([.25,.25,.5,.5,1.,1/3])); full=r.random()<.5; gate=1. if full else r.uniform(.35,.95); octv=r.random()<.3
        style=int(r.integers(4)); low_=int(r.choice([0,0,0,12]))
        if low and part=='bass': step=float(r.choice([.25,.25,.5])); full=r.random()<.65; gate=1. if full else gate
        rhythm=r.random(int(round(4/step)))<r.uniform(.45,1.); rhythm[0]=True; tones=[[0],[0,4],[0,4,7],[0,2,4],[0,2,4,6],[0,2,4,7],[0,3,4]]; shape=tones[int(r.integers(1,7))]; walk=[int(v) for v in r.integers(-3,8,16)]; mel=np.cumsum(r.integers(-2,3,64)); mute=r.random()<.3
        for b in range(bars):
            if mute and (b//4)%2: continue
            d=deg[b%L]
            if part=='hold':
                for q in shape: put(4*b,4*r.choice([.95,1.,.5]) ,nt(d+q,base),V)
                continue
            for i in np.flatnonzero(rhythm):
                t=4*b+i*step; nx=next((j for j in range(i+1,len(rhythm)) if rhythm[j]),len(rhythm)); l=(nx-i)*step*gate; l=max(l,.06)*(r.uniform(1.,2.5) if long_ else 1.)
                if part=='bass' and low: P=[min(47,nt(d,base+low_)+(12 if style==1 and i%2 else 0)+(walk[i%16] if style==2 else 0))]
                elif part=='bass': P=[nt(d+(0 if r.random()<.8 else walk[i%16]),base)]
                elif part=='power': z=nt(d,base); P=[z,z+7,z+12][:2 if walk[0]>2 else 3]
                elif part=='block': P=[nt(d+q,base) for q in shape]
                elif part=='arp': P=[nt(d+shape[i%len(shape)]+7*((i//len(shape))%2)*(walk[1]>2),base)]
                elif part=='ostinato': P=[nt(walk[i%4]//2,base)]
                elif part=='run': P=[nt(int(mel[(i+16*(b%2))%64]),base)]
                else: P=[nt(int(mel[(i*3+b*5)%64]),base)]
                for z,p in enumerate(P+[p+12 for p in P if octv]): put(t,l,p,V,z*strum)
    pr=r.random()
    if pr<.75:            # drums as written notes, so they fall where the notes do
        chan=9; hum=0; k_=sorted({0,8}|{int(v) for v in r.integers(0,16,3)}) if r.random()<.7 else [0,4,8,12]; h_=int(r.choice([1,2,4]))
        for b in range(bars):
            for i in range(16):
                if i in k_: put(4*b+i/4,.1,36,110)
                if i in(4,12): put(4*b+i/4,.1,38,105)
                if i%h_==0: put(4*b+i/4,.1,46 if (i%8==6 and h_==2) else 42,85)
                if b%8==7 and i>=12: put(4*b+i/4,.1,int(r.choice([41,45,48])),100)
    return sorted(N),bpm
def crowded(r,N,bpm):
    """the arrangement again, but thicker, and with keys struck again while they still sound: several parts double each other in other octaves and rhythms"""
    ib=60/bpm; P={}; O=[n for n in N if n[3]==9]
    for n in N:
        if n[3]!=9: P.setdefault(n[3],[]).append(n)
    ch=30
    for c,V in list(P.items()):
        if np.median([n[2] for n in V])<44 or r.random()<.6: continue
        for _ in (0,): ch+=1; o=int(r.choice([0,0,12,-12])); P[ch]=[(n[0],n[1],n[2]+o,ch,0,n[5]) for n in V if 36<=n[2]+o<=100]
    for c,V in P.items():
        how=r.random(); div=float(r.choice([.25,.25,.5,.5,1.,1/3]))*ib; part=r.uniform(.3,1); swell=r.uniform(.5,1); g=1. if r.random()<.75 else r.uniform(.7,1)
        if how<.2: O+=V; continue
        if how<.5:                       # what is written is held until the same key comes again
            V=sorted(V); nx={}; U=[]
            for n in reversed(V): e=nx.get(n[2],1e9); U.append((n[0],max(n[1],e) if e-n[0]<2.2*ib else n[1],*n[2:])); nx[n[2]]=n[0]
            O+=U; continue
        seen={}                          # long notes struck again and again, whole chords at a time
        for n in V:
            m=int((n[1]-n[0])/div+.2); key=round(n[0],2); go=seen.setdefault(key,r.random()<part)
            if m<2 or not go: O.append(n); continue
            for j in range(min(m,32)): a=n[0]+j*div; O.append((a,min(n[1],a+g*div),n[2],n[3],0,int(np.clip(n[5]*(1 if j%4==0 else swell),20,127))))
    return sorted(O)
def kit(r):
    """one drum kit out of many kinds. Snares and claps, toms at several pitches, hand drums, shakers, cymbals. -> name -> list of sounds"""
    n=int(1.2*SR); t=np.arange(n)/SR; b=lambda lo,hi,d:noise(r,n,lo,min(hi,20000))*np.exp(-t/d); u=r.uniform; tone=lambda f,up,gl,d,w=0:(lambda ph:(np.sin(ph) if w==0 else np.sign(np.sin(ph))*.6))(2*np.pi*np.cumsum(f+up*np.exp(-t/gl))/SR)*np.exp(-t/d); nz=lambda x:x/(abs(x).max()+1e-9)
    def snare():
        z=r.integers(8)
        if z==0: return nz(u(.2,.8)*tone(u(150,260),u(0,150),.01,u(.03,.1))+b(u(200,1200),u(6000,15000),u(.04,.2))*u(.2,.6))           # acoustic-like
        if z==1: return nz(sum(np.r_[np.zeros(q:=int(i*u(.008,.013)*SR)),b(u(600,1200),u(4000,12000),.007 if i<3 else u(.05,.2))[:n-q]] for i in range(4)))      # clap
        if z==2: x=b(u(20,300),u(5000,20000),u(.04,.25)); h=int(r.integers(1,8)); return nz(np.repeat(x[::h],h)[:n] if h>1 else x)          # noise channel of an old chip
        if z==3: return nz(tone(u(300,900),u(0,300),.004,u(.01,.03))+b(1500,9000,.008)*u(.1,.5))          # rim
        if z==4: x=b(u(150,800),u(5000,14000),1.)*(t<u(.1,.3)); return nz(x*u(.4,.8)+tone(u(150,230),60,.01,.06))          # gated
        if z==5: return nz(b(u(1500,4000),16000,u(.02,.09))+u(0,.5)*tone(u(180,330),u(50,300),.01,.03))          # thin
        if z==6: return nz(np.tanh(u(2,10)*(tone(u(140,240),u(30,250),.015,u(.04,.12))+u(.2,.9)*b(200,9000,u(.04,.15)))))          # crushed
        return nz(b(u(300,1500),u(3000,8000),u(.03,.12))*np.minimum(1,t/u(.002,.015)))          # soft or brushed
    w=wide_drums(r); tm=u(70,120); hz=u(2500,9000); metal=lambda f,d:nz(sum(np.sign(np.sin(2*np.pi*f*v*t+u(0,6))) for v in(1,1.34,1.52,1.97,2.46,2.69))*np.exp(-t/d)) if (o:=r.random())<.4 else nz(b(hz,18000,d))
    hi=lambda x:nz(ss.sosfilt(ss.butter(2,hz,'high',fs=SR,output='sos'),x))
    def perc():
        z=r.integers(5); return nz(tone(u(160,900),u(0,120),.01,u(.02,.12)) if z==0 else tone(u(500,2500),0,.01,u(.02,.3)) if z==1 else b(u(2000,6000),14000,u(.02,.06))*np.minimum(1,t/.015) if z==2 else tone(u(400,850),0,.01,u(.03,.15),1)+tone(u(500,1100),0,.01,.06,1) if z==3 else tone(u(180,420),u(20,90),.02,u(.05,.2))+b(500,5000,.006)*u(0,.6))
    return dict(kick=[w['kick']],snare=[snare() for _ in range(int(r.integers(1,3)))],hat=[hi(metal(u(300,800),u(.008,.05)))],open=[hi(metal(u(300,800),u(.08,.35))),hi(metal(u(300,700),u(.3,.8)))],tom=[nz(tone(tm*v,u(10,80),u(.02,.08),u(.07,.28))+b(200,4000,.006)*u(0,.2)) for v in(1,1.35,1.8)],perc=[perc() for _ in range(3)])
def beat(r,L,ib,T0):
    """a drum part with variations, fills and quiet strokes. -> [time, name, which, gain in dB]"""
    st=int(r.choice([4,4,4,3])); n=4*st; use=dict(kick=r.random()<.92,snare=r.random()<.92,hat=r.random()<.8,open=r.random()<.6,tom=r.random()<.45,perc=r.random()<.5); P={}; lv=dict(kick=r.uniform(-8,0),snare=r.uniform(-14,0),hat=r.uniform(-26,-8),open=r.uniform(-24,-8),tom=r.uniform(-14,-2),perc=r.uniform(-24,-6)); H=[]; sw=r.choice([0,0,r.uniform(0,.3)]); hum=r.choice([0,.003,.008]); ghost=r.uniform(6,18) if r.random()<.4 else None; z=r.random()
    k_=set(range(0,n,st)) if z<.35 else {0}|set(r.choice(n,int(r.integers(1,5)),False).tolist()); s_={st,3*st} if r.random()<.6 else {2*st} if r.random()<.4 else set(r.choice(n,int(r.integers(1,4)),False).tolist()); h_=set(range(0,n,int(r.choice([1,1,2,st])))); o_=set(r.choice(n,int(r.integers(1,4)),False).tolist()); q_={i:int(r.integers(3)) for i in r.choice(n,int(r.integers(1,8)),False)}; bars=int((L-T0)/(4*ib))+1; rest=r.random()<.3; fl=int(r.choice([4,8]))
    for b in range(bars):
        fill=(b+1)%fl==0 and r.random()<.7; off=rest and (b//4)%3==2
        for i in range(n):
            t=T0+(4*b+i/st+(sw/st if i%2 else 0))*ib+r.normal(0,1)*hum; put=lambda nm,w,g=0:H.append((max(0,t),nm,w,lv[nm]+g+r.normal(0,1.2))) if t<L-.05 else None
            if fill and i>=n//2 and use['tom']: put('tom',int(2-(i-n//2)*3//(n-n//2))) if r.random()<.75 else None; continue
            if fill and i>=n-st and use['snare']: put('snare',0); continue
            if use['kick'] and i in k_ and not off: put('kick',0)
            if use['snare'] and i in s_: put('snare',(b//4)%2)
            elif use['snare'] and ghost and r.random()<.12: put('snare',0,-ghost)
            if use['hat'] and i in h_ and not(use['open'] and i in o_): put('hat',0,-4*(i%2))
            if use['open'] and i in o_: put('open',0)
            if use['open'] and i==0 and b%fl==0: put('open',1)
            if use['perc'] and i in q_: put('perc',q_[i])
    return H
def singer(r,L,scale):
    """a generated voice-like line. Pitches that settle are notes; swoops, slides and half-spoken bits are heard but are not notes. -> sound, [start, held, key]"""
    M=int((L+1)*SR); P=np.zeros(M); E=np.zeros(M); B=np.zeros(M); F=[]; T=[]; t=r.uniform(.2,3); wild=r.uniform(.2,.8); c0=int(r.integers(50,72)); ease=lambda n:.5-.5*np.cos(np.linspace(0,np.pi,max(n,2)))
    while t<L-1.8:
        for _ in range(int(r.integers(1,9))):
            if t>L-1.8: break
            i=int(t*SR); q=min((p for p in scale if abs(p-c0)<=9),key=lambda p:abs(p-(c0+r.normal(0,4))),default=c0)
            if r.random()<wild:
                d=np.exp(r.uniform(np.log(.07),np.log(.6))); n=int(d*SR); m=int(r.integers(2,3+int(d/.12))); x=q+r.uniform(-1,1)+np.cumsum(np.r_[0,r.choice([-1,1])*r.uniform(1.2,6,m-1)*np.where(np.arange(m-1)%2,-1,1)*r.uniform(.5,1,m-1)]); g=np.concatenate([a+(b-a)*ease(n//(m-1)+1) for a,b in zip(x[:-1],x[1:])])[:n]; g=np.r_[g,np.full(n-len(g),g[-1])]
            else:
                d=np.exp(r.uniform(np.log(.13),np.log(1.4))); n=int(d*SR); g=np.full(n,float(q)); sc=r.choice([0,0,r.uniform(.02,.06),r.uniform(.08,.2)]); w=min(int(sc*SR),n//2)
                if w>1: g[:w]+=r.choice([-1,1],p=[.7,.3])*r.uniform(.8,4)*(1-ease(w))
                vt=np.arange(n)/SR; g+=np.clip((vt-.18)/.2,0,1)*(r.uniform(.15,.7) if r.random()<.5 else 0)*np.sin(2*np.pi*r.uniform(4.6,6.8)*vt); fo=0
                if r.random()<.25 and n>.25*SR: fo=int(r.uniform(.06,.15)*SR); g[-fo:]+=r.choice([-1,1])*r.uniform(1,5)*ease(fo)
                late=0 if sc<=.06 else w/SR; T.append([t+late,d-late-fo/SR,q])
            e=np.minimum(1,np.arange(n)/SR/r.uniform(.008,.05))*np.minimum(1,(n-np.arange(n))/SR/r.uniform(.02,.07)); P[i:i+n]=g[:n]; E[i:i+n]=e*db(r.uniform(-9,0)); B[i:i+n]=e*r.uniform(0,1); F.append((i,n,[r.uniform(300,850),r.uniform(850,2300),r.uniform(2300,3300)])); t+=d+r.choice([0,.02,r.uniform(.03,.25)])
        t+=r.uniform(.3,4)
    ph=2*np.pi*np.cumsum(440*2**((np.where(P>0,P,60)-69)/12))/SR; y=np.zeros(M); tilt=r.uniform(.7,1.6); G=[np.interp(np.arange(M),*map(np.array,zip(*[(i+n/2,v[k]) for i,n,v in F]))) if F else np.full(M,1000.) for k in range(3)]; f0=440*2**((np.where(P>0,P,60)-69)/12); plain=r.random()<.25
    for h in range(1,31):
        fr=f0*h; a=h**-tilt*(1. if plain else .08+sum(w*np.exp(-((fr-g)/(90+.07*g))**2) for g,w in zip(G,(1.,.7,.35)))*(1+.4*h)); y+=np.where(fr<9000,a,0)*np.sin(ph*h)
    y=y*E+noise(r,M,1500,9000)*B*r.uniform(0,.06)*(abs(y*E).max()+1e-9); return y/(abs(y).max()+1e-9),T
def write(k,y,notes,hits,bpm,t0):
    n=f'{W}syn/syn{k:03d}'; sf.write(n+'.wav',y.astype(np.float32),SR,subtype='FLOAT' if k<2000 else 'PCM_16'); json.dump(dict(notes=notes,hits=hits),open(n+'.truth.json','w')); ib=60/bpm; json.dump([dict(time=t0%(4*ib),bpm=bpm,sure=True)],open(n+'.grid.json','w'))
def test(a):
    k,q=a; N,bpm=read(W+'cc0/oga/f/'+q['mid']); import librosa; y,_=librosa.load(W+'cc0/oga/f/'+q['aud'],sr=SR,mono=False); y=np.atleast_2d(y); y=np.vstack([y,y]) if len(y)==1 else y; b=q['b']+q.get('lag',0)/1000; r=q['r']; D=y.shape[1]/SR; s=np.array([n[0]*r+b for n in N]); c=max((u for u in np.arange(0,max(1,D-59),5)),key=lambda u:((s>=u)&(s<u+60)).sum()); y=y[:,int(c*SR):int((c+60)*SR)]; L=y.shape[1]/SR
    J=[(n[0]*r+b-c,min(L,n[1]*r+b-c),*n[2:]) for n in N]; J=[n for n in J if 0<=n[0]<L-.05]
    write(k,y.T,[dict(sound=f'ch{n[3]}',time=round(n[0],4),held=round(max(.03,n[1]-n[0]),3),pitch=n[2]) for n in J if n[3]!=9],[[round(n[0],4),KIT.get(n[2],'perc')] for n in J if n[3]==9],bpm/r,b-c); return k,q['author'],q['title'],round(L),len(J)
def train(a):
    k,q=a; r=np.random.default_rng(5000+k); N,bpm=arranged(r,k>=5000,k>=6000) if k>=4000 else read(W+'cc0/oga/f/'+q['mid']); sp=1. if k>=4000 else r.uniform(.85,1.2); bpm*=sp; N=[(n[0]/sp,n[1]/sp,*n[2:]) for n in N]; N=crowded(r,N,bpm) if 7000<=k<8000 or k>=8000 and r.random()<.25 else N; ib=60/bpm; L=36.; end=max(n[1] for n in N); st=np.array([n[0] for n in N]); bars=np.arange(0,max(.1,end-L*.8),4*ib); w=np.array([((st>=u)&(st<u+L)).sum() for u in bars])+1.; c=float(r.choice(bars,p=w/w.sum())); T0=r.uniform(.05,.5); tr=int(r.integers(-5,7)); M=int((L+1)*SR); mix={}; notes=[]; hits=[]
    def add(nm,x,t):
        y=mix.setdefault(nm,np.zeros((M,2))); i=int(t*SR); m=min(len(x),M-i)
        if m>0: y[i:i+m]+=x[:m] if x.ndim==2 else x[:m,None]
    ch={}; J=[n for n in N if c-1e-3<=n[0]<c+L]
    for n in J: ch.setdefault(n[3],[]).append(n)
    det=0.
    if k>=2000:           # what the first listener missed most: the same key struck again quickly, and two instruments on the same key
        det=r.uniform(-.2,.2); J2={}
        for c_,V in ch.items():
            if c_==9: J2[c_]=V; continue
            pr=r.choice([0,0,.15,.4,.9]); div=float(r.choice([.25,.25,1/3,.5,.125])); gate=1. if r.random()<.5 else r.uniform(.4,1); U=[]; seed=int(r.integers(1<<30))
            for n in V:
                m=int((n[1]-n[0])/(div*ib)+.2)
                if m>1 and np.random.default_rng(seed+int(round(n[0]*50))).random()<pr and k<4000: U+=[(n[0]+j*div*ib,min(n[1],n[0]+(j+gate)*div*ib),*n[2:5],int(np.clip(n[5]*r.uniform(.6,1.1),15,127))) for j in range(min(m,32))]
                else: U.append(n)
            J2[c_]=U
            if r.random()<.25: o=int(r.choice([0,0,12,-12])); g=r.uniform(.4,1); J2[c_+20]=[(n[0]+r.normal(0,.004),n[1],n[2]+o,c_+20,n[4],int(max(15,n[5]*g))) for n in U]
        ch=J2
    for c_,V in ch.items():
        if c_==9: continue
        p=np.median([n[2] for n in V]); d=np.median([n[1]-n[0] for n in V]); role='bass' if p<48 else 'pad' if d>1.5 and r.random()<.7 else str(r.choice(['chord','lead','arp'])); inst=k>=1000 and r.random()<(.65 if k<2000 else .75 if k<6000 or role!='bass' else .3); s=struck(r,role) if inst else patch(r,role)
        if k>=6000 and role=='bass' and not inst and r.random()<.5: s.update(cut=np.exp(r.uniform(np.log(90),np.log(500))),cutenv=r.uniform(0,2),sus=r.uniform(.5,1))      # dull, sustained low bass
        s['vib']*=1. if inst else .5
        many=[0.]; kept={}
        def once(key,make):        # in the made-up arrangements the same note sounds the same each time, as a sampler would play it
            if k<4000: return make()
            if key not in kept: kept[key]=make()
            return kept[key]
        if k>=2000 and inst and s['kind'] in('blow','bow') and r.random()<.45: many=list(r.uniform(-.14,.14,int(r.integers(2,5)))); s['att']=r.uniform(.02,.16)      # a section of players, or slow bows
        for n in V:
            pi=n[2]+tr; 
            if not 24<=pi<=104: continue
            t=T0+n[0]-c
            if t>T0+L-.05: continue
            d=min(max(.05,n[1]-n[0]),T0+L-t); fq=440*2**((pi-69+det)/12); [add(f'{role}{c_}',once((pi,round(d,2),n[5]//12,round(w,3)),lambda: sound(r,s,fq*2**(w/12),d,n[5]/127) if inst else play(r,s,fq,d,1.))*db(20*np.log10(max(n[5],20)/100))/len(many)**.5,t+(abs(r.normal(0,.008)) if len(many)>1 else 0)) for w in many]; notes.append(dict(sound=f'{role}{c_}',time=round(t,4),held=round(d,3),pitch=int(pi)))
    if k>=6000 and r.random()<.65:
        y_,T_=singer(r,L,sorted({n['pitch']%12+o for n in notes for o in range(36,96,12)})); add('voice1',y_,0); notes+=[dict(sound='voice',time=round(float(t),4),held=round(float(d),3),pitch=int(p)) for t,d,p in T_ if d>.06]
    D=wide_drums(r) if r.random()<.6 else dict(drums(r),tom=wide_drums(r)['tom']); own=[n for n in J if n[3]==9]
    if len(own)>10: H=[(T0+n[0]-c,KIT.get(n[2],'perc'),20*np.log10(max(n[5],20)/110)) for n in own]
    elif r.random()<(.65 if k<1000 else .4):
        H=[]; four=r.random()<(.7 if k<1000 else .25); kp=sorted({0}|{int(v) for v in r.choice(np.arange(2,16),3,False)}); hs=list(range(0,16,int(r.choice([1,2,4]))))
        for b in range(int(L/(4*ib))):
            for name,P,g in(('kick',(0,4,8,12) if four else kp,0),('snare',(4,12),-3),('hat',hs,-4),('open',(2,6,10,14) if four else (),-5)):
                H+=[(T0+(b*4+s_/4)*ib,name,g+r.uniform(-1,1)) for s_ in P]
    else: H=[]
    for t,nm,g in H:
        if t<L: add('drum_'+nm,D[nm]*db(g),t); hits.append([round(t,4),nm])
    if k>=8000 and r.random()<.93:         # instead of the drums above: many kits, many levels, all of them written down
        for nm in[v for v in mix if v.startswith('drum')]: del mix[nm]
        hits.clear(); K=kit(r); bus=r.uniform(-15,2)
        for t,nm,w,g in beat(r,L,ib,T0): add('drum_'+nm,K[nm][w%len(K[nm])]*db(max(-34,g+bus)),t); hits.append([round(float(t),4),nm])
    out=np.zeros((M,2)); duck=np.ones(M); kt=[h[0] for h in hits if h[1]=='kick']
    if r.random()<.4:
        dp,rl=r.uniform(.2,.8),r.uniform(.08,.25)
        for u in kt: i=int(u*SR); m=min(M-i,int(ib*SR)); duck[i:i+m]=1-dp*np.exp(-np.arange(m)/SR/rl)
    ir=np.stack([noise(r,int(1.5*SR),200,7000) for _ in(0,1)],1)*np.exp(-np.arange(int(1.5*SR))/SR/(r.uniform(.08,.5) if k<2000 or r.random()<.7 else r.uniform(.5,1.)))[:,None]; ir/=np.sqrt((ir**2).sum(0)); LV=dict(voice=(-22,-9),bass=(-16,-9),chord=(-22,-13),pad=(-26,-15),lead=(-22,-12),arp=(-24,-14))
    for nm,x in mix.items():
        if nm.startswith('drum'): out+=x*r.uniform(.5,1); continue
        act=abs(x).max(1)>1e-4
        if not act.any(): continue
        x=x/(np.sqrt((x[act]**2).mean())+1e-9)*db(r.uniform(*LV[''.join(v for v in nm if v.isalpha())]))*.8
        if r.random()<.35: g=r.uniform(1,5)/(abs(x).max()+1e-9); x=np.tanh(x*g)/g
        if r.random()<.5 and 'bass' not in nm: x=x+ss.fftconvolve(x,ir,axes=0)[:M]*db(r.uniform(-22,-6))
        if k>=2000 and r.random()<.18:        # overdriven amplifier: all notes of the instrument bent together, then a dull loudspeaker
            g=np.exp(r.uniform(np.log(6),np.log(80)))/(abs(x).max()+1e-9); lv=np.sqrt((x[act]**2).mean()); x=np.tanh(x*g+r.uniform(0,.3)); x=ss.sosfilt(ss.butter(2,[r.uniform(50,120),r.uniform(3000,7000)],'band',fs=SR,output='sos'),x,axis=0); x*=lv/(np.sqrt((x[act]**2).mean())+1e-9)
        if k>=2000 and r.random()<.25:
            e=int(ib*float(r.choice([.5,.75,1.]))*SR); g=db(r.uniform(-24,-9)); w=x.copy()
            for _ in range(3): w=np.vstack([np.zeros((e,2)),w[:-e,::-1]*g]); x=x+w
        out+=x*duck[:,None]
    out+=np.stack([noise(r,M,100,12000) for _ in(0,1)],1)*db(r.uniform(-75,-38)); out/=abs(out).max()/r.uniform(1,2.5); out=np.tanh(out)*.9; assert np.isfinite(out).all(); write(k,out,notes,hits,bpm,T0); return k,q['title'],len(notes),len(hits)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x:
        if A[0]=='test':
            for v in x.map(test,[(900+i,q) for i,q in enumerate(TEST)]): print(*v,flush=True)
        else:
            a,b=int(A[1]),int(A[2])
            for v in x.map(train,[(int(A[3] if len(A)>3 else 400)+i,TRAIN[i%len(TRAIN)]) for i in range(a,b) if len(A)>3 or i<len(TRAIN)]): print(*v,flush=True)
