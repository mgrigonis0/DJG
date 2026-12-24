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
def write(k,y,notes,hits,bpm,t0):
    n=f'{W}syn/syn{k:03d}'; sf.write(n+'.wav',y.astype(np.float32),SR,subtype='FLOAT' if k<2000 else 'PCM_16'); json.dump(dict(notes=notes,hits=hits),open(n+'.truth.json','w')); ib=60/bpm; json.dump([dict(time=t0%(4*ib),bpm=bpm,sure=True)],open(n+'.grid.json','w'))
def test(a):
    k,q=a; N,bpm=read(W+'cc0/oga/f/'+q['mid']); import librosa; y,_=librosa.load(W+'cc0/oga/f/'+q['aud'],sr=SR,mono=False); y=np.atleast_2d(y); y=np.vstack([y,y]) if len(y)==1 else y; b=q['b']+q.get('lag',0)/1000; r=q['r']; D=y.shape[1]/SR; s=np.array([n[0]*r+b for n in N]); c=max((u for u in np.arange(0,max(1,D-59),5)),key=lambda u:((s>=u)&(s<u+60)).sum()); y=y[:,int(c*SR):int((c+60)*SR)]; L=y.shape[1]/SR
    J=[(n[0]*r+b-c,min(L,n[1]*r+b-c),*n[2:]) for n in N]; J=[n for n in J if 0<=n[0]<L-.05]
    write(k,y.T,[dict(sound=f'ch{n[3]}',time=round(n[0],4),held=round(max(.03,n[1]-n[0]),3),pitch=n[2]) for n in J if n[3]!=9],[[round(n[0],4),KIT.get(n[2],'perc')] for n in J if n[3]==9],bpm/r,b-c); return k,q['author'],q['title'],round(L),len(J)
def train(a):
    k,q=a; r=np.random.default_rng(5000+k); N,bpm=read(W+'cc0/oga/f/'+q['mid']); sp=r.uniform(.85,1.2); bpm*=sp; N=[(n[0]/sp,n[1]/sp,*n[2:]) for n in N]; ib=60/bpm; L=36.; end=max(n[1] for n in N); st=np.array([n[0] for n in N]); bars=np.arange(0,max(.1,end-L*.8),4*ib); w=np.array([((st>=u)&(st<u+L)).sum() for u in bars])+1.; c=float(r.choice(bars,p=w/w.sum())); T0=r.uniform(.05,.5); tr=int(r.integers(-5,7)); M=int((L+1)*SR); mix={}; notes=[]; hits=[]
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
            pr=r.choice([0,0,.15,.4,.9]); div=float(r.choice([.25,.25,1/3,.5,.125])); gate=r.uniform(.4,1); U=[]
            for n in V:
                m=int((n[1]-n[0])/(div*ib)+.2)
                if m>1 and r.random()<pr: U+=[(n[0]+j*div*ib,min(n[1],n[0]+(j+gate)*div*ib),*n[2:5],int(np.clip(n[5]*r.uniform(.6,1.1),15,127))) for j in range(min(m,32))]
                else: U.append(n)
            J2[c_]=U
            if r.random()<.25: o=int(r.choice([0,0,12,-12])); g=r.uniform(.4,1); J2[c_+20]=[(n[0]+r.normal(0,.004),n[1],n[2]+o,c_+20,n[4],int(max(15,n[5]*g))) for n in U]
        ch=J2
    for c_,V in ch.items():
        if c_==9: continue
        p=np.median([n[2] for n in V]); d=np.median([n[1]-n[0] for n in V]); role='bass' if p<48 else 'pad' if d>1.5 and r.random()<.7 else str(r.choice(['chord','lead','arp'])); inst=k>=1000 and r.random()<(.65 if k<2000 else .75); s=struck(r,role) if inst else patch(r,role); s['vib']*=1. if inst else .5
        many=[0.]
        if k>=2000 and inst and s['kind'] in('blow','bow') and r.random()<.45: many=list(r.uniform(-.14,.14,int(r.integers(2,5)))); s['att']=r.uniform(.02,.16)      # a section of players, or slow bows
        for n in V:
            pi=n[2]+tr; 
            if not 24<=pi<=104: continue
            t=T0+n[0]-c
            if t>T0+L-.05: continue
            d=min(max(.05,n[1]-n[0]),T0+L-t); fq=440*2**((pi-69+det)/12); [add(f'{role}{c_}',(sound(r,s,fq*2**(w/12),d,n[5]/127) if inst else play(r,s,fq,d,1.))*db(20*np.log10(max(n[5],20)/100))/len(many)**.5,t+(abs(r.normal(0,.008)) if len(many)>1 else 0)) for w in many]; notes.append(dict(sound=f'{role}{c_}',time=round(t,4),held=round(d,3),pitch=int(pi)))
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
    out=np.zeros((M,2)); duck=np.ones(M); kt=[h[0] for h in hits if h[1]=='kick']
    if r.random()<.4:
        dp,rl=r.uniform(.2,.8),r.uniform(.08,.25)
        for u in kt: i=int(u*SR); m=min(M-i,int(ib*SR)); duck[i:i+m]=1-dp*np.exp(-np.arange(m)/SR/rl)
    ir=np.stack([noise(r,int(1.5*SR),200,7000) for _ in(0,1)],1)*np.exp(-np.arange(int(1.5*SR))/SR/(r.uniform(.08,.5) if k<2000 or r.random()<.7 else r.uniform(.5,1.)))[:,None]; ir/=np.sqrt((ir**2).sum(0)); LV=dict(bass=(-16,-9),chord=(-22,-13),pad=(-26,-15),lead=(-22,-12),arp=(-24,-14))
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
