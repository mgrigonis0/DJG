"""60 busiest seconds of every mshoxxDB song: audio, true notes with how loud each one is in the mix, and the octave each instrument really sounds in"""
import json,glob,os,numpy as np,soundfile as sf
from concurrent.futures import ProcessPoolExecutor
SR=44100; X='/home/user/w/ref/ms/x/'; O='/home/user/w/ref/ex/'; dB=lambda v:10*np.log10(v+1e-14)
def lev(x,f,t,d):                                        # power at frequency f from t for d seconds
    a=int(t*SR); n=int(d*SR); s=x[max(0,a):a+n]
    if len(s)<800 or f>18000: return 1e-14
    w=np.hanning(len(s)); return abs((s*w*np.exp(-2j*np.pi*f*np.arange(len(s))/SR)).sum())**2/(w.sum()**2)*2
PART=len(__import__('sys').argv)>1
def one(r):
    n=r['id']; mix=sf.read(r['mix'],dtype='float32')[0]; mix=mix if mix.ndim==1 else mix.mean(1); T=len(mix)/SR
    al=np.array([q['t'] for s in r['stems'].values() for q in s['notes']]); st=np.arange(0,max(1,T-60),4.); a=float(st[int(np.argmax([((al>=s)&(al<s+60)).sum() for s in st]))]); a=float([v for v in sorted(st,key=lambda s:-((al>=s)&(al<s+60)).sum()) if abs(v-a)>=60 or v==st[-1] and abs(v-a)>40][0]) if PART else a; b=min(T,a+60); out=[]; info={}
    lag=np.median([s['check']['lag_ms'] for s in r['stems'].values() if s['check'] and s['check']['sharp']>5 and abs(s['check']['lag_ms'])<60] or [-12])/1000
    for s,v in r['stems'].items():
        y=sf.read(f"{os.path.dirname(r['mix'])}/{n}_{s}.flac",dtype='float32')[0]; y=y if y.ndim==1 else y.mean(1); N=v['notes']
        # sounding octave: levels at subharmonics and odd multiples, on notes that play without company in their own stem
        E=np.array([q['t']+q['d'] for q in N]); S=np.array([q['t'] for q in N]); lone=[q for q in N if q['d']>.09 and ((S<q['t']+q['d']-.02)&(E>q['t']+.02)).sum()==1]; pick=(lone if len(lone)>5 else [q for q in N if q['d']>.09])[:80]; R=[]
        for q in pick:
            f=440*2**((q['p']-69)/12); t=q['t']+lag+.03; d=min(q['d'],.35); R.append([dB(lev(y,f*k,t,d)) for k in(.25,.5,.75,1,1.5,2,3,4)])
        M=np.median(np.array(R)-np.array(R).max(1,keepdims=True),0) if R else np.zeros(8); off=0
        if max(M[1],M[4])>-22 and len(lone)>5: off=-12
        if len(lone)>5 and off==-12 and max(M[0],M[2])>-14: off=-24
        if off==0 and M[3]<-30 and M[6]<-30: off=12
        info[s]=dict(off=off,lone=len(lone),rel=[round(float(v)) for v in M])
        for q in N:
            t=q['t']+lag-a
            if t+q['d']<.05 or t>60: continue
            i=int((t+a)*SR); j=i+int(min(max(q['d'],.08),.4)*SR); e=(y[i:j]**2).mean()/( (mix[i:j]**2).mean()+1e-12) if j<=len(y) and i>=0 and j-i>100 else 0
            out.append(dict(time=round(t,4),held=round(q['d'],3),pitch=q['p']+off,sound=s,rel_db=round(float(dB(e)),1),level=round(float(dB((y[i:j]**2).mean())) if 0<=i<j-100 and j<=len(y) else -99,1)))
    sf.write(O+n+(PART*'_b')+'.wav',mix[int(a*SR):int(b*SR)],SR,subtype='FLOAT'); dr=f"{os.path.dirname(r['mix'])}/{n}_drums.flac"
    if os.path.exists(dr): d=sf.read(dr,dtype='float32')[0]; sf.write(O+n+(PART*'_b')+'.drums.wav',(d if d.ndim==1 else d.mean(1))[int(a*SR):int(b*SR)],SR,subtype='FLOAT')
    json.dump(dict(id=n,start=a,lag=float(lag),notes=sorted(out,key=lambda q:q['time']),info=info),open(O+n+(PART*'_b')+'.truth.json','w')); return n,a,round(float(lag),3),len(out),info
if __name__=='__main__':
    D=json.load(open('/home/user/w/v5/truth.json'))['ms'];D=[r for r in D if not PART or r['id'] in __import__('sys').argv[1:]]
    with ProcessPoolExecutor(4) as x:
        for r in x.map(one,D): print(*r[:4]); [print('    ',s,v) for s,v in r[4].items()]
