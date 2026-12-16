"""Section-order test without human labels. From each real track, build a 96 s arrangement out of the
same 32 s of music:  breakdown (drums removed) -> build-up (drums removed + accelerating snare roll +
rising noise sweep, no kick) -> drop (the original 32 s).  Correct order is known by construction.
Pass if the section curve averages drop > build-up > breakdown (4 s at each edge ignored)."""
import json, importlib.util, numpy as np, soundfile as sf, librosa, scipy.signal as sps
from multiprocessing import Pool
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
v3=load('/mnt/project-files/energy/energy.py','v3'); v5=load('/mnt/project-files/energy/benchmark_v5_checks/energy_v5_candidate.py','v5')
from invariance import rms, SR
L=32
def snare_roll(n,bpm,rng):
    out=np.zeros(n); b,a=sps.butter(2,[180/(SR/2),5000/(SR/2)],'band'); D=int(0.08*SR); env=np.exp(-np.arange(D)/(0.02*SR))
    beat=60/bpm; t=0.0; dur=n/SR
    while t*SR+D<n:
        frac=t/dur; step=beat/2 if frac<0.5 else beat/4 if frac<0.8 else beat/8
        s0=int(t*SR); out[s0:s0+D]+=(0.3+0.7*frac)*sps.lfilter(b,a,rng.standard_normal(D))*env; t+=step
    return out
def riser(n,rng):
    x=rng.standard_normal(n); out=np.zeros(n); blk=int(0.25*SR)
    for i in range(0,n,blk):
        frac=i/n; fc=500*16**frac; b,a=sps.butter(2,min(fc,10000)/(SR/2),'high')
        out[i:i+blk]=sps.lfilter(b,a,x[i:i+blk])*(0.2+frac)
    return out
def make(key,bpm):
    o,_=librosa.load(f'/tmp/inv/{key}__orig.wav',sr=SR); nd,_=librosa.load(f'/tmp/inv/{key}__nodrums.wav',sr=SR)
    s0=int(0.45*len(o)); seg=o[s0:s0+L*SR]; hs=nd[s0:s0+L*SR]; r=rms(seg); rng=np.random.default_rng(2)
    sn=snare_roll(len(seg),bpm,rng); rs=riser(len(seg),rng)
    build=hs+sn*(0.25*r/rms(sn))+rs*(0.12*r/rms(rs))
    y=np.concatenate([hs,build,seg]); p=f'/tmp/inv/{key}__arrangement.wav'; sf.write(p,y.astype(np.float32),SR,subtype='FLOAT')
    out={}
    for nm,m in (('v3',v3),('v5',v5)):
        r_=m.analyse(p,bpm); c=np.array(r_['curve']); st=r_['curve_step_s']; e=int(4/st); n=int(L/st)
        out[nm]=[float(c[i*n+e:(i+1)*n-e].mean()) for i in range(3)]+[float(np.array(r_['tension'])[n+e:2*n-e].mean())]
    return key,out
if __name__=='__main__':
    import pandas as pd; from mikbpm import lookup
    keys=sorted({r[0] for r in json.load(open('invariance_results.json'))})
    meta=json.load(open('/mnt/project-files/energy/meta.json'))
    bpm={v['title'].replace(' ','_').replace('/','_'):v['bpm'] for v in meta.values()}
    for _,row in pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv').iterrows():
        b=lookup(row.title)
        if b: bpm[f'fma{row.id}']=float(b)
    with Pool(4) as p: res=dict(p.starmap(make,[(k,bpm[k]) for k in keys]))
    json.dump(res,open('section_test_results.json','w'))
    for nm in ('v3','v5'):
        ok=sum(1 for v in res.values() if v[nm][2]>v[nm][1]>v[nm][0])
        print(nm,'drop>build>breakdown in',ok,'of',len(res))
        for k,v in res.items(): print('  ',k,np.round(v[nm],2))
