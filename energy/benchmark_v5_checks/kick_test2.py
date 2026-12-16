"""Second kick/hat test, closer to real use: start from the drum-less (harmonic) version of each track
and add a realistic beat-aligned kick (click + pitched body), hats, or both. Each must score above
the drum-less version. Also re-checks MP3 re-encoding with the v5 flatness floor."""
import json, glob, importlib.util, numpy as np, soundfile as sf, librosa, scipy.signal as sps
from multiprocessing import Pool
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
v3=load('/mnt/project-files/energy/energy.py','v3'); v5=load('/mnt/project-files/energy/benchmark_v5_checks/energy_v5_candidate.py','v5')
from invariance import hats, rms, SR
def realkick(n,bpm,offset):
    L=int(0.25*SR); tt=np.arange(L)/SR
    f=45+120*np.exp(-tt/0.025); body=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-tt/0.09)
    rng=np.random.default_rng(1); click=sps.lfilter(*sps.butter(2,[1500/(SR/2),6000/(SR/2)],'band'),rng.standard_normal(L))*np.exp(-tt/0.003)
    k=body+0.5*click/np.abs(click).max(); out=np.zeros(n); t=offset
    while t*SR+L<n: s0=int(t*SR); out[s0:s0+L]+=k; t+=60/bpm
    return out
def prep(key,bpm):
    o,_=librosa.load(f'/tmp/inv/{key}__orig.wav',sr=SR); nd,_=librosa.load(f'/tmp/inv/{key}__nodrums.wav',sr=SR)
    _,beats=librosa.beat.beat_track(y=o,sr=SR,bpm=bpm,units='time'); off=float(beats[0]) if len(beats) else 0.0
    r=rms(o); k=realkick(len(o),bpm,off); h=hats(len(o),bpm,np.random.default_rng(0))
    K=k*(0.5*r/rms(k)); Hh=h*(0.1*r/rms(h))
    V={'nd+kick':nd+K,'nd+hats':nd+Hh,'nd+kick+hats':nd+K+Hh,'orig+kick':o+K}
    jobs=[]
    for nme,x in V.items():
        p=f'/tmp/inv/{key}__{nme}.wav'; sf.write(p,x.astype(np.float32),SR,subtype='FLOAT'); jobs.append((key,nme,p,bpm))
    for nme in ('orig','nodrums'): jobs.append((key,nme,f'/tmp/inv/{key}__{nme}.wav',bpm))
    jobs.append((key,'mp3_128k',f'/tmp/inv/{key}__mp3.mp3',bpm))
    return jobs
def run(j):
    key,nme,p,bpm=j; return key,nme,v3.analyse(p,bpm)['energy_raw'],v5.analyse(p,bpm)['energy_raw']
if __name__=='__main__':
    res=json.load(open('invariance_results.json'))
    keys=sorted({r[0] for r in res})
    meta=json.load(open('/mnt/project-files/energy/meta.json'))
    # recover bpm used: rerun same track list
    import pandas as pd; from mikbpm import lookup
    bpm={v['title'].replace(' ','_').replace('/','_'):v['bpm'] for v in meta.values()}
    mk=pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv')
    for _,row in mk.iterrows():
        b=lookup(row.title)
        if b: bpm[f'fma{row.id}']=float(b)
    with Pool(4) as p: jobs=sum(p.starmap(prep,[(k,bpm[k]) for k in keys]),[])
    with Pool(4) as p: out=p.map(run,jobs)
    json.dump(out,open('kick_test2_results.json','w')); print('done',len(out))
