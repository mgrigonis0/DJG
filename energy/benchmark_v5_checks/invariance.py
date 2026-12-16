"""Pass/fail behaviour tests for the v3 energy model (no human data).
Each real track is altered in a controlled way and re-scored:
  must barely move : gain -6/-12 dB, 128 kbps MP3 re-encode, 20 s silence padding
  must go up       : add a hi-hat layer, add a four-on-the-floor kick
  must go down     : remove the drums (harmonic part only), 800 Hz low-pass (DJ filter sweep held)
"""
import sys, json, os, subprocess, importlib.util, numpy as np, soundfile as sf, librosa, scipy.signal as sps
from multiprocessing import Pool
s=importlib.util.spec_from_file_location('e3','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
SR=en.SR; TMP='/tmp/inv'

def hats(n, bpm, rng):
    out=np.zeros(n); step=60/bpm/4; L=int(0.04*SR)
    b,a=sps.butter(4,7000/(SR/2),'high'); env=np.exp(-np.arange(L)/(0.012*SR))
    t=0.0; i=0
    while t*SR+L<n:
        g=1.0 if i%4==2 else 0.45            # open-ish offbeat accent + quieter 16ths
        s0=int(t*SR); out[s0:s0+L]+=g*sps.lfilter(b,a,rng.standard_normal(L))*env
        t+=step; i+=1
    return out
def kicks(n, bpm):
    out=np.zeros(n); L=int(0.3*SR); tt=np.arange(L)/SR
    f=50+100*np.exp(-tt/0.03); ph=2*np.pi*np.cumsum(f)/SR; k=np.sin(ph)*np.exp(-tt/0.12)
    t=0.0
    while t*SR+L<n: s0=int(t*SR); out[s0:s0+L]+=k; t+=60/bpm
    return out
rms=lambda x: np.sqrt(np.mean(x**2))+1e-12

def variants(key, path, bpm):
    y,_=librosa.load(path, sr=SR, mono=True); rng=np.random.default_rng(0); r=rms(y); V={}
    V['orig']=y
    V['gain-6']=y*10**(-6/20); V['gain-12']=y*10**(-12/20)
    z=np.zeros(int(20*SR)); V['pad20s']=np.concatenate([z,y,z])
    h=hats(len(y),bpm,rng); V['+hats']=y+h*(0.1*r/rms(h))
    k=kicks(len(y),bpm); V['+kick']=y+k*(0.5*r/rms(k))
    H,_=librosa.effects.hpss(y); V['nodrums']=H
    b,a=sps.butter(4,800/(SR/2)); V['lowpass800']=sps.lfilter(b,a,y)
    jobs=[]
    for name,x in V.items():
        p=f'{TMP}/{key}__{name}.wav'; sf.write(p, x.astype(np.float32), SR, subtype='FLOAT'); jobs.append((key,name,p,bpm))
    # MP3 re-encode of the original
    p=f'{TMP}/{key}__orig.wav'; m=f'{TMP}/{key}__mp3.mp3'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',p,'-b:a','128k',m],check=True)
    jobs.append((key,'mp3_128k',m,bpm))
    return jobs

def run(job):
    key,name,p,bpm=job
    r=en.analyse(p,bpm); return key,name,r['energy_raw'],r['energy_peak'],r['energy_low']

if __name__=='__main__':
    meta=json.load(open('/mnt/project-files/energy/meta.json'))
    tracks=[(v['title'], f'/mnt/project-files/uploads/hearth/{k}', v['bpm']) for k,v in meta.items()]
    from mikbpm import lookup  # FMA tracks: Mixed In Key tempo
    import pandas as pd
    mk=pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv').sort_values('ours')
    for _,row in mk.iloc[::5].iterrows():
        b=lookup(row.title)
        if b: tracks.append((f'fma{row.id}', f'/tmp/fma/audio/{row.id}.mp3', float(b)))
    with Pool(2) as pool: jobs=sum(pool.starmap(variants, [(t.replace(' ','_').replace('/','_'),p,b) for t,p,b in tracks]),[])
    with Pool(4) as pool: res=pool.map(run, jobs)
    json.dump(res, open('invariance_results.json','w'))
    print('done', len(res))
