"""Section-order test, cleaner build: the 32 s 'drop' is the window of the original with the strongest
kick; breakdown/build use a stricter drum removal (HPSS margin 3, which also strips the kick's sub tail
that margin 1 left in). Saves raw features + kick of each 96 s arrangement so curve variants can be
compared offline."""
import json, pickle, importlib.util, numpy as np, soundfile as sf, librosa
from multiprocessing import Pool
s=importlib.util.spec_from_file_location('v5','/mnt/project-files/energy/benchmark_v5_checks/energy_v5_candidate.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
from section_test import snare_roll, riser, rms, SR, L
def make(key,bpm):
    o,_=librosa.load(f'/tmp/inv/{key}__orig.wav',sr=SR)
    k=en.kick_presence(o,bpm); n=int(L/en.STEP_S)
    m=np.convolve(k,np.ones(n)/n,'valid'); i0=int(np.argmax(m)); s0=int(i0*en.STEP_S*SR)
    seg=o[s0:s0+L*SR]; hs=librosa.effects.harmonic(seg,margin=3.0); r=rms(seg); rng=np.random.default_rng(2)
    sn=snare_roll(len(seg),bpm,rng); rs=riser(len(seg),rng)
    build=hs+sn*(0.25*r/rms(sn))+rs*(0.12*r/rms(rs))
    y=np.concatenate([hs,build,seg]); sf.write(f'/tmp/inv/{key}__arr2.wav',y.astype(np.float32),SR,subtype='FLOAT')
    return key,(en.raw_features(y),en.kick_presence(y,bpm),float(m[i0]))
if __name__=='__main__':
    import pandas as pd; from mikbpm import lookup
    keys=sorted({r[0] for r in json.load(open('invariance_results.json'))})
    meta=json.load(open('/mnt/project-files/energy/meta.json'))
    bpm={v['title'].replace(' ','_').replace('/','_'):v['bpm'] for v in meta.values()}
    for _,row in pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv').iterrows():
        b=lookup(row.title)
        if b: bpm[f'fma{row.id}']=float(b)
    with Pool(4) as p: res=dict(p.starmap(make,[(k,bpm[k]) for k in keys]))
    pickle.dump(res,open('/tmp/cache/arr2.pkl','wb')); print('done',len(res))
