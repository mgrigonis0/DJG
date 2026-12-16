import sys,json,importlib.util,numpy as np,glob,os
from multiprocessing import Pool
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def work(f):
    v2=load('/mnt/project-files/energy/energy.py','e2'); v1=load('/mnt/project-files/energy/energy_v1.py','e1')
    import librosa
    y,_=librosa.load(f,sr=22050); bpm=v2.felt_bpm(y)
    a=v2.analyse(f,bpm); b=v1.analyse(f,bpm)
    return os.path.basename(f)[:-4],dict(v2=a['energy'],v2raw=a['energy_raw'],v1=b['energy'],bpm=bpm,curve=a['curve'],ing=a['ingredients_0to1'])
if __name__=='__main__':
    fs=sorted(glob.glob('audio/*.wav'))
    with Pool(4) as p: res=dict(p.map(work,fs))
    json.dump(res,open('results.json','w'))
    print(len(res))
