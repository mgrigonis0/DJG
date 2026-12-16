import sys,time,numpy as np,librosa;sys.path.insert(0,'.');import djg_fast as F
for p in open('./tracks.txt').read().split('\n')[:9]:
    t=time.perf_counter();a,_=librosa.load(p,sr=22050,mono=True);t1=time.perf_counter();b,_=F.load_mono(p);t2=time.perf_counter()
    print(np.array_equal(a,b),a.dtype==b.dtype,round(t1-t,2),round(t2-t1,2))
