import sys,time,numpy as np,librosa,scipy.signal as ss
sys.path.insert(0,'.');import fastpyin
for path in sys.argv[1:]:
    y,_=librosa.load(path,sr=22050,mono=True);yh=librosa.effects.harmonic(y,margin=2.0)
    b,a=ss.butter(6,280/(22050/2));yl=ss.filtfilt(b,a,yh);yl=librosa.resample(yl,orig_sr=22050,target_sr=4000)
    f=lambda:librosa.pyin(yl,fmin=38,fmax=260,sr=4000,frame_length=512,hop_length=64,center=True,resolution=0.1)
    import librosa.core.pitch as P; orig=getattr(P,'__pyin_helper')
    setattr(P,'__pyin_helper',orig); f()
    t=time.perf_counter();r0=f();t0=time.perf_counter()-t
    fastpyin.install(); f()
    t=time.perf_counter();r1=f();t1=time.perf_counter()-t
    setattr(P,'__pyin_helper',orig)
    print(path.split('/')[-1][:30],'orig %.2f fast %.2f'%(t0,t1),[np.array_equal(a,b,equal_nan=True) for a,b in zip(r0,r1)],flush=True)
