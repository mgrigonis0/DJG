import sys,time,numpy as np,librosa,scipy.ndimage as nd
sys.path.insert(0,'.');from fastmed import hpss_filters
y,_=librosa.load(sys.argv[1],sr=22050,mono=True);S=np.abs(librosa.stft(y))
hpss_filters(S[:40,:100])
t=time.perf_counter();h,p=hpss_filters(S);print('numba both',round(time.perf_counter()-t,2))
print(np.array_equal(h,nd.median_filter(S,size=(1,31),mode='reflect')),np.array_equal(p,nd.median_filter(S,size=(31,1),mode='reflect')))
r=np.random.default_rng(0).random((50,40)).astype(np.float32);r[:,::3]=0.5
from fastmed import median_last
print('rand',np.array_equal(median_last(r,31),nd.median_filter(r,size=(1,31),mode='reflect')))
