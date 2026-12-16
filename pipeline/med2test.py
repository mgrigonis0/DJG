import sys,time,numpy as np,librosa,scipy.ndimage as nd;sys.path.insert(0,'.')
import fastmed,fastmed2
y,_=librosa.load('/mnt/project-files/energy/test_tracks_fma/Minus - Soveja [33253].mp3',sr=22050);S=np.abs(librosa.stft(y))
fastmed2.hpss_filters(S[:, :200].copy(order='F'));fastmed.hpss_filters(S[:,:200].copy(order='F'))
t=time.perf_counter();h1,p1=fastmed.hpss_filters(S);print('v1',time.perf_counter()-t)
t=time.perf_counter();h2,p2=fastmed2.hpss_filters(S);print('v2',time.perf_counter()-t)
print(np.array_equal(h1,h2),np.array_equal(p1,p2),h2.flags.f_contiguous,p2.flags.f_contiguous)
r=np.random.default_rng(1).random((37,53)).astype(np.float32);r[::4]=.5
print('rand',np.array_equal(fastmed2.median_axis0(r,31),nd.median_filter(r,size=(31,1),mode='reflect')))
