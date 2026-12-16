import sys,time,numpy as np,librosa;sys.path.insert(0,'.');from fastmed import hpss_filters,hpss_masks
y,_=librosa.load('/mnt/project-files/energy/test_tracks_fma/Minus - Soveja [33253].mp3',sr=22050)
mag,ph=librosa.magphase(librosa.stft(y));h,p=hpss_filters(mag);print(h.flags.f_contiguous)
hpss_masks(h[:,:10].copy(order='F'),p[:,:10].copy(order='F'))
t=time.perf_counter();a=librosa.util.softmask(h,p,power=2,split_zeros=True);b=librosa.util.softmask(h,p*2.0,power=2,split_zeros=False);c=librosa.util.softmask(h**2,p**2,power=2,split_zeros=True);print('librosa',time.perf_counter()-t)
t=time.perf_counter();A,B,C=hpss_masks(h,p);print('fused',time.perf_counter()-t)
print([np.array_equal(x,X) and X.flags.f_contiguous==x.flags.f_contiguous for x,X in ((a,A),(b,B),(c,C))])
