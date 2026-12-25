"""a second opinion on every possible start. Learned only on generated tracks the listener never saw, checked on the 37 songs.
python3 own/second.py a2 a7e2"""
import sys,numpy as np,soundfile as sf,librosa; sys.path.insert(0,'own'); import score; from concurrent.futures import ProcessPoolExecutor
A,B=sys.argv[1:3]; NAMES='score one two before after rise low_rise risen loud reg key octave_below twelfth_below below24 octave_above starts'.split()
def features(y,O,N,Z1,Z2,t,p,s):
    """y at 22050 Hz mono; O,N,Z1,Z2: frames x 88; t,p,s: possible starts"""
    S={w:20*np.log10(abs(librosa.stft(y,n_fft=w,hop_length=128))+1e-5) for w in(2048,4096)}; top={w:np.percentile(S[w].max(0),95) for w in S}; R=[]; L=len(O)
    for a,b,c in zip(t,p,s):
        w=4096 if b<55 else 2048; f0=440*2**((b-69)/12); i=int(a*22050/128); d=int(w/128/2.5); r=[]; l=[]; M=S[w].shape[1]; i1,i2=min(M-1,i+d),min(M,i+d+5); j1,j2=max(0,i-d-4),max(1,i-d+1); i1=min(i1,i2-1)
        for h in range(1,9):
            q=int(f0*h*w/22050)
            if q>w/2-4: break
            z=S[w][q-(0 if h<2 else 1):q+3]; u=z[:,i1:i2].mean(1).max(); r.append(u-z[:,j1:j2].mean(1).max()); l.append(u-top[w])
        r=np.array(r+[0]*(8-len(r)))
        j=int(round(a*score.FPS)); n=int(b)-21; bef=N[max(0,j-9):max(1,j-3),n].mean(); aft=N[min(L-1,j+2):j+8,n].mean() if j+2<L else 0; near=O[max(0,j-2):j+3]; at=lambda v:near[:,v].max() if 0<=v<88 else 0
        pv=t[(p==b)&(t<a-.02)&(s>.7)]; reg=float((abs(np.diff(pv[-6:])-(a-pv[-1]))<.02).mean()) if len(pv)>2 else 0
        R.append([c,Z1[max(0,j-1):j+2,n].max(),Z2[max(0,j-1):j+2,n].max(),bef,aft,np.sort(r)[-3:].mean(),r[:2].max(),(r>3).mean(),max(l),reg,b,at(n-12),at(n-19),at(n-24),at(n+12),(near.max(0)>.5).sum()])
    return np.array(R,np.float32).reshape(-1,len(NAMES))
def job(k):
    T=score.truth(k); y=sf.read(f'syn/syn{k}.wav',dtype='float32')[0].mean(1); y=librosa.resample(y,orig_sr=44100,target_sr=22050); Z=[np.load(f'own/{g}_{k}.npy') for g in(A,B)]; O=.3*Z[0][0].T+.7*Z[1][0].T; N=.3*Z[0][1].T+.7*Z[1][1].T; t,p,s=score.peaks(O.astype(np.float32)); g=s>.4; t,p,s=t[g],p[g],s[g]
    X=features(y,O,N,Z[0][0].T,Z[1][0].T,t,p,s); h=[abs(T[:,0]-a)<.06 for a in t]; nm=np.array([(q&((T[:,1]-b)%12==0)).any() for q,b in zip(h,p)]); ex=np.array([(q&(T[:,1]==b)).any() for q,b in zip(h,p)]); return np.c_[np.full(len(t),k),nm,ex,X]
if __name__=='__main__':
    import os,lightgbm as lgb; from sklearn.linear_model import LogisticRegression
    G=[k for k in[*range(6288,6340),*range(7300,7340)] if os.path.exists(f'own/{B}_{k}.npy') and os.path.exists(f'syn/syn{k}.wav')]
    with ProcessPoolExecutor(4) as x: tr=np.concatenate(list(x.map(job,G))); te=np.concatenate(list(x.map(job,range(900,937))))
    np.save('own/second_tr.npy',tr); np.save('own/second_te.npy',te); print(len(tr),len(te),tr[:,1:3].mean(0),te[:,1:3].mean(0))
