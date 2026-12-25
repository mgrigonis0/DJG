"""doubtful starts (between .45 and .76): how often right, by whether the same key was already sounding and whether its overtones rise there"""
import sys,numpy as np,soundfile as sf,librosa; sys.path.insert(0,'own'); import score; from concurrent.futures import ProcessPoolExecutor
A,B=sys.argv[1:3]
def job(k):
    T=score.truth(k); y=sf.read(f'syn/syn{k}.wav',dtype='float32')[0].mean(1); y=librosa.resample(y,orig_sr=44100,target_sr=22050); S={w:20*np.log10(abs(librosa.stft(y,n_fft=w,hop_length=128))+1e-5) for w in(2048,4096)}; Z=[np.load(f'own/{g}_{k}.npy') for g in(A,B)]; O=.3*Z[0][0].T+.7*Z[1][0].T; N=.3*Z[0][1].T+.7*Z[1][1].T; t,p,s=score.peaks(O.astype(np.float32)); R=[]
    for a,b,c in zip(t,p,s):
        if c<.45: continue
        w=4096 if b<55 else 2048; f0=440*2**((b-69)/12); i=int(a*22050/128); d=int(w/128/2.5); r=[]
        if i-d-4<0 or i+d+6>=S[w].shape[1]: continue
        for h in range(1,9):
            q=f0*h*w/22050
            if q>w/2-3: break
            z=S[w][int(q)-(0 if h<2 else 1):int(q)+3]; r.append(z[:,i+d:i+d+5].mean(1).max()-z[:,i-d-4:i-d+1].mean(1).max())
        j=int(round(a*score.FPS)); bef=N[max(0,j-9):max(1,j-3),int(b)-21].mean(); aft=N[j+2:j+8,int(b)-21].mean() if j+8<len(N) else 0
        prev=t[(p==b)&(t<a-.02)&(s>.7)]; reg=0
        if len(prev)>2:                      # does it come at the same distance as the ones before
            gap=a-prev[-1]; dd=np.diff(prev[-6:]); reg=float((abs(dd-gap)<.02).mean())
        h=abs(T[:,0]-a)<.06; R.append([k,c,b,bef,aft,np.sort(r)[-3:].mean(),reg,(h&((T[:,1]-b)%12==0)).any(),(h&(T[:,1]==b)).any()])
    return R
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: R=np.array(sum(x.map(job,range(900,937)),[]),float)
    np.save('own/again.npy',R); c=R[:,1]
    for lo,hi in((.45,.55),(.55,.65),(.65,.76)):
        for nm,g in(('was sounding',R[:,3]>.5),('was silent',R[:,3]<.2)):
            for rn,rg in(('rise<3',R[:,5]<3),('3-8',(R[:,5]>=3)&(R[:,5]<8)),('>8',R[:,5]>=8)):
                m=(c>=lo)&(c<hi)&g&rg; m2=m&(R[:,6]>.5)
                print(lo,nm,rn,m.sum(),'name right',R[m,7].mean().round(2),'exact',R[m,8].mean().round(2),'| regular ones',m2.sum(),R[m2,7].mean().round(2) if m2.any() else '')
