"""how late the sound is compared with the written notes, from sudden loudness rises only; no listener involved. Checked on made tracks, where the answer is 0"""
import sys,json,numpy as np,soundfile as sf,scipy.signal as ss; sys.path.insert(0,'/home/user/w/own'); from concurrent.futures import ProcessPoolExecutor
def job(k):
    y,sr=sf.read(f'/home/user/w/syn/syn{k:03d}.wav',dtype='float32'); y=y.mean(1); H=110; f,t,S=ss.stft(y,sr,nperseg=1024,noverlap=1024-H,padded=False); L=np.log(1e-3*abs(S).max()+abs(S)); d=np.maximum(0,L[:,4:]-L[:,:-4]).sum(0); d=np.r_[0,0,d,0,0]; d-=ss.medfilt(d,401)
    T=json.load(open(f'/home/user/w/syn/syn{k:03d}.truth.json')); q=np.array([a['time'] for a in T['notes']]+[h[0] for h in T['hits']]); lags=np.arange(-4,37); i=np.round(q*sr/H).astype(int)
    def best(i):
        c=np.array([d[np.clip(i+l,0,len(d)-1)].mean() for l in lags]); c=np.convolve(c,np.ones(5)/5,'same'); return lags[c.argmax()]*H/sr*1000,c.max()/(c.std()+1e-9)
    n=len(y)/sr; q3=[best(i[(q>=a*n/3)&(q<(a+1)*n/3)])[0] if ((q>=a*n/3)&(q<(a+1)*n/3)).sum()>5 else np.nan for a in range(3)]; return k,*best(i),q3
if __name__=='__main__':
    with ProcessPoolExecutor(2) as x:
        for k,a,s,q in x.map(job,[24,27,30,410,450,1005,1050]+list(range(900,937))): print(k,round(a),'sharp',round(s,1),'thirds',np.round(q))
