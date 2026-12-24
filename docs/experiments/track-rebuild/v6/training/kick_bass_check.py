import sys; A=sys.argv[1:]; sys.argv=['x']; sys.path.insert(0,'/home/user/w/v6'); import os; sys.path.append('/home/user/w/v5'); from cancel import drums_out; from kickwave import kick_low; import numpy as np,soundfile as sf,scipy.signal as ss; from learnhits import hits_of,path; from truths import SETS
from concurrent.futures import ProcessPoolExecutor
so=ss.butter(4,[25,180],'bp',fs=44100,output='sos'); L=lambda x:ss.sosfiltfilt(so,x,axis=1); P=lambda x:10*np.log10((x**2).mean()+1e-12)
st=lambda f:(lambda y:np.stack([y,y]) if y.ndim==1 else y.T)(sf.read(f,dtype='float32')[0])
def job(n):
    if not os.path.exists(path(n)+'.drums.wav'): return None
    y,d=st(path(n)+'.wav'),st(path(n)+'.drums.wav'); m=min(y.shape[1],d.shape[1]); y,d=y[:,:m],d[:,:m]; r=y-d; K=hits_of(n)[1]
    if len(K)<8: return None
    low=np.cumsum(np.pad((L(y)**2).mean(0),(1,0))); lv=np.array([10*np.log10((low[min(m,int(t*44100)+4400)]-low[int(t*44100)])/4400+1e-12) for t in K]); H=[(t,v-np.median(lv)) for t,v in zip(K,lv)]
    R=L(r); f=lambda z:P(L(z)-R)-P(R); M=drums_out(y,[(t,0,g) for t,g in H],{0:150},tight=True); o={'now':f(M)}
    k,q,_=kick_low(y,H,least=0.); o['wave']=f(y-k); k,q,_=kick_low(y,H); o['final']=f(M) if k is None else f(drums_out(y-k,[(t,0,g) for t,g in H],{0:150},floor_hz={0:150},tight=True)); return n,o,np.median(q)
if __name__=='__main__':
    S=SETS['DEV']+SETS['VAL']
    with ProcessPoolExecutor(3) as x: o=[v for v in x.map(job,S) if v]
    print('alike',[(v[0][:8],round(float(v[2]),2)) for v in o])
    for k in o[0][1]: print(f'{k:12}',np.round([v[1][k] for v in o],1),round(float(np.mean([v[1][k] for v in o])),2))
