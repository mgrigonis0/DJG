import sys,pickle; sys.path.insert(0,'/home/user/w/v5'); sys.argv=['x']
from learnhits import *; import analyse as an; from hits import attack
from concurrent.futures import ProcessPoolExecutor
OWN={'blue':('bg/blue.mp3','bg/grid_blue.json')}
def one(n):
    import librosa
    ms=pickle.load(open('/home/user/w/v5/m_hits.pk','rb'))
    if n in OWN: y=librosa.load('/home/user/w/'+OWN[n][0],sr=44100,mono=False)[0]; ib=60/json.load(open('/home/user/w/'+OWN[n][1]))[0]['bpm']; t,X=measure(y,ib); K=None
    else: y=sf.read(path(n)+'.wav',dtype='float32')[0]; y=np.stack([y,y]) if y.ndim==1 else y.T; d=D(n); t,X,ib,K=d['t'],d['X'],float(d['ib']),d['K']
    P=opinion([m.predict for m in ms],t,X,ib); k=[u for u,g in an.find_kicks(y)]; tr=np.array([max([P[j,1] for j in np.flatnonzero(abs(t-u)<.04)] or [0]) for u in k]); th=np.array([max([P[j,0] for j in np.flatnonzero(abs(t-u)<.04)] or [0]) for u in k]); m=[attack(y,t[i]) for i in choose(t,P[:,1],.3)]; return n,np.array(k),tr,th,np.array(m),K,ib
if __name__=='__main__':
    with ProcessPoolExecutor(3) as x: R=list(x.map(one,['blue']+SETS['VAL']+SYNV))
    pickle.dump(R,open('/home/user/w/v5/kickfam.pk','wb'))
    for n,k,tr,th,m,K,ib in R:
        good=np.array([K is None or (len(K)>0 and abs(K-u).min()<.035) for u in k]); 
        bt=(np.abs(((k-k[0])/ib+.5)%1-.5)<.08).mean() if len(k) else 0
        print(f'{n[:18]:18} shape {len(k)} true {good.sum()} trust pct',np.round(np.percentile(tr,(10,25,50,75,90)),2) if len(k) else '', 'hit trust',np.round(np.percentile(th,(10,50)),2) if len(k) else '','on beat grid',round(bt,2),'model',len(m),'of',None if K is None else len(K))
