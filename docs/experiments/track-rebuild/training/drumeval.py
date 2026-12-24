"""are the drum hits caught: true hits read from the isolated drum recording, found hits from the full mix. drumeval.py tag songs"""
import sys,json,numpy as np,soundfile as sf,os; sys.path.insert(0,'/home/user/w/v5')
import scipy.signal as ss, scipy.ndimage as nd
def true_hits(n):
    y=sf.read(f'/home/user/w/ref/ex/{n}.drums.wav',dtype='float32')[0]; SR=44100; o=[]
    for nm,lo,hi in(('low',30,120),('mid',300,3000),('high',6000,15000)):
        x=ss.sosfilt(ss.butter(4,[lo,hi],'band',fs=SR,output='sos'),y); w=900 if nm=='low' else 220; e=nd.uniform_filter1d(x**2,w)[::88]; L=10*np.log10(e+1e-9); L=np.maximum(L,np.percentile(L,99.5)-(24 if nm=='low' else 30)); k=8 if nm=='low' else 4; d=np.r_[np.zeros(k),L[k:]-L[:-k]]; pk=ss.find_peaks(d,height=8,distance=25)[0]; o.append((nm,pk*88/SR,L[np.minimum(len(L)-1,pk+3)]))
    return o
if __name__=='__main__':
    T={}
    for n in sys.argv[2:]:
        if not os.path.exists(f'/home/user/w/ref/ex/{n}.drums.wav'): continue
        R=json.load(open(f'/home/user/w/v5/out/{sys.argv[1]}_{n}.json')); H=R['drums']['hits']; h=np.array(sorted({round(q[0],3) for q in H}) or [-9.]); k=np.array([q[0] for q in H if q[1].startswith('kick')] or [-9.]); o=true_hits(n); al=np.sort(np.concatenate([v[1] for v in o]+[[-9.]])); s=[]
        for nm,t,_ in o: f=k if nm=='low' else h; c=sum(abs(f-u).min()<.035 for u in t); s.append(f'{nm} {c}/{len(t)}'); T.setdefault(nm,[0,0]); T[nm][0]+=c; T[nm][1]+=len(t)
        bad=sum(abs(al-u).min()>.04 for u in h); T.setdefault('false',[0,0]); T['false'][0]+=bad; T['false'][1]+=len(h); cnt={}
        for q in H: cnt[q[1]]=cnt.get(q[1],0)+1
        print(f'{n[:18]:18}',*s,'| hits with nothing in the drum recording',f'{bad}/{len(h)}',cnt)
    print('ALL',{k:f'{100*a/max(1,b):.0f}% of {b}' for k,(a,b) in T.items()})
