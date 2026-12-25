"""how often the notes added in the later step (leftover lines) are right, on the 37 songs"""
import pickle,json,sys,numpy as np; sys.path.insert(0,'own'); import score
R=[]
for k in range(900,937):
    g=[(q['t'],q['p']) for q in pickle.load(open(f'v5/out/{sys.argv[1]}_syn{k}_1a.pk','rb'))['N']]; T=score.truth(k)
    for n in json.load(open(f'v5/out/{sys.argv[1]}_syn{k}.json'))['notes']:
        if not any(p==n['pitch'] and abs(t-n['time'])<.02 for t,p in g): h=abs(T[:,0]-n['time'])<.06; d=T[:,1]-n['pitch']; R.append((n['held'],(h&(d%12==0)).any(),(h&(d==0)).any(),((T[:,0]<n['time']+n['held'])&(T[:,0]+T[:,2]>n['time'])&(d%12==0)).any()))
R=np.array(R,float); print(len(R))
for lo,hi in((0,.12),(.12,.16),(.16,.25),(.25,9)):
    m=(R[:,0]>=lo)&(R[:,0]<hi); print(lo,hi,int(m.sum()),'start and name right',R[m,1].mean().round(2),'exact',R[m,2].mean().round(2),'name sounding at all',R[m,3].mean().round(2))
