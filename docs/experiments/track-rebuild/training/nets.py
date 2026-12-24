"""note network outputs for every cached song: drums removed, and also with wide sounds dropped"""
import sys,numpy as np,librosa,glob,os
sys.argv=[sys.argv[0]]; sys.path.insert(0,'/home/user/w/v5')
from analyse import note_net,SR
from concurrent.futures import ProcessPoolExecutor
def one(f):
    o=f.replace('/c/','/c/net_')
    if os.path.exists(o): return
    Z=np.load(f); out={}
    for k in('yn','yc','ya'):
        y=Z[k].astype(np.float32); r=[librosa.resample(c,orig_sr=SR,target_sr=22050) for c in y]; g=.5/(np.percentile(abs(np.concatenate(r)),99.5)+1e-9); mono=np.allclose(y[0],y[1])
        o_=[note_net(c*g) for c in ([r[0]] if mono else [r[0],r[1],(r[0]+r[1])/2])]
        for i,n in enumerate(('note','ons','con')): out[f'{k}_{n}']=np.max([v[i] for v in o_],0).astype(np.float16)
    np.savez(o,**out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: list(x.map(one,[f for f in glob.glob('/home/user/w/v5/c/*.npz') if 'net_' not in f and 'feat_' not in f and 'hit_' not in f]))
