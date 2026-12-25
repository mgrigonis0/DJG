"""lets a listener hear each song several times, shifted by a key up and down and by one frame, and averages"""
import sys,os,numpy as np; sys.path.insert(0,'own'); import torch,score; from net import *; torch.set_num_threads(3)
tag,mode=sys.argv[1:3]; m=Listener(56,more=eval(os.environ.get('MORE','()'))); m.load_state_dict(torch.load(f'own/{tag}.pt')); m.eval()
def run(X):
    with torch.no_grad(): return m((torch.from_numpy(X.astype(np.float32))[None]-110)/45)[0].sigmoid().numpy()
def key(X,s):
    Z=np.roll(X,3*s,1); Z[:,:3*s if s>0 else None][:, :]=0 if s>0 else Z[:,:]; 
    if s<0: Z[:,3*s:]=0
    O=np.roll(run(Z),-s,1); O[:,-s:]=np.nan if s>0 else O[:,-s:]
    if s<0: O[:,:-s]=np.nan
    return O
for k in score.DEV+score.FINAL:
    X=np.load(f'own/x/syn{k:03d}.npz')['X']; R=[np.load(f'own/{tag}_{k}.npy')]
    if 't' in mode: O=run(np.concatenate([X[:,:,:1],X],2)); R.append(O[:,:,1:R[0].shape[2]+1])
    if 'k' in mode: R+=[key(X,1),key(X,-1)]
    L=min(r.shape[2] for r in R); np.save(f'own/{tag}{mode}_{k}.npy',np.nanmean([r[:,:,:L] for r in R],0))
