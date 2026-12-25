import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,vs
L=lambda g,k:np.load(f'own/{g}_{k}.npy')[0].T.astype(np.float32)
for S in('DEV','FINAL'):
    P=[(score.truth(k),*score.peaks(.3*L('a2',k)+.7*L('a5',k))) for k in getattr(score,S)]
    for h in(.7,.75,.78,.8,.83): vs.sh(f'{S} {h}',sum(vs.st(T,t[s>h],p[s>h]) for T,t,p,s in P))
