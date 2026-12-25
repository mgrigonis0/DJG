"""per song: what each written drum comes out as. python3 drm/per.py tag [bar]"""
import sys,numpy as np,torch; sys.path.insert(0,'/home/user/w/drm'); from net import *; import score; torch.set_num_threads(2); tag=sys.argv[1]; th=float(sys.argv[2]) if len(sys.argv)>2 else .5
m=Drums(); m.load_state_dict(torch.load(f'/home/user/w/drm/{tag}.pt')); m.eval()
for k in score.SONGS:
    X=np.load(f'/home/user/w/own/x/syn{k}.npz')['X']
    with torch.no_grad(): O=m((torch.from_numpy(X.astype(np.float32))[None]-110)/45)[0].sigmoid().numpy()
    np.save(f'/home/user/w/drm/{tag}_{k}.npy',O); P=[score.peaks(o,th) for o in O]; H=score.hits(k); print(k,'A' if k in score.A else 'B','written by us',{c:len(p) for c,p in zip(CLS,P) if len(p)})
    for c,t in zip(CLS,H):
        if len(t): print('     ',c,len(t),'->',{d:f'{100*(abs(t[:,None]-p).min(1)<.04).mean():.0f}%' for d,p in zip(CLS,P) if len(p) and (abs(t[:,None]-p).min(1)<.04).mean()>.05})
