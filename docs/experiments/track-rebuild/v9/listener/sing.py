"""writes the listener's output for generated tracks it was not trained on: python3 own/sing.py tag c a b"""
import sys,os,numpy as np; sys.path.insert(0,'own'); import torch; from net import *; torch.set_num_threads(4)
tag,c,a,b=sys.argv[1],int(sys.argv[2]),*map(int,sys.argv[3:5]); m=Listener(c,more=eval(os.environ.get('MORE','()'))); m.load_state_dict(torch.load(f'own/{tag}.pt')); m.eval()
for k in range(a,b):
    f=f'own/x/syn{k:03d}.npz'
    if not os.path.exists(f): continue
    X=np.load(f)['X']
    with torch.no_grad(): np.save(f'own/{tag}_{k}.npy',m((torch.from_numpy(X.astype(np.float32))[None]-110)/45)[0].sigmoid().numpy())
