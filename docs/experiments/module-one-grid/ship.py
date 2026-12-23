"""run grid.py on the cached network outputs"""
import sys,os,glob,pickle,time,numpy as np
sys.path.insert(0,'/home/user/djg/pipeline'); import grid as G, beatthis as B
class Cached(G.Listener):
    def __init__(s,y,z): super().__init__(y); s.z=z
    def net(s,st):
        a=max(0,st); e=min(s.n,st+B.FR); b=np.full(B.FR,-50.,np.float32); d=b.copy(); b[a-st:e-st]=s.z['sb'][a:e]; d[a-st:e-st]=s.z['sd'][a:e]; return b,d
def load(k):
    y=np.load(f'/home/user/data/feat/{k}.y.npy').astype(np.float32)/32767; z=np.load(f'/home/user/data/feat/{k}.npz'); return y,{q:z[q] for q in z.files}
if __name__=='__main__':
    a,n=int(sys.argv[1]),int(sys.argv[2]); O=sys.argv[3]; os.makedirs(O,exist_ok=True)
    for i,f in enumerate(sorted(glob.glob('/home/user/data/feat/*.npz'))):
        k=os.path.basename(f)[:-4]
        if i%n!=a or os.path.exists(f'{O}/{k}.pkl'): continue
        try: y,z=load(k)
        except Exception: continue
        t=time.time(); g=G.find_grid(y,Cached(y,z)); pickle.dump(g,open(f'{O}/{k}.pkl','wb'))
