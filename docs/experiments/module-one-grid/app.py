"""the grid the app has now (PR 20's djg_fast.analyze_part, cut off after the bars), cached network outputs. python app.py PART N OUT"""
import sys,os,glob,pickle,re,numpy as np
from ship import load; import beatthis as B, inspect, djg_fast as D
src=inspect.getsource(D.analyze_part); i=src.index("    C = librosa.feature.chroma_cqt"); src=src[:i]+"    return bars,bpm\n"
print(src[:src.index('tempo, beats')][:3000]) if len(sys.argv)<3 else None
ns=D.__dict__; exec(src.replace('def analyze_part','def app_grid'),ns)
if __name__=='__main__' and len(sys.argv)>3:
    a,n,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; os.makedirs(O,exist_ok=True); cur={}
    B.spect_slice=lambda y,st: st
    def net(st):
        z=cur['z']; N=len(z['sb']); b=np.full(B.FR,-50.,np.float32); d=b.copy(); s=max(0,st); e=min(N,st+B.FR); b[s-st:e-st]=z['sb'][s:e]; d[s-st:e-st]=z['sd'][s:e]; return b,d
    B.network=net
    L=[l.strip() for l in open('labkeys.txt')]
    for i,k in enumerate(L):
        if i%n!=a or os.path.exists(f'{O}/{k}.pkl'): continue
        y,z=load(k); cur['z']=z
        try: r=ns['app_grid'](y,np.abs(D.librosa.stft(y,hop_length=D.HOP)).astype(np.float32),y,y,'')
        except Exception as e: print(k,repr(e)[:200],flush=True); continue
        pickle.dump(r,open(f'{O}/{k}.pkl','wb'))
