import sys; sys.path.insert(0,'/home/user/w/v5')
from truths import *; import scipy.ndimage as nd
FPS=22050/256
def end_of(A,i,p,lo,rel,gap,nxt):
    a=A[i:min(len(A),i+700,nxt),p]; 
    if len(a)<4: return i+4
    pk=np.maximum.accumulate(a); on=a>np.maximum(lo,rel*pk); on[:4]=True; off=np.flatnonzero(~on)
    for k in off:
        if not on[k:k+gap+1].any(): return i+k
    return i+len(a)
if __name__=='__main__':
    D=[]
    for n in SETS['DEV']+['syn%03d'%k for k in range(8)]+['made_c']:
        Z=np.load(f'/home/user/w/v5/c/net_{n}.npz'); A=nd.median_filter(np.maximum(Z['yc_note'],Z['yn_note']).astype(np.float32),(3,1)); B=nd.median_filter(Z['yn_note'].astype(np.float32),(3,1)); T=truth(n); by={}
        for q in T: by.setdefault(q['p'],[]).append(q)
        d=np.load(f'/home/user/w/v5/c/feat_{n}.npz'); 
        for i in np.flatnonzero(d['w']>=0)[::3]:
            q=T[d['w'][i]]; nx=min([r['t'] for r in by[q['p']] if r['t']>q['t']+.03] or [1e9]); fr=int(round(d['t'][i]*FPS)); D.append((A,B,fr,q['p']-21,int(min(nx*FPS,1e8)),q['e']-q['t'],d['t'][i]-q['t'],n[:3]))
    print(len(D))
    for src in(0,1):
        for lo in(.12,.18,.25):
            for rel in(.3,.45,.6):
                for gap in(1,4):
                    r=np.array([(end_of(D_[src],D_[2],D_[3],lo,rel,gap,D_[4])-D_[2])/FPS+D_[6]-D_[5] for D_ in D]); L=np.array([D_[5] for D_ in D]); ok=(abs(r)<np.maximum(.06,.25*L)); s=np.array([D_[7]=='syn' for D_ in D]); print(src,lo,rel,gap,'within 25%: real',round(ok[~s].mean(),3),'made',round(ok[s].mean(),3),'median error ms',round(1000*np.median(r)))
