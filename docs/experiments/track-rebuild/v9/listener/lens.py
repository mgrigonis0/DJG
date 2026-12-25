"""how long each note is held, from the listener's own 'sounding' answer"""
import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score; import scipy.ndimage as nd; FPS=score.FPS
def ends(N,t,p,lo=.5,gap=2):
    """N: T x 88. first moment it stops sounding, or the next start on the same key"""
    f=np.round(t*FPS).astype(int); o=[]
    for i in range(len(t)):
        k=p[i]-21; nx=f[(p==p[i])&(f>f[i]+2)]; z=min(len(N),nx.min() if len(nx) else len(N)); x=N[f[i]+3:z,k]<lo
        if gap>1 and len(x)>gap: x=x&np.r_[x[1:],True]
        j=np.argmax(x) if x.any() else len(x); o.append((f[i]+3+j)/FPS-t[i])
    return np.array(o)
if __name__=='__main__':
    tag=sys.argv[1]
    for nm,S in(('real',[k for k in score.DEV if k!=934]),('made',score.HOUSE+score.WIDE)):
        for lo in(.3,.4,.5,.6):
            E=[]
            for k in S:
                O=np.load(f'/home/user/w/own/{tag}_{k}.npy'); T=score.truth(k); t,p,s=score.peaks(O[0].T); g=s>.5; t,p=t[g],p[g]; e=ends(O[1].T,t,p,lo); 
                for a in T:
                    c=np.flatnonzero((p==a[1])&(abs(t-a[0])<.05))
                    if len(c): E.append((e[c[0]],a[2]))
            E=np.array(E); r=E[:,0]-E[:,1]; print(nm,lo,'within 25% or 60 ms',round(100*(abs(r)<np.maximum(.06,.25*E[:,1])).mean()),'typical error ms',round(1000*np.median(abs(r))),'bias',round(1000*np.median(r)),'n',len(r))
