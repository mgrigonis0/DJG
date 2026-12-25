import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,torch,json; from net import *; torch.set_num_threads(2)
tag,c,h=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); m=Listener(c); m.load_state_dict(torch.load(f'/home/user/w/own/{tag}.pt')); m.eval(); tot=[]
for k in score.DEV:
    fo=f'/home/user/w/own/{tag}_{k}.npy'; import os
    if len(sys.argv)>4: O=np.load(fo)
    else:
     X=np.load(f'/home/user/w/own/x/syn{k}.npz')['X']
     with torch.no_grad(): O=m((torch.from_numpy(X.astype(np.float32))[None]-110)/45)[0].sigmoid().numpy()
     np.save(fo,O)
    T=score.truth(k); t,p,s=score.peaks(O[0].T); g=s>h; t,p,s=t[g],p[g],s[g]
    dt=[];
    for a in T:
        c_=np.flatnonzero((p==a[1])&(abs(t-a[0])<.25)); dt+=[t[c_[abs(t[c_]-a[0]).argmin()]]-a[0]] if len(c_) else []
    dt=np.array(dt); ok,u=score.match(T[:,0],T[:,1],t,p,1); fp=~u; oc=sum(any((abs(T[:,0]-t[i])<.05)&((T[:,1]-p[i])%12==0)) for i in np.flatnonzero(fp)); so=sum(any((T[:,1]==p[i])&(T[:,0]<t[i]-.05)&(T[:,0]+T[:,2]>t[i])) for i in np.flatnonzero(fp)); miss=T[~ok]; rep=np.mean([any((T[:,1]==a[1])&(T[:,0]<a[0])&(T[:,0]>a[0]-.3)) for a in miss])
    print(k,'notes',len(T),'found',round(ok.mean(),2),'false',round(fp.mean(),2),'| offset ms',np.round(np.percentile(dt,[10,50,90])*1000) if len(dt) else '','| false: other octave',round(oc/max(1,fp.sum()),2),'inside a held same key',round(so/max(1,fp.sum()),2),'| missed that are quick repeats',round(rep,2),'median pitch missed',np.median(miss[:,1]),'all',np.median(T[:,1]))
