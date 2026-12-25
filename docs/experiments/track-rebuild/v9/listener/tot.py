import sys,json,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,vs
for f in('V6','E3'):
    r=0;D=[]
    for k in range(900,937):
        J=json.load(open(f'/home/user/w/v5/out/{f}_syn{k}.json')); N=J['notes']; T=score.truth(k)
        import re
        nm=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
        def p(q):
            if 'pitch' in q and isinstance(q['pitch'],(int,float)): return q['pitch']
        t=np.array([q['time'] for q in N]); P=np.array([p(q) for q in N]); h=np.array([q['held'] for q in N]); r=r+vs.st(T,t,P)
        for a in T:
            c=np.flatnonzero((P==a[1])&(abs(t-a[0])<.06))
            if len(c): D.append((h[c[0]]-a[2],a[2]))
    D=np.array(D); vs.sh(f,r); print('  held: typical error ms',round(1000*np.median(abs(D[:,0]))),'within 25% or 60 ms',round(100*(abs(D[:,0])<np.maximum(.06,.25*D[:,1])).mean()))
