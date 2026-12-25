"""python3 own/tot3.py TAG... : the whole program on the 37 songs, all notes and bass (under C3) apart"""
import sys,json,re,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score
def go(f,lo,hi,S=range(900,937)):
    n=x=nm=w=e=0; D=[]
    for k in S:
        N=json.load(open(f'v5/out/{f}_syn{k}.json'))['notes']; T=score.truth(k); t=np.array([q['time'] for q in N]); p=np.array([q['pitch'] for q in N]); h=np.array([q['held'] for q in N])
        for a in T[(T[:,1]>=lo)&(T[:,1]<hi)]:
            c=np.flatnonzero(abs(t-a[0])<.06); n+=1; nm+=bool(((p[c]-a[1])%12==0).any()); m=c[p[c]==a[1]]; x+=len(m)>0
            if len(m): D.append(abs(h[m[0]]-a[2]))
        for a,b in zip(t,p):
            if lo<=b<hi: w+=1; e+=not((abs(T[:,0]-a)<.06)&((T[:,1]-b)%12==0)).any()
    return f'found exact {100*x/n:.0f} any octave {100*nm/n:.0f} | written {w} wrong {100*e/w:.1f} ({e}) | length error {1000*np.median(D):.0f} ms'
for f in sys.argv[1:]:
    print(f'{f:4} all ',go(f,0,128)); print('     bass',go(f,0,48)); print('     bass, first half ',go(f,0,48,score.DEV)); print('     bass, second half',go(f,0,48,score.FINAL))
