"""stricter: a written note is right only if a true note of that name starts there (60 ms); cmp.py tag songs"""
import sys; sys.path.insert(0,'/home/user/w/v5')
from truths import *; from score import load
def strict(B,n):
    T=truth(n); tt=np.array([q['t'] for q in T]); te=np.array([q['e'] for q in T]); tp=np.array([q['p'] for q in T]); t=np.array([q['t'] for q in B] or [-9.]); p=np.array([q['p'] for q in B] or [0])
    nm=sum(((abs(t-a)<.06)&((p-b)%12==0)).any() for a,b in zip(tt,tp)); ex=sum(((abs(t-a)<.06)&(p==b)).any() for a,b in zip(tt,tp))
    bad=[not((abs(tt-a)<.06)&((tp-b)%12==0)).any() for a,b in zip(t,p)]; un=[not((tt<a+.06)&(te+.2>a)&((tp-b)%12==0)).any() for a,b in zip(t,p)]
    return dict(name=nm,exact=ex,n=len(T),written=len(B),nostart=sum(bad),notthere=sum(un))
def show(n,s): print(f"{n[:20]:20} starts heard: name {100*s['name']/s['n']:3.0f}% exact {100*s['exact']/s['n']:3.0f}% | written {s['written']:5} no such start {100*s['nostart']/max(1,s['written']):4.1f}%  name not sounding at all {100*s['notthere']/max(1,s['written']):4.1f}%")
def total(L): return {k:sum(s[k] for s in L) for k in L[0]}
if __name__=='__main__':
    L=[]
    for n in sys.argv[2:]: L.append(strict(load(f'/home/user/w/v5/out/{sys.argv[1]}_{n}.json'),n)); show(n,L[-1])
    show('ALL',total(L))
