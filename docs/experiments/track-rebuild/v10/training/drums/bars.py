"""per kind, only on songs that have that kind written: found / wrong at several bars, both halves; and the current program. python3 drm/bars.py tag"""
import sys,json,numpy as np; sys.path.insert(0,'/home/user/w/drm'); import score
tag=sys.argv[1]; NOW=sys.argv[2] if len(sys.argv)>2 else 'V9'; C=('kick','snare','cymb','tom','perc')
def cur(k,f=None):
    D=json.load(open(f'/home/user/w/v5/out/{f or NOW}_syn{k}.json'))['drums']; O={c:[] for c in C}; m=dict(kick='kick',snare='snare',closed='cymb',open='cymb',cymbal='cymb',tom='tom',percussion='perc')
    for h in D['hits']: O[m[h[1].split('_')[0]]].append(h[0])
    return {c:np.array(sorted(v)) for c,v in O.items()}
def go(P,S):
    o=[]
    for c in C:
        a=b=e=w=0
        for k in S:
            T=score.groups(score.hits(k)); t,p=T[c],P(k)[c]
            if len(t)<4: continue
            b+=len(t); w+=len(p)
            if len(p): a+=(abs(t[:,None]-p).min(1)<.04).sum(); e+=(abs(p[:,None]-t).min(1)>.05).sum()
        o.append(f'{c} {100*a/max(1,b):.0f}/{100*e/max(1,w):.0f}')
    return ' '.join(o)
for n,S in(('A',score.A),('B',score.B)):
    print(n,'now     ',go(cur,S))
    for th in(.2,.3,.4,.5,.6,.7):
        def P(k): O=np.load(f'/home/user/w/drm/{tag}_{k}.npy'); O=[O[0],O[1],np.maximum(O[2],O[3]),O[4],O[5]]; return {c:score.peaks(o,th) for c,o in zip(C,O)}
        print(n,'new',th,' ',go(P,S))
