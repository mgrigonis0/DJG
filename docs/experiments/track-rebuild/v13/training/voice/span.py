import numpy as np,itertools
F=22050/512; T=np.load('out/truth.npz'); O={t:np.load(f'out/{t}.npz') for t in('n8_500','n9_500','n8_1000','n7_1500','n6_3')}
def span(h,bar,stay,short=.12,gap=.1):
    on=h>stay; e=np.flatnonzero(np.diff(np.r_[0,on,0])); r=[]
    for a,b in zip(e[::2],e[1::2]):
        if r and a-r[-1][1]<gap*F: r[-1][1]=b
        else: r.append([a,b])
    m=np.zeros(len(h),bool)
    for a,b in r:
        if (h[a:b]>bar).sum()>=short*F: m[a:b]=1
    return m
C={'8':('n8_500',),'8+9':('n8_500','n9_500'),'8+8b':('n8_500','n8_1000'),'8+6':('n8_500','n6_3'),'8+9+6':('n8_500','n9_500','n6_3'),'all':tuple(O)}
if __name__=='__main__':
  for c,ts in C.items():
    M={k:np.mean([O[t][k].astype(float) for t in ts],0) for k in O['n8_500'].files if not k.endswith('_k')}
    for bar,stay,short in((.8,.4,.12),(.7,.4,.12),(.7,.3,.12),(.6,.3,.12),(.6,.4,.25),(.6,.3,.3),(.5,.3,.3)):
        A={k:span(v,bar,stay,short) for k,v in M.items()}
        f=[A[f'songs{i}'].mean()*100 for i in range(37)]; y,k=T['itl']; a=A['itl']; R=[(A[f'real{i}'],*T[f'real{i}']) for i in range(13)]; g=lambda a,y,k:(100*a[(y>0)&(k>0)].mean(),100*a[(y==0)&(k>0)].mean()); ra,ry,rk=[np.concatenate(z) for z in zip(*R)]
        print(c.ljust(6),bar,stay,short,'| no singer %.2f%% in %d songs'%(np.mean(f),sum(v>0 for v in f)),'| real song %.0f%% / %.1f%%'%g(a,y,k),'| vocal over songs %.0f%% / %.0f%%'%g(ra,ry,rk))
