from load import *
import itertools,time
T=load();ids=sorted(T)
TR={t:H.Track(T[t]['det'],(8,)) for t in ids}
def kf(a,b):
    ca=fold(a);cb=fold(b);ca=ca/max(ca.sum(),1e-9);cb=cb/max(cb.sum(),1e-9)
    out=lambda c:H._scale_out(c[None])[0]
    extra=max(0,out(.5*(ca+cb))-.5*(out(ca)+out(cb)))
    fA=H._keyfit(ca);fB=H._keyfit(cb);m=lambda c,f:(c*(1-f)).sum()
    mis=max(0,((m(cb,fA)-m(cb,fB))+.5*(m(ca,fB)-m(ca,fA)))/1.5)
    return max(0,1-.5*mis)*max(0,1-3*extra)
def sbar(a,b,k):
    a=H._th(a);b=H._th(b);te=min(1,min(a.sum(),b.sum())/.12);return te*(50+45*rel_c(a,b))*k+(1-te)*90
rows=[];t0=time.time()
for A,B in itertools.permutations(ids,2):
    S=H.pair_scores(TR[A],TR[B],(8,))[8][1]
    ea=TR[A].sec[8]['e'];eb=TR[B].sec[8]['e']
    for x,(a0,a1) in enumerate(T[A]['secs']):
        if ea[x]<.12 or a1-a0<4: continue
        for y,(b0,b1) in enumerate(T[B]['secs']):
            if eb[y]<.12 or b1-b0<4 or S[x,y]<70: continue
            va=T[A]['Bv'][a0:a1].mean(0);vb=T[B]['Bv'][b0:b1].mean(0);k=kf(va,vb)
            n=min(a1-a0,b1-b0);sb=[sbar(T[A]['Bv'][a0+t],T[B]['Bv'][b0+t],k) for t in range(n)]
            rows.append((A,B,x,y,S[x,y],np.mean(np.array(sb)>=70),np.mean(np.array(sb)<55),np.min(sb)))
    if len(rows)>40000: break
R=np.array([r[4:] for r in rows]);print(len(rows),'green (Strict>=70) section pairs, grid 8,',round(time.time()-t0),'s')
print('bar-by-bar synchronous (phrase-aligned) inside those green sections:')
print(' mean share of bars green %.0f%%, red %.0f%%'%(100*R[:,1].mean(),100*R[:,2].mean()))
print(' sections with >=25%% red bars: %.0f%%;  with any red bar: %.0f%%'%(100*np.mean(R[:,2]>=.25),100*np.mean(R[:,2]>0)))
for lo in (70,80,90):
    m=R[:,0]>=lo;print(f' Strict>={lo}: n={m.sum()} bars green {100*R[m,1].mean():.0f}% red {100*R[m,2].mean():.0f}%  any red {100*np.mean(R[m,2]>0):.0f}%')
pickle.dump(rows,open('/tmp/theory/sync_rows.pkl','wb'))
