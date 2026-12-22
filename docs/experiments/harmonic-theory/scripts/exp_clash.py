from load import *
import pickle,itertools
T=load();rows=pickle.load(open('/tmp/theory/sync_rows.pkl','rb'))
from exp_sync_fn import kf,sbar
def notes(v,thr=.12):
    tot=v.sum();
    if tot<1e-6: return set(),set(),None
    up=fold(np.r_[np.zeros(12),v[12:]]) ;up=v[12:24]+v[24:]
    S=set(np.where(up>=thr*tot)[0]);bs=v[:12];b=int(bs.argmax()) if bs.sum()>=.15*tot and bs.max()>=.3*bs.sum() else None
    return S,set(np.where(bs>=thr*tot)[0]),b
ic=lambda a,b:min((a-b)%12,(b-a)%12)
st=dict(n=0,bass_both=0,bass_clash=0,m2=0,tt=0,m2_strong=0);sc={k:[] for k in ('clean','m2','bass')}
for (A,B,x,y,S,_,_,_) in rows[::4]:
    a0,a1=T[A]['secs'][x];b0,b1=T[B]['secs'][y]
    k=kf(T[A]['Bv'][a0:a1].mean(0),T[B]['Bv'][b0:b1].mean(0))
    for t in range(min(a1-a0,b1-b0)):
        va=T[A]['Bv'][a0+t];vb=T[B]['Bv'][b0+t];s=sbar(va,vb,k)
        if s<70: continue
        SA,_,ba=notes(va);SB,_,bb=notes(vb)
        if not SA or not SB: continue
        st['n']+=1
        m2=any(ic(p,q)==1 for p in SA for q in SB);tt=any(ic(p,q)==6 for p in SA for q in SB)
        st['m2']+=m2;st['tt']+=tt
        bc=False
        if ba is not None and bb is not None:
            st['bass_both']+=1;bc=ic(ba,bb) in (1,2,6);st['bass_clash']+=bc
        sc['clean' if not(m2 or bc) else ('m2' if m2 else 'bass')].append(s)
n=st['n'];print(f"green synchronous bars examined: {n}")
print(f" cross-track minor 2nd between prominent upper notes: {100*st['m2']/n:.0f}%")
print(f" cross-track tritone between prominent upper notes:   {100*st['tt']/n:.0f}%")
print(f" both tracks have a clear bass note: {100*st['bass_both']/n:.0f}%;  of those, bass notes a 2nd or tritone apart: {100*st['bass_clash']/max(1,st['bass_both']):.0f}%")
for k,v in sc.items(): print(f" mean bar score {k:6s}: {np.mean(v):.1f} (n={len(v)})")
