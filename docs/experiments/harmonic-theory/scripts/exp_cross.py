import sys;sys.path.insert(0,'/tmp/theory')
from load import *
from newscore import *
from exp_sync_fn import kf,sbar
import pickle
T=load();rows=pickle.load(open('/tmp/theory/sync_rows.pkl','rb'))
W2=dict(Dx=-1.75,dH=.99)
Kbb=K0.copy();Kbb[:12,:12]=K0[12:24,12:24]
def comp(a,b,K=K0):
    f=feats(a,b,K);return sum(W2[k]*f[k] for k in W2),f
lo2=comp(chord(0),chord(1))[0];hi2=comp(chord(0),chord(0))[0]
sc=lambda r:float(np.clip(5+90*(r-lo2)/(hi2-lo2),0,100))
def notes(v,thr=.12):
    tot=v.sum();up=v[12:24]+v[24:];bs=v[:12]
    return set(np.where(up>=thr*tot)[0]),(int(bs.argmax()) if bs.sum()>=.15*tot and bs.max()>=.3*bs.sum() else None)
ic=lambda a,b:min((a-b)%12,(b-a)%12)
out=[]
for (A,B,x,y,S,_,_,_) in rows[::8]:
    a0,a1=T[A]['secs'][x];b0,b1=T[B]['secs'][y];k=kf(T[A]['Bv'][a0:a1].mean(0),T[B]['Bv'][b0:b1].mean(0))
    for t in range(min(a1-a0,b1-b0)):
        va=T[A]['Bv'][a0+t];vb=T[B]['Bv'][b0+t]
        if va.sum()<.12 or vb.sum()<.12: continue
        s=sbar(va,vb,k)
        if s<70: continue
        r,f=comp(va,vb);c=sc(r);cb=sc(comp(va,vb,Kbb)[0])
        SA,ba=notes(va);SB,bb=notes(vb)
        m2=any(ic(p,q)==1 for p in SA for q in SB);tt=any(ic(p,q)==6 for p in SA for q in SB)
        nm=len(SA|SB);bcl=ba is not None and bb is not None and ic(ba,bb) in (1,2,6)
        fa=fold(va);fb=fold(vb);cos=fa@fb/np.linalg.norm(fa)/np.linalg.norm(fb)
        out.append((s,c,cb,m2,tt,nm,bcl,cos))
O=np.array(out,float);s,c,cb,m2,tt,nm,bcl,cos=O.T
hyb=np.minimum(s,c)
print(f'{len(O)} bars that are green today (aligned bar over bar, inside green sections)')
print(f' still green with chord check (min(today, chord fit)): {100*np.mean(hyb>=70):.0f}%')
for lab,m in (('no cross m2/tritone, no bass clash',(m2==0)&(tt==0)&(bcl==0)),('has a cross-track minor 2nd',m2==1),('has a cross-track tritone (no m2)',(tt==1)&(m2==0)),('mix has 6+ prominent notes',nm>=6),('mix has <=4 prominent notes',nm<=4),('same chord (cos>.9)',cos>.9),('different chord (cos<.6)',cos<.6)):
    print(f'  {lab:38s} n={m.sum():5d}  today mean {s[m].mean():.0f}  chord-fit mean {c[m].mean():.0f}  still green {100*np.mean(hyb[m]>=70):.0f}%')
print(f' bars where both bass notes clash (2nd/tritone): {100*bcl.mean():.0f}%; counting bass-vs-bass drops chord-fit by {np.mean((c-cb)[bcl==1]):.0f} on those, {np.mean((c-cb)[bcl==0]):.0f} elsewhere; still green with bass counted {100*np.mean(np.minimum(s,cb)>=70):.0f}%')
pickle.dump(O,open('/tmp/theory/cross_O.pkl','wb'))
