import numpy as np,sys; sys.path.insert(0,'own'); import score
R=np.load('own/again.npy'); k,c,b,bef,aft,rise,reg,nm,ex=R.T
for lo,hi in((.76,.8),(.8,.85),(.85,.9),(.9,1)):
    for n,g in(('sounding low rise',(bef>.5)&(rise<8)),('sounding high rise',(bef>.5)&(rise>=8)),('silent',bef<.2)):
        m=(c>=lo)&(c<hi)&g; print(lo,n,m.sum(),'name',nm[m].mean().round(2),'exact',ex[m].mean().round(2))
base=c>.76; S={'DEV':np.isin(k,score.DEV),'FINAL':np.isin(k,score.FINAL)}; N={s:sum(len(score.truth(q)) for q in getattr(score,s)) for s in S}
def show(t,m): print(f'{t:44}',' | '.join(f"{s} exact found {100*(m&S[s]&(ex>0)).sum()/N[s]:.1f} wrong {100*(1-nm[m&S[s]].mean()):.1f} ({int((m&S[s]&(nm==0)).sum())})" for s in S))
for t in(.74,.76,.78): show(f'same bar {t}',c>t)
sil=(bef<.2)&(rise>=8); slow=(bef>.5)&(rise<8)
for a in(.66,.7,.73):
    for u in(.76,.8,.84,.88): show(f'clear start on a silent key {a}, else {u} if weak',np.where(sil,c>a,np.where(slow,c>u,c>.76)))
print('BASS'); Tb={s:sum((score.truth(q)[:,1]<48).sum() for q in getattr(score,s)) for s in S}; lowb=b<48
for a,u in((.76,.76),(.66,.76),(.66,.8),(.66,.84)):
    m=np.where(sil,c>a,np.where(slow,c>u,c>.76)); print(a,u,' | '.join(f"{s} exact {100*(m&S[s]&lowb&(ex>0)).sum()/Tb[s]:.1f} wrong {int((m&S[s]&lowb&(nm==0)).sum())}" for s in S))
