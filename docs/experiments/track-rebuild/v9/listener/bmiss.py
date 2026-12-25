"""which bass notes (under C3) are missed or invented, on the 37 songs"""
import json,sys,numpy as np; sys.path.insert(0,'own'); import score
L=lambda g,k:np.load(f'own/{g}_{k}.npy')[0].T.astype(np.float32); C={}; fa={}
for k in range(900,937):
    T=score.truth(k); O=.3*L('a2',k)+.7*L('a5',k); t,p,s=score.peaks(O); g=s>.78; t,p,s2=t[g],p[g],s[g]; ok,_=score.match(T[:,0],T[:,1],t,p,1); B=T[:,1]<48
    for a,o in zip(T[B],ok[B]):
        i=int(round(a[0]*score.FPS)); st=O[max(0,i-3):i+5,int(a[1])-21].max(); pv=T[(T[:,1]==a[1])&(T[:,0]<a[0]-.02)&(T[:,0]>a[0]-.4)]; sm=T[abs(T[:,0]-a[0])<.03]; low=((sm[:,1]<a[1])&((sm[:,1]-a[1])%12==0)).any(); up=((sm[:,1]>a[1])&((sm[:,1]-a[1])%12==0)).any(); gap=a[0]-(pv[-1][0]+pv[-1][2]) if len(pv) else 9
        nm=((abs(t-a[0])<.06)&((p-a[1])%12==0)).any()
        for c in ['ALL',f'key {int(a[1])//6*6}','repeat, no gap' if gap<.03 else 'repeat, gap' if gap<9 else 'no repeat','octave of a lower' if low else 'has octave above' if up else 'no octave','length <.12' if a[2]<.12 else 'length <.3' if a[2]<.3 else 'length >.3','score '+('<.2' if st<.2 else '<.5' if st<.5 else '<.78' if st<.78 else '>.78'),f'song {k}']: r=C.setdefault(c,[0,0,0]); r[0]+=1; r[1]+=not o; r[2]+=not nm
    b=p<48
    for a,q in zip(t[b],p[b]):
        if not ((abs(T[:,0]-a)<.06)&(T[:,1]==q)).any(): n=((abs(T[:,0]-a)<.06)&((T[:,1]-q)%12==0)).any(); h=((T[:,1]==q)&(T[:,0]<a)&(T[:,0]+T[:,2]>a)).any(); c='octave of a real one' if n else 'inside a held same key' if h else 'other'; fa[c]=fa.get(c,0)+1
for c in sorted(C): print(f'{c:22}{C[c][0]:6} missed exact {100*C[c][1]/C[c][0]:.0f}  any octave {100*C[c][2]/C[c][0]:.0f}')
print('invented bass',fa)
