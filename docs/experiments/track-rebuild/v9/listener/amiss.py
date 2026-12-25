"""which notes of any height the whole program misses, by kind, on the 37 songs"""
import json,sys,numpy as np; sys.path.insert(0,'own'); import score
f=sys.argv[1]; C={}; song=[]
for k in range(900,937):
    T=score.truth(k); N=json.load(open(f'v5/out/{f}_syn{k}.json'))['notes']; t=np.array([q['time'] for q in N]); p=np.array([q['pitch'] for q in N]); m=0
    for i,a in enumerate(T):
        o=(abs(t-a[0])<.06)&((p-a[1])%12==0); same=T[abs(T[:,0]-a[0])<.03]; on=T[(T[:,0]<a[0]+.03)&(T[:,0]+T[:,2]>a[0]+.03)]; names=len(set(on[:,1]%12)); pv=T[(T[:,1]==a[1])&(T[:,0]<a[0]-.02)&(T[:,0]>a[0]-.6)]; gap=a[0]-(pv[-1][0]+pv[-1][2]) if len(pv) else 9; mx=on[:,1].max(); mn=on[:,1].min()
        dup=((on[:,1]-a[1])%12==0).sum()-1>0; near=((abs(on[:,1]-a[1])<=2)&(on[:,1]!=a[1])).any(); hit=o.any(); m+=not hit
        for c in('ALL',f'octave {int(a[1])//12-1}',f'sounding together {min(len(on),8)}','repeat no gap' if gap<.03 else 'repeat gap' if gap<9 else 'no repeat','top note' if a[1]==mx else 'lowest' if a[1]==mn else 'inside','same name also sounding' if dup else 'only one of its name','neighbour within 2 keys' if near else 'no neighbour','len <.08' if a[2]<.08 else 'len <.15' if a[2]<.15 else 'len <.5' if a[2]<.5 else 'len long'):
            q=C.setdefault(c,[0,0,0]); q[0]+=1; q[1]+=not hit; q[2]+=not hit and not dup
    song.append((m,len(T),k))
for c in sorted(C): n,x,y=C[c]; print(f'{c:26}{n:6} missed {100*x/n:3.0f}%  share of all misses {100*x/C["ALL"][1]:3.0f}%  name really gone {100*y/n:3.0f}%')
print('songs',[(k,round(100*m/n),m) for m,n,k in sorted(song,reverse=True)[:12]])
