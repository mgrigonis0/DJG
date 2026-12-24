import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score
tag,h=sys.argv[1],float(sys.argv[2]); R={};ALL={}
for k in score.DEV:
    if k==934: continue
    T=score.truth(k); O=np.load(f'/home/user/w/own/{tag}_{k}.npy')[0].T; t,p,s=score.peaks(O); g=s>h; t,p=t[g],p[g]; ok,u=score.match(T[:,0],T[:,1],t,p,1)
    for a,o in zip(T,ok):
        prev=T[(T[:,1]==a[1])&(T[:,0]<a[0]-.01)&(T[:,0]>a[0]-.35)]; same=T[(abs(T[:,0]-a[0])<.03)]; octv=((same[:,1]-a[1])%12==0).sum()>1; low=((same[:,1]<a[1])&((same[:,1]-a[1])%12==0)).any()
        for c in ['repeat within .15' if len(prev) and a[0]-prev[:,0].max()<.15 else 'repeat within .35' if len(prev) else 'not a repeat','octave above another' if low else 'has octave above' if octv else 'no octave',f'pitch {int(a[1]//12*12)}',f'{min(9,len(same)//2*2)}+ at once',f'len {"<.1" if a[2]<.1 else "<.25" if a[2]<.25 else ">.25"}']: r=R.setdefault(c,[0,0]); r[0]+=1; r[1]+=not o
for c in sorted(R): print(f'{c:24} notes {R[c][0]:5} missed {100*R[c][1]/R[c][0]:.0f}%')
