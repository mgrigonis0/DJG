import sys,json; sys.path.insert(0,'/home/user/w/v5'); A=sys.argv[1:]; sys.argv=['x']
from learnhits import *
tot={}
for n in A[1:]:
    H=json.load(open(f'/home/user/w/v5/out/{A[0]}_{n}.json'))['drums']['hits']; T,K=hits_of(n); h=np.array(sorted({q[0] for q in H}) or [-9.]); k=np.array([q[0] for q in H if q[1].startswith('kick')] or [-9.]); c={}
    for q in H: c[q[1]]=c.get(q[1],0)+1
    v=np.array([sum(abs(h-u).min()<.035 for u in T),len(T),sum(abs(T-u).min()>.04 for u in h) if len(T) else len(h),len(h),sum(abs(k-u).min()<.035 for u in K),len(K),sum(abs(K-u).min()>.04 for u in k) if len(K) else len(k),len(k)]); g=n[:3]=='syn'; tot[g]=tot.get(g,0)+v; print(f'{n[:18]:18} hits {v[0]}/{v[1]} false {v[2]}/{v[3]} | kicks {v[4]}/{v[5]} false {v[6]}/{v[7]}',c)
for g,v in tot.items(): print('house' if g else 'real',f'hits {100*v[0]/max(1,v[1]):.0f}% false {100*v[2]/max(1,v[3]):.1f}% | kicks {100*v[4]/max(1,v[5]):.0f}% false {100*v[6]/max(1,v[7]):.1f}%')
