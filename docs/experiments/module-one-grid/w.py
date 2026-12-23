import pickle,glob,numpy as np,sys
sys.argv=['x']
from score import lab
import cons
syn=[]
for f in glob.glob('/tmp/B_?.pkl'):
    for r in pickle.load(open(f,'rb')):
        if abs(r['got']/r['bpm']-1)>.001 or abs(r['ms'])>5: continue
        syn.append((np.array(r['net']),np.array(r['sections']),np.array(r['sound']),(r['one']-r['beats'])%4))
real=[]
for k,(b,s,c) in lab.items():
    if not s: continue
    g=pickle.load(open(f'../data/s2/{k}.pkl','rb')); h=pickle.load(open(f'../data/s7/{k}.pkl','rb')); 
    if abs(g['bpm']-h['bpm'])>.05: continue
    o=round((h['beat0']-g['beat0'])/60*g['bpm']); real.append((np.array(h['net']),np.array(h['sections']),np.array(h['sound']),(b-o)%4))
unl=[pickle.load(open(f'../data/s7/{c[0]}.pkl','rb')) for c in cons.chk if c[0] not in lab]
print(len(syn),len(real))
for ws in(.4,.6,.8,1.,1.3):
  for wt in(0,.15,.3,.45,.6):
    e=[sum(np.argmax(n+ws*s+wt*t)!=b for n,s,t,b in S) for S in(syn,real)]
    def cs(S,c): 
        w=0;m=0
        for n,s,t,b in S:
            v=n+ws*s+wt*t; o=np.sort(v); sure=o[-1]-o[-2]>=c; w+=sure and v.argmax()!=b; m+=not sure
        return w,m
    print(ws,wt,'syn',e[0],'real',e[1],'sure-wrong/unsure at .3:',cs(syn,.3),cs(real,.3),' at .4:',cs(syn,.4),cs(real,.4))
