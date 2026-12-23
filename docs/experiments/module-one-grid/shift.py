"""same track with silence added / start cut off: the grid must move by exactly that much. python shift.py PART N"""
import sys; A=int(sys.argv.pop())
import glob,os,pickle,numpy as np; from ship import load,G
import cons
a,n=A,4; K=sorted(cons.auto)[::7]+[k for k in cons.auto if k[:3]=='own'][:6]
for i,k in enumerate(dict.fromkeys(K)):
    if i%n!=a: continue
    y,_=load(k); g=pickle.load(open(f'../data/s4/{k}.pkl','rb')); ib=60/g['bpm']
    for nm,z,d in (('silence',np.concatenate([np.zeros(27210,np.float32),y]),27210/22050),('cut',y[int((g['first']+5.4*ib)*22050):],-int((g['first']+5.4*ib)*22050)/22050)):
        h=G.find_grid(z); x=(h['first']-d-g['first'])/ib; r=round(x); print(k,nm,f"bpm {h['bpm']-g['bpm']:+.4f} beats {r} ms {1000*(x-r)*ib:+.2f} margin {g['margin']:.2f}->{h['margin']:.2f}",'' if r==(0 if nm=='silence' else 8) else '<<<',flush=True)
