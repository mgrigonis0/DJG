"""scores a results folder: python final.py OUT [app]"""
import sys; D=sys.argv.pop()
import pickle,os,glob,numpy as np
from score import lab,hold,S
import cons
own=0;R={}
allk=list(cons.auto)+[c[0] for c in cons.chk]+[c[0] for c in cons.nogrid]
fl=[]
for k in allk:
    g=pickle.load(open(f'{S}/{k}.pkl','rb')); h=pickle.load(open(f'{D}/{k}.pkl','rb'))
    if h is None: fl.append((k,'none')); continue
    o,w=h['offsets'],h['weights']; cov=float(np.mean((np.abs(o)<.006)&(w>.08))) if len(o) else 0
    x=None; ok=None
    if k in lab and g is not None:
        b,s,c=lab[k]; ib=60/g['bpm']; x=(h['first']-g['beat0'])/ib; ok=round(x)%4==b
    fl.append((k,'ng' if k in [c[0] for c in cons.nogrid] else 'lab' if k in lab and lab[k][1] else 'maybe' if k in lab else 'unc',h['margin'],h['fit'],cov,ok))
import collections
for kind in('lab','maybe','unc','ng'):
    r=[f for f in fl if f[1]==kind]; print(kind,len(r),'margin<.3:',sum(f[2]<.3 for f in r),'cov<.4:',sum(f[4]<.4 for f in r),'fit<.6:',sum(f[3]<.6 for f in r),'wrong:',[(f[0],round(f[2],2),round(f[3],2)) for f in r if f[5] is False])
for nm,t in(('dev',lambda k:k[0]=='x' and not hold(k)),('held out',hold),('old 51',lambda k:k[:3]=='fma'),('own',lambda k:k[:3]=='own')):
    r=[f for f in fl if f[1]=='lab' and t(f[0])]; print(nm,len(r),'right',sum(bool(f[5]) for f in r))
for f in fl:
    if f[0][:3]=='own': h=pickle.load(open(f'{D}/{f[0]}.pkl','rb')); print(f[0],round(h['bpm'],4),round(h['first'],4),round(h['margin'],2),round(h['fit'],2),f[1])
