"""the "1" again after cutting a different start off (13.4 and 45.6 beats): python cut2.py PART N clear|unscored OUT"""
import sys; a,n,kind,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; sys.argv=['x']
import pickle,cons; from ship import load,G; from score import lab
clear={k for k,(b,s,c) in lab.items() if s}; K=[k for k in list(cons.auto)+[c[0] for c in cons.chk] if (k in clear)==(kind=='clear')]
if kind=='clear': K=K[::3]
out=[]
for i,k in enumerate(K):
    if i%n!=a: continue
    y,_=load(k); g=pickle.load(open(f'../data/s8/{k}.pkl','rb'))
    if not g['steady']: continue
    ib=60/g['bpm']
    for c in (13.4,45.6):
        s=int((g['first']+c*ib)*22050); h=G.find_grid(y[s:])
        x=(h['first']+s/22050-g['first'])/ib if h else None; out.append((k,c,g['sure'],bool(h and h['sure']),x,h and h['bpm']/g['bpm']))
pickle.dump(out,open(f'{O}_{kind}_{a}.pkl','wb'))
