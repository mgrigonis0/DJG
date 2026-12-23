"""many made-up tracks, exact answers: python syn_big.py PART N FROM TO OUT"""
import sys,pickle; sys.path.insert(0,'/home/user/djg/pipeline'); import grid as G, synth
a,n,lo,hi=map(int,sys.argv[1:5]); ops=['kick','hats','pad','pickup1','pickup2','pickup3','fade','vinyl','silence']; out=[]
for i in range(lo,hi):
    if i%n!=a: continue
    hard=(i//9)%2==1; y,t=synth.make(5000+i,ops[i%9],hard=hard); g=G.find_grid(y); ib=60/t['bpm']; r=dict(i=i,hard=hard,**t)
    if g: d=g['first']-t['first']; b=round(d/ib); r.update(got=g['bpm'],beats=b,ms=1000*(d-b*ib),**{k:g[k] for k in('sure','steady','margin','net','sections','sound','fit','on_grid','rival','slices','one')})
    out.append(r)
pickle.dump(out,open(f'{sys.argv[5]}_{a}.pkl','wb'))
