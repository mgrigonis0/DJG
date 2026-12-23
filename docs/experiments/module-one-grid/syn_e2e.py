"""find_grid end to end (real network) on synthetic tracks: python syn_e2e.py PART N"""
import sys,time; sys.path.insert(0,'/home/user/djg/pipeline'); import grid as G, synth
a,n=map(int,sys.argv[1:3]); ops=['kick','hats','pad','pickup1','pickup2','pickup3','fade','vinyl','silence']
for i in range(36):
    if i%n!=a: continue
    y,t=synth.make(900+i,ops[i%9]); s=time.time(); g=G.find_grid(y)
    if g is None: print(i,t['opening'],'NONE',flush=True); continue
    ib=60/t['bpm']; d=g['first']-t['first']; b=round(d/ib)
    print(f"{i} {t['opening']:8s} bpm {t['bpm']:.2f} err {g['bpm']-t['bpm']:+.4f} beats off {b} ms {1000*(d-b*ib):+.1f} margin {g['margin']:.2f} slices {g['slices']} {time.time()-s:.0f}s four={t['four']}",flush=True)
