import json,sys,numpy as np
R=[json.loads(l) for l in open(sys.argv[1])]
for w in ['energy','key']:
    rs=[r for r in R if r['which']==w]
    if not rs: continue
    wall=np.array([sum(v[0] for v in r['T'].values()) for r in rs]);cpu=np.array([sum(v[1] for v in r['T'].values()) for r in rs])
    dur=np.array([r['dur'] for r in rs]);dec=np.array([r['T']['decode'][0] for r in rs])
    print(w,len(rs),'mean dur %.1f wall/track %.2f s per audio-min %.2f decode %.2f rss med %.0f max %.0f cpu/wall %.2f'%(dur.mean(),wall.mean(),(wall/dur*60).mean(),dec.mean(),np.median([r['maxrss_mb'] for r in rs]),max(r['maxrss_mb'] for r in rs),cpu.sum()/wall.sum()))
    print({k:round(float(np.mean([r['T'][k][0]/r['dur']*60 for r in rs])),2) for k in rs[0]['T']})
