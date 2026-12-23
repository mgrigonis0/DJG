import pickle,sys,glob,collections as C,numpy as np
R=[r for f in glob.glob(sys.argv[1]+'_?.pkl') for r in pickle.load(open(f,'rb'))]
for h in(False,True):
    q=[r for r in R if r['hard']==h and 'got' in r]; ok=[r for r in q if r['beats']==0 and abs(r['ms'])<5]
    print('hard' if h else 'plain',len(q),'none',sum(r['hard']==h and 'got' not in r for r in R),'first right',len(ok),'sure',sum(r['sure'] for r in q),'sure&wrong',sum(r['sure'] and r not in ok for r in q),'maxms',max(abs(r['ms']) for r in ok),'bpm',C.Counter(round(r['got']/r['bpm'],2) for r in q))
    for r in q:
        if r not in ok or abs(r['got']/r['bpm']-1)>.001: print('  ',r['i'],r['opening'],r['bpm'],round(r['got'],2),'beats',r['beats'],round(r['ms'],1),'sure' if r['sure'] else '-',round(r['margin'],2),r['net'],r['sections'],r['sound'],'fit',round(r['fit'],2),'on',round(r['on_grid'],2),'four' if r['four'] else '')
