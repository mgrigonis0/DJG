exec(open('/tmp/v4/base.py').read())
print('v3 check',np.round(evaluate(merpk,fmak),2))
# residual vs consensus (all 51) and listeners; correlate with ingredients
ids=[int(k[4:]) for k in fmak]; ours=np.array([raw(k) for k in fmak])
res=rankdata(ours)/len(ours)-cons.loc[ids].rank(pct=True).values
ours_m=np.array([raw(k) for k in merpk]); res_m=rankdata(ours_m)/len(ours_m)-rankdata([merp[k[5:]]['people'] for k in merpk])/len(merpk)
print('ingredient vs over-rating (positive = tracks high on it are overrated)')
for a in en.WEIGHTS:
    v=[en.scale(F[k][0][a],*en.ANCHORS[a]).mean() for k in fmak]; vm=[en.scale(F[k][0][a],*en.ANCHORS[a]).mean() for k in merpk]
    print(f"  {a:6s} house {spearmanr(v,res)[0]:+.2f}  listeners {spearmanr(vm,res_m)[0]:+.2f}")
A=np.array([[en.scale(F[k][0][a],*en.ANCHORS[a]).mean() for a in en.WEIGHTS] for k in fmak+merpk])
C=np.corrcoef(A.T); ks=list(en.WEIGHTS)
print('corr bright-flat %.2f bright-full %.2f flat-full %.2f'%(C[ks.index('bright'),ks.index('flat')],C[ks.index('bright'),ks.index('full')],C[ks.index('flat'),ks.index('full')]))
for t in ['Nothing Like','Xor']:
    i=mk.index[mk.title.str.startswith(t)][0]; k='fma:'+str(i)
    print(t,round(raw(k),1),'mik',mk.mik.loc[i],'echo',mk.echonest_energy.loc[i],{a:round(float(en.scale(F[k][0][a],*en.ANCHORS[a]).mean()),2) for a in en.WEIGHTS})
