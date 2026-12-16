exec(open('/tmp/v4/base.py').read())
DIMS={'timbre':('bright','flat','full'),'rhythm':('pulse','onset','perc'),'low':('low',),'dyn':('loud','crest')}
def dimw(t,r,l,d):
    w={}
    for dim,share in zip(DIMS,(t,r,l,d)):
        for a in DIMS[dim]: w[a]=share/len(DIMS[dim])
    return w
V={'v3 now':{},
 'dims .33/.42/.13/.11 (v3 shares, equal inside)':dict(w=dimw(.33,.42,.13,.11)),
 'dims equal .25 each':dict(w=dimw(.25,.25,.25,.25)),
 'dims timbre-led .40/.30/.15/.15':dict(w=dimw(.40,.30,.15,.15)),
 'v3 + drive gate .5':dict(gate=0.5),
}
if __name__=='__main__':
    for n,kw in V.items(): print(f'{n:48s}',np.round(evaluate(merpk,fmak,**kw),2), ' crate rho',round(spearmanr([raw(k,**kw) for k in crk],[CR[k[6:]] for k in crk])[0],2))
