from proto import *
def prom(v,f=.25):
    return v>=f*v.max() if v.max()>0 else v>0
def feats(a,b,K=K0):
    """a,b: 36-dim note vectors of the two tracks for the same bar (any scale)"""
    a=H._th(a);b=H._th(b);sa=a.sum();sb=b.sum()
    an=a/sa;bn=b/sb;m=(an+bn)/2
    Dx=an@K@bn;own=.5*(an@K@an+bn@K@bn)
    pa=prom(a);pb=prom(b);peak=(K[np.ix_(pa,pb)]).max() if pa.any() and pb.any() else 0
    return dict(Dx=Dx,own=own,Hmix=harmonicity(fold(m)),dH=harmonicity(fold(m))-.5*(harmonicity(fold(an))+harmonicity(fold(bn))),peak=peak,relc=rel_c(a,b))
