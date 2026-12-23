from load import *
def kf(a,b):
    ca=fold(a);cb=fold(b);ca=ca/max(ca.sum(),1e-9);cb=cb/max(cb.sum(),1e-9)
    out=lambda c:H._scale_out(c[None])[0]
    extra=max(0,out(.5*(ca+cb))-.5*(out(ca)+out(cb)))
    fA=H._keyfit(ca);fB=H._keyfit(cb);m=lambda c,f:(c*(1-f)).sum()
    mis=max(0,((m(cb,fA)-m(cb,fB))+.5*(m(ca,fB)-m(ca,fA)))/1.5)
    return max(0,1-.5*mis)*max(0,1-3*extra)
def sbar(a,b,k):
    a=H._th(a);b=H._th(b);te=min(1,min(a.sum(),b.sum())/.12);return te*(50+45*rel_c(a,b))*k+(1-te)*90
