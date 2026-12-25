"""Our own drum listener: the same view of the sound as the note listener, and per frame whether a kick, snare or clap, closed hat, open hat or cymbal, tom, other percussion starts"""
import torch,torch.nn as nn,torch.nn.functional as F
CLS=('kick','snare','hat','open','tom','perc')
class R2(nn.Module):
    def __init__(s,c,d=1): super().__init__(); s.a=nn.Conv2d(c,c,(5,3),padding=(2,d),dilation=(1,d),groups=c); s.b=nn.Conv2d(c,2*c,1); s.c=nn.Conv2d(2*c,c,1); s.n=nn.GroupNorm(4,c)
    def forward(s,x): return x+s.c(F.gelu(s.b(s.n(s.a(x)))))
class R1(nn.Module):
    def __init__(s,c,d): super().__init__(); s.a=nn.Conv1d(c,c,5,padding=2*d,dilation=d,groups=c); s.b=nn.Conv1d(c,2*c,1); s.c=nn.Conv1d(2*c,c,1); s.n=nn.GroupNorm(4,c)
    def forward(s,x): return x+s.c(F.gelu(s.b(s.n(s.a(x)))))
class Drums(nn.Module):
    def __init__(s,c=24,h=160):
        super().__init__(); s.i=nn.Conv2d(6,c,(7,3),stride=(3,1),padding=(2,1)); s.a=nn.Sequential(R2(c),R2(c,2)); s.d1=nn.Conv2d(c,2*c,(4,1),stride=(4,1)); s.b=nn.Sequential(R2(2*c),R2(2*c,2)); s.d2=nn.Conv2d(2*c,2*c,(3,1),stride=(3,1)); s.f=nn.Conv1d(2*c*9,h,1); s.t=nn.Sequential(*[R1(h,d) for d in(1,2,4,8,1,2)]); s.o=nn.Conv1d(h,len(CLS),1)
    def forward(s,x):
        """x: B 3 348 T, scaled. The rise since two frames ago is given as well"""
        d=F.relu(x-torch.cat([x[...,:1],x[...,:1],x[...,:-2]],-1)); x=s.i(torch.cat([x,d],1)); x=s.b(s.d1(s.a(x))); x=s.d2(x); return s.o(F.gelu(s.t(F.gelu(s.f(x.flatten(1,2))))))
