"""Our own voice listener. The body of our note listener hears the keys, a second look hears the colour of the sound; together they say, 43 times a second,
whether somebody sings or speaks, and on which key"""
import sys,torch,torch.nn as nn,torch.nn.functional as F; sys.path.insert(0,'/home/user/w/own')
import importlib.util as iu; _s=iu.spec_from_file_location('own_net','/home/user/w/own/net.py'); _m=iu.module_from_spec(_s); _s.loader.exec_module(_m); Listener=_m.Listener; HERE='/home/user/w/'
class R2(nn.Module):
    def __init__(s,c,d=1): super().__init__(); s.a=nn.Conv2d(c,c,(5,3),padding=(2,d),dilation=(1,d),groups=c); s.b=nn.Conv2d(c,2*c,1); s.c=nn.Conv2d(2*c,c,1); s.n=nn.GroupNorm(4,c)
    def forward(s,x): return x+s.c(F.gelu(s.b(s.n(s.a(x)))))
class R1(nn.Module):
    def __init__(s,c,d): super().__init__(); s.a=nn.Conv1d(c,c,5,padding=2*d,dilation=d,groups=c); s.b=nn.Conv1d(c,2*c,1); s.c=nn.Conv1d(2*c,c,1); s.n=nn.GroupNorm(4,c)
    def forward(s,x): return x+s.c(F.gelu(s.b(s.n(s.a(x)))))
class Voice(nn.Module):
    def __init__(s,c=24,h=160):
        super().__init__(); s.L=Listener(56); s.i=nn.Conv2d(3,c,(7,4),stride=(3,2),padding=(2,1)); s.a=nn.Sequential(R2(c),R2(c,2)); s.d1=nn.Conv2d(c,2*c,(4,1),stride=(4,1)); s.b=nn.Sequential(R2(2*c),R2(2*c,2)); s.d2=nn.Conv2d(2*c,2*c,(3,1),stride=(3,1))
        s.k=nn.Conv2d(56,8,1); s.f=nn.Conv1d(2*c*9+8*88,h,1); s.t=nn.Sequential(*[R1(h,d) for d in(1,2,4,8,16,1,4)]); s.o=nn.Conv1d(h,1,1)
        s.q=nn.Conv1d(h,56,1); s.p=nn.Conv2d(56,40,(5,3),padding=(2,1)); s.p2=nn.Conv2d(40,1,(3,3),padding=1); nn.init.constant_(s.p2.bias,-4.)
    def forward(s,x):
        """x: B 3 348 T, scaled, T even. voice present: B T/2; the key it is on: B 88 T/2"""
        y=s.L.i(s.L.stack(x))+s.L.key
        for b in s.L.b: y=b(y)
        y=F.relu(s.L.n(y)); z=s.d2(s.b(s.d1(s.a(s.i(x))))).flatten(1,2); h=F.dropout(F.gelu(s.t(F.gelu(s.f(torch.cat([z,F.gelu(s.k(y)).flatten(1,2)],1))))),.25,s.training)
        return s.o(h)[:,0],s.p2(F.gelu(s.p(y*(1+s.q(h)[:,:,None]))))[:,0]
def fresh(): m=Voice(); m.L.load_state_dict(torch.load(HERE+'own/a2.pt')); return m
