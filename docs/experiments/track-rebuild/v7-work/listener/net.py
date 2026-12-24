import torch,torch.nn as nn,torch.nn.functional as F
HAR=[-36,0,36,57,72,84,93,108]      # half, 1, 2, 3, 4, 5, 6, 8 times the frequency, in thirds of a key
class Block(nn.Module):
    """looks a little further in time with every block, then at the keys up to two octaves around"""
    def __init__(s,c,d,m=16,w=25):
        super().__init__(); s.n=nn.BatchNorm2d(c); s.a=nn.Conv2d(c,c,3,padding=(1,d),dilation=(1,d)); s.b=nn.Conv2d(c,c,3,padding=1); s.m=nn.Conv2d(c,m,1); s.k=nn.Conv2d(m,c,(w,1),padding=(w//2,0))
        nn.init.zeros_(s.b.weight); nn.init.zeros_(s.k.weight)
    def forward(s,x): h=F.relu(s.n(x)); return x+s.b(F.relu(s.a(h)))+s.k(F.relu(s.m(h)))
class Listener(nn.Module):
    """3 windows x harmonics on a grid of thirds of a key -> 88 keys: does a note start here, does it sound here"""
    def __init__(s,c=40,dil=(1,2,4,8,2,1),more=()):
        super().__init__(); s.i=nn.Conv2d(3*len(HAR),c,(5,4),padding=(1,1),stride=(3,2)); s.key=nn.Parameter(torch.zeros(1,c,88,1)); s.b=nn.ModuleList([Block(c,d) for d in dil]+[Block(c,d,24,49) for d in more]); s.n=nn.BatchNorm2d(c); s.o=nn.Conv2d(c,4,(1,3),padding=(0,1)); s.o.bias.data[:]=torch.tensor([-4.,-4.,-2.5,-2.5])
    def stack(s,x):
        """x: B 3 348 T. the middle bin of key 0 (A0) is 13"""
        x=F.pad(x,(0,0,48,120)); return torch.cat([x[:,:,48+12+h:48+12+h+264] for h in HAR],1)
    def forward(s,x):
        T=x.shape[3]; x=s.i(s.stack(F.pad(x,(0,T%2))))+s.key
        for b in s.b: x=b(x)
        y=s.o(F.relu(s.n(x))); b,_,k,t=y.shape          # works in steps of two frames, answers for each
        return y.view(b,2,2,k,t).permute(0,1,3,4,2).reshape(b,2,k,2*t)[...,:T]
