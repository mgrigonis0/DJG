import sys; sys.path.insert(0,'/home/user/w/v5')
import learn2; from learn2 import *; import pickle
M={k:pickle.load(open(f'/home/user/w/v5/m_{k}.pk','rb')) for k in('r4','r4big','final')}; C={}; ap2=learn2.apply2
def ap(ms,n):
    for k in M:
        if (k,n) not in C: C[k,n]=ap2(M[k],n)[1]
    return None,np.mean([C[k,n] for k in ms.split('+')],0)
learn2.apply2=ap
for k in('r4','r4big','final','r4+r4big','r4+final','r4+r4big+final'):
    for nm,S in dict(house=SYNV,fh=['made_f','made_h']).items(): learn2.table(k[:10]+' '+nm,k,S,((.45,.6),(.5,.65)))
