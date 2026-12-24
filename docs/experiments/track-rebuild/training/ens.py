import sys; sys.path.insert(0,'/home/user/w/v5')
import learn2; from learn2 import *; import pickle
L=lambda n:pickle.load(open(f'/home/user/w/v5/m_{n}.pk','rb')); A,Bg=L('r4'),L('r4big'); C={}
def ap(ms,n):
    if n not in C: C[n]=(apply2(A,n)[1],apply2(Bg,n)[1])
    a,b=C[n]; q=a*0
    return None,dict(small=a,big=b,mean=(a+b)/2,geo=np.sqrt(a*b))[ms]
learn2.apply2=ap; ab=((.35,.5),(.4,.55),(.45,.6),(.5,.65))
for k in('small','big','mean'):
    learn2.trio(k,k)
    for nm,S in dict(real=SETS['VAL'],house=SYNV,f=['made_f','made_h']).items(): learn2.table(k+' '+nm,k,S,ab)
