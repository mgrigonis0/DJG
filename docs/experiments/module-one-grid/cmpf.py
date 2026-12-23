import pickle,numpy as np
from score import lab,hold,S
import cons,os
def one_rel(g,h):   # h's 1 expressed as beat index in g's grid
    return ((h['first']-g['beat0'])/(60/g['bpm']))
bad=[];n=0;tempo=[]
for k,(b,s,c) in lab.items():
    g=pickle.load(open(f'{S}/{k}.pkl','rb')); h=pickle.load(open(f'../data/s2f/{k}.pkl','rb'))
    if h is None: print('none',k); continue
    if abs(g['bpm']-h['bpm'])>.02: tempo.append((k,round(g['bpm'],3),round(h['bpm'],3))); continue
    x=one_rel(g,h); n+=1
    if round(x)%4!=b: bad.append((k,s,c,round(x,2),b,round(h['margin'],2)))
print(n,'final0 on slices wrong',bad); print('tempo differs',tempo)
