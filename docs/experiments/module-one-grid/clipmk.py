import pickle,sys,os; from clicks import clip
import numpy as np
O='/mnt/project-files/module-one-grid/listen'; os.makedirs(O,exist_ok=True)
L=[('own_bfa5f4ce','s8','feat','Blue Hawaii',2),('x137598','s8','feat','x137598',2),('x141952','s8','feat','x141952',-1),('x113450','fr2','f2_feat','x113450',-1),('x071104','fr_new','fr_feat','x071104',-2)]
for k,r,f,n,alt in L:
    g=pickle.load(open(f'../data/{r}/{k}.pkl','rb')); y=np.load(f'../data/{f}/{k}.y.npy').astype(np.float32)/32767
    for v,s in(('A',0),('B',alt)):
        t=g['first']+s*60/g['bpm']; t+=4*60/g['bpm']*(t<-.05); clip(y,g,f'{O}/{n} {v}.mp3',s); print(n,v,'1 at %.2f'%t,'bpm %.2f'%g['bpm'],'sure',g['sure'],'margin %.2f'%g['margin'])
