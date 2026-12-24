import sys; sys.path.insert(0,'/home/user/w/v5')
from learnhits import *; import learnhits
if __name__=='__main__':
    R6=SETS['DEV']+[n+'_b' for n in SETS['DEV']]+SETS['VAL']; TR=R6+[n+'_nd' for n in R6]+SYN+[f'syn{k:03d}' for k in range(32,96)]
    with ProcessPoolExecutor(4) as x: list(x.map(prep,TR+SYNV))
    ms=train(TR); pickle.dump(ms,open('/home/user/w/v5/m_hits_final.pk','wb')); [m.save_model(f'/home/user/w/v5/model_hits_{k}.txt') for k,m in enumerate(ms,1)]; ev('house',ms,SYNV)
