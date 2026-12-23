import csv,sys,pickle,os,numpy as np,itertools,cons
sel=cons.sel; S=cons.S
eye={r['track']:(int(r['one']),r['sure']=='1') for r in csv.DictReader(open('eye.csv')) if r['one']!=''}
lab={**{k:(b,True,'auto') for k,b in cons.auto.items()},**{k:(v[0],v[1],'eye') for k,v in eye.items()}}
def hold(k): return k[0]=='x' and sel.split[int(k[1:])]=='hold'
G={k:pickle.load(open(f'{S}/{k}.pkl','rb')) for k in lab if os.path.exists(f'{S}/{k}.pkl')}
if __name__=='__main__':
    print(len(lab),'eye',len(eye),'missing',[k for k in lab if k not in G])
    for k,(b,s,src) in lab.items():
        g=G.get(k)
        if g and g['one']!=b: print(k,'label',b,'got',g['one'],'sure' if s else 'maybe','HOLD' if hold(k) else 'dev',src,round(g['bpm'],2),'m',round(g['margin'],2),g['net'],g['sections'],g['sound'],cons.dom(pickle.load(open(f'{S}_ev/{k}.pkl','rb'))[1])[0],cons.dom(pickle.load(open(f'{S}_ev/{k}.pkl','rb'))[2])[0])
    for wn,ws,wt in itertools.product([1],[.4,.6,.8,1,1.3],[.3,.45,.6,.8,1]):
        r={}
        for k,(b,s,src) in lab.items():
            g=G.get(k)
            if not g or not s: continue
            p=int(np.argmax(wn*np.array(g['net'])+ws*np.array(g['sections'])+wt*np.array(g['sound'])))
            r.setdefault((hold(k),src),[]).append(p!=b)
        print(ws,wt,{('hold' if a else 'dev')+' '+c:f'{sum(v)}/{len(v)}' for (a,c),v in sorted(r.items())})
