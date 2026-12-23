import pickle,numpy as np
from score import lab,hold,S
P=[];bp=[];half=[];one={'app':0,'new':0};n=0;tl=0;first={'app':0,'new':0};W=[];bw=0
for k,(b,s,c) in lab.items():
    if not s: continue
    g=pickle.load(open(f'{S}/{k}.pkl','rb')); h=pickle.load(open(f'../data/s4/{k}.pkl','rb')); bars,bpm=pickle.load(open(f'../data/app/{k}.pkl','rb'))
    n+=1; ib=60/h['bpm']; IB=60/g['bpm']; bars=np.array(bars)
    # reference first marker = this module's when its 1 is right, else moved to the labelled beat
    x=round((h['first']-g['beat0'])/IB)%4; ref=h['first'] if x==b else None
    one['new']+=x==b
    r=min((bpm*m/h['bpm'] for m in(1,2,.5)),key=lambda q:abs(q-1)); 
    e=abs(r-1)*h['bpm']; bp.append(e)
    if e>.5: tl+=1; W.append((k,round(bpm,2),h['bpm'])); continue
    # app's "1" where the music starts
    t=bars[bars>=h['start']-.9*ib][0]; q=(t-g['beat0'])/IB; ok=round(q)%4==b; one['app']+=ok
    if ref is not None: j=(t-ref)/ib; P.append(1000*(j-round(j))*ib); first['app']+=(round(j)==0)
bp=np.array(bp);P=np.array(P)
print('n',n,'1 right',one,'app first marker = ref',first,'app wrong tempo',tl,W)
print('bpm diff app vs module: median %.4f p90 %.4f max(ok) %.3f; >.05: %d'%(np.median(bp),np.percentile(bp,90),bp[bp<.5].max(),(bp>.05).sum()))
print('app marker offset ms: median %.1f p5 %.1f p95 %.1f max|.| %.1f'%(np.median(P),*np.percentile(P,[5,95]),abs(P).max()), '>10ms',(abs(P)>10).mean(),'>20ms',(abs(P)>20).mean())
