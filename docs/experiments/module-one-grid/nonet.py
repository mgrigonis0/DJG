"""checks that don't use the network's downbeats: do the section changes and the start of the sound point at the same "1"? scored against unscored"""
import sys; D=sys.argv.pop(); import cons,pickle,numpy as np
from score import lab
clear={k for k,(b,s,c) in lab.items() if s}; steady=list(cons.auto)+[c[0] for c in cons.chk]
for nm,K in(('clear answer',[k for k in steady if k in clear]),('unscored',[k for k in steady if k not in clear])):
    G=[pickle.load(open(f'{D}/{k}.pkl','rb')) for k in K]; G=[g for g in G if g['steady']]
    a=[g for g in G if max(g['sound'])>=.75]; b=[g for g in G if sorted(g['sections'])[-1]-sorted(g['sections'])[-2]>.15]
    no=lambda g:int(np.argmax(np.array(g['net'])+np.array(g['sections'])))
    print(nm,len(G),'sure',sum(g['sure'] for g in G),'| starts on a beat',len(a),': net+sections alone choose it',sum(no(g)==np.argmax(g['sound']) for g in a),'| clear section vote',len(b),': net alone agrees',sum(np.argmax(g['net'])==np.argmax(g['sections']) for g in b),': module agrees',sum(g['one']==np.argmax(g['sections']) for g in b))
    q=[g for g in a if g['sure']]; print('   sure & starts on a beat',len(q),'agree',sum(g['one']==np.argmax(g['sound']) for g in q))
