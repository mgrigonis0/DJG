import pickle, numpy as np
D = pickle.load(open('/tmp/fma.pkl','rb')); R = pickle.load(open('/tmp/fma.pkl.2','rb'))
mm = lambda x: f'{int(x//60)}:{int(x%60):02d}'
for k, d in D.items():
    b = d['bars'] + [d['dur']]; ins = [a for a in d['an']]
    s = []
    for a in ins: s.append(f"{a['kind']} {mm(b[a['a']])}-{mm(b[a['b']])} ({a.get('bars','?')} bars)")
    odd = [f"{mm(b[i])}({(b[i+1]-b[i])/d['barlen']:.2f})" for i in d['oddbars']]
    o8 = [mm(b[i]) for i in d['off8']]
    if s or odd or len(d['off8']) >= 3: print(k, d['name'][:30], '|', '; '.join(s), '| oddbars', odd, '| off8', o8)
