from chk8 import *
for c64 in (0, .3, .6, 1.0):
  for lam in (.9, 1.0, 1.1):
    pp.PH_LEN[64] = c64; pp.PH_LAM = lam
    a = ev6(fn, A); b = ev6(fn, B); c, e = secstats(A + B)
    print(c64, lam, 'A', fmt6(a)[:150], '| B', 'P %.0f R %.0f H %.0f G %.0f' % (b['P']*100, b['R']*100, b['H']*100, b['G']*100), '64s', c[64], flush=True)
