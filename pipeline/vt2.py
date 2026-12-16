import sys,time,numpy as np
sys.path.insert(0,'.');import fastviterbi as FV,librosa
n=333;T=librosa.sequence.transition_local(n,71,window='triangle',wrap=False);T=np.kron(librosa.sequence.transition_loop(2,1-0.01),T)
eps=np.finfo(float).tiny;lt=np.log(T+eps);th=np.log(1e-4+eps)
rng=np.random.default_rng(0);lp=np.log(rng.random((11000,666))+eps);pi=np.log(np.ones(666)/666)
for f,nm in ((FV._orig,'orig'),(FV._viterbi,'diag')):
    f(lp[:50],lt,pi,th);t=time.perf_counter();r=f(lp,lt,pi,th);print(nm,time.perf_counter()-t)
    if nm=='orig': r0=r
    else: print(np.array_equal(r0[0],r[0]),np.array_equal(r0[1],r[1]))
