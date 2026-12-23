"""times the analyser from outside, without changing it: time.py grid|rep audio grid.json out.json"""
import sys,time,threading,json,importlib.util,runpy,resource
mode,audio,gridf,out=sys.argv[1:5]; T0=time.time(); peak=[0,0]
def mem():
    while 1:
        d=dict(l.split(':',1) for l in open('/proc/self/status')); a=int(d['RssAnon'].split()[0])/1e6; r=int(d['VmRSS'].split()[0])/1e6; peak[0]=max(peak[0],a); peak[1]=max(peak[1],r); time.sleep(.05)
threading.Thread(target=mem,daemon=True).start()
if mode=='grid':
    sys.argv=['g',audio,gridf]; runpy.run_path('v2/grid_out.py',run_name='__main__'); S={}
else:
    sp=importlib.util.spec_from_file_location('A','v2/analyse.py'); A=importlib.util.module_from_spec(sp); sp.loader.exec_module(A); S={'imports':time.time()-T0}; st=[]
    def wrap(o,n):
        f=getattr(o,n)
        def g(*a,**k):
            t=time.time(); st.append(0.)
            try: return f(*a,**k)
            finally:
                d=time.time()-t; S[n]=S.get(n,0)+d-st.pop()
                if st: st[-1]+=d
        setattr(o,n,g)
    for n in 'side_delay find_kicks find_drums describe_drum clean note_net find_notes group_sounds P_all'.split(): wrap(A,n)
    wrap(A.librosa,'load'); sys.argv=['a',audio,gridf,out]
    R=A.analyse(audio,json.load(open(gridf))); json.dump(R,open(out,'w'),separators=(',',':'))
tot=time.time()-T0; S['rest']=tot-sum(S.values()); u=resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps(dict(mode=mode,total=round(tot,1),cpu=round(u.ru_utime+u.ru_stime,1),peak_gb=round(peak[0],1),peak_with_mapped_files_gb=round(peak[1],1),stages={k:round(v,1) for k,v in S.items()})))
