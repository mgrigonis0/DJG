import json,sys,math
def walk(a,b,path,st):
    if isinstance(a,dict):
        if set(a)!=set(b): st['diff'].append((path,'keys')); return
        for k in a: walk(a[k],b[k],path+'/'+str(k),st)
    elif isinstance(a,list):
        if len(a)!=len(b): st['diff'].append((path,'len %d vs %d'%(len(a),len(b)))); return
        for i,(x,y) in enumerate(zip(a,b)): walk(x,y,path+'[%d]'%i,st)
    elif isinstance(a,float) or isinstance(b,float):
        st['n']+=1
        if not (a==b or (isinstance(a,float) and math.isnan(a) and math.isnan(b))):
            d=abs(a-b); st['ne']+=1; st['max']=max(st['max'],d)
            if len(st['ex'])<5: st['ex'].append((path,a,b))
    else:
        st['n']+=1
        if a!=b: st['diff'].append((path,a,b))
for ref,new in zip(sys.argv[1::2],sys.argv[2::2]):
    A=json.load(open(ref));B=json.load(open(new))
    st=dict(n=0,ne=0,max=0.0,diff=[],ex=[])
    walk(A,B,'',st)
    print(ref.split('/')[-1],'values',st['n'],'float mismatches',st['ne'],'max abs diff',st['max'],'other diffs',len(st['diff']),st['diff'][:5],st['ex'][:3])
