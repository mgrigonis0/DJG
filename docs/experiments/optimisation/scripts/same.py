import pickle,sys,numpy as np
a=pickle.load(open(sys.argv[1],'rb'));b=pickle.load(open(sys.argv[2],'rb'))
def eq(x,y,path=''):
    if type(x)!=type(y): return [path+' type']
    if isinstance(x,dict):
        out=[]
        if set(x)!=set(y): return [path+' keys']
        for k in x: out+=eq(x[k],y[k],path+'/'+str(k))
        return out
    if isinstance(x,(list,tuple)):
        if len(x)!=len(y): return [path+' len']
        out=[]
        for i,(u,v) in enumerate(zip(x,y)): out+=eq(u,v,path+'[%d]'%i)
        return out
    if isinstance(x,np.ndarray): return [] if np.array_equal(x,y,equal_nan=True) else [path]
    if isinstance(x,float) and x!=x and y!=y: return []
    return [] if x==y else [path]
d=eq(a,b);print('differences',len(d),d[:10])
