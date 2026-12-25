import sys,torch,numpy as np; sys.path.insert(0,'/home/user/w/own'); from net import *
class Out(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): return torch.sigmoid(s.m((x-110)/45))
tag,c,o=sys.argv[1],int(sys.argv[2]),sys.argv[3]; m=Listener(c,more=eval(__import__("os").environ.get("MORE","()"))); m.load_state_dict(torch.load(f'/home/user/w/own/{tag}.pt')); m.eval(); w=Out(m).eval(); x=torch.zeros(1,3,348,1024)
torch.onnx.export(w,(x,),o,input_names=['x'],output_names=['y'],opset_version=18,dynamo=True,external_data=False)
import onnxruntime as ort,time; so=ort.SessionOptions(); so.intra_op_num_threads=1; s=ort.InferenceSession(o,so,providers=['CPUExecutionProvider']); X=np.load('/home/user/w/own/x/syn903.npz')['X'][:,:,:1024].astype(np.float32)[None]; t=time.time(); y=s.run(None,{'x':X})[0]; print('sec for 11.9 s of music',time.time()-t)
with torch.no_grad(): print('largest difference',abs(w(torch.from_numpy(X)).numpy()-y).max())
