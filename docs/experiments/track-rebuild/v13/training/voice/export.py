import sys,torch,numpy as np; sys.path.insert(0,'/home/user/w/voc'); from net import *
class Out(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): a,b=s.m((x-110)/45); return a.sigmoid(),b.sigmoid()
m=Voice(); m.load_state_dict(torch.load(f'/home/user/w/voc/{sys.argv[1]}.pt')); w=Out(m.eval()).eval(); x=torch.zeros(1,3,348,1536); o=sys.argv[2]
torch.onnx.export(w,(x,),o,input_names=['x'],output_names=['here','keys'],opset_version=18,dynamo=True,external_data=False)
import onnxruntime as ort; X=np.load('/home/user/w/own/x/syn903.npz')['X'][:,:,:1536].astype(np.float32)[None]; y=ort.InferenceSession(o,providers=['CPUExecutionProvider']).run(None,{'x':X})
with torch.no_grad(): print('largest difference',[abs(a.numpy()-b).max() for a,b in zip(w(torch.from_numpy(X)),y)])
