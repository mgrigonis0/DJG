import sys,torch; sys.path.insert(0,'/home/user/w/drm'); from net import *
m=Drums(); m.load_state_dict(torch.load(f'/home/user/w/drm/{sys.argv[1]}.pt')); m.eval(); x=torch.randn(1,3,348,400)
torch.onnx.export(m,(x,),sys.argv[2],input_names=['x'],output_names=['y'],dynamic_shapes={'x':{3:torch.export.Dim('t',min=16,max=20000)}},dynamo=True,external_data=False)
import onnxruntime as o,numpy as np; z=torch.randn(1,3,348,731); print('largest difference',abs(o.InferenceSession(sys.argv[2]).run(None,{'x':z.numpy()})[0]-m(z).detach().numpy()).max())
