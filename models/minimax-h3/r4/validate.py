import sys
sys.path.insert(0,'..')
import torch,math,sys
import torch.nn.functional as F
from H3FusedAudio.op import fused
torch.manual_seed(42)
for n,a,b in [(129,1,128),(397,136,289),(683,5,632),(700,420,450),(1145,16,700),(1920,768,1200)]:
 q,k,v=[x.transpose(0,1).unsqueeze(0) for x in torch.randn(n,3,4,128,device='cuda',dtype=torch.bfloat16).unbind(1)]
 for g in (1,1.2,1.5,2):
  scores=(q.float()@k.float().transpose(-1,-2))/math.sqrt(128)
  scores[:,:,b:,a:b]+=math.log(g)
  ref=(scores.softmax(-1)@v.float()).transpose(1,2).reshape(1,n,-1)
  y=fused(q,k,v,a,b,g).float()
  e=(ref-y).abs()
  print(n,g,e.mean().item(),e.max().item(),flush=True)
  assert e.mean()<.001 and e.max()<.02
