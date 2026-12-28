import sys
sys.path.insert(0,'..')
import torch,math
from H3FusedAudio.op import fused
(q,k,v),s=torch.load('input.pt',weights_only=True)
a,b,_=next(x for x in s if x[2]=='audio')
# FP32 oracle on selected query rows and all K/V; validation only
ix=[0,7050,7072,8270,9475,9476,9477,9500,9999,10112,37436,71107]
y0=fused(q,k,v,a,b,1)
for gamma in [1,1.2,1.5,2]:
 y=fused(q,k,v,a,b,gamma)
 assert torch.equal(y[:,:b],y0[:,:b])
 yh=y.view(1,-1,56,128).transpose(1,2)
 errs=[]
 for l in range(0,56,4):
  z=q[:,l:l+4,ix].float()@k[:,l:l+4].float().transpose(2,3)/math.sqrt(128)
  z[:,:,5:,a:b]+=math.log(gamma)
  ref=z.softmax(-1)@v[:,l:l+4].float()
  errs.append((yh[:,l:l+4,ix].float()-ref).abs())
 e=torch.cat(errs)
 print(gamma,'oracle MAE/max',e.mean().item(),e.max().item(),'effect', (y[:,b:b+256].float()-y0[:,b:b+256]).abs().mean().item(),flush=True)
