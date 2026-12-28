import torch,sys,math,importlib
torch.manual_seed(2026)
torch.backends.cuda.matmul.allow_tf32=False
def reference(q,k,v,a,b,beta,t,ix):
 score=(q[:,:,ix].float()@k.float().transpose(-1,-2))/math.sqrt(128)
 mask=(torch.arange(q.size(2),device='cuda')>=a)&(torch.arange(q.size(2),device='cuda')<b)
 joint=score.masked_fill(mask,-torch.inf)
 audio=score.masked_fill(~mask,-torch.inf)
 g=torch.sigmoid(audio.logsumexp(-1)-joint.logsumexp(-1))
 g=((1-beta)*g+beta*t).unsqueeze(-1)
 y=((1-g)*joint.softmax(-1)+g*audio.softmax(-1))@v.float()
 return torch.where((ix>=b)[None,None,:,None],y,score.softmax(-1)@v.float())
for name in sys.argv[1:]:
 fn=importlib.import_module(name+'.op').fused
 for n,a,b in [(385,31,95),(579,65,371),(1024,128,384),(1293,260,1027),(800,17,18),(1030,0,320),(1409,256,399)]:
  q,k,v=[x.transpose(0,1).unsqueeze(0) for x in torch.randn(n,3,4,128,device='cuda',dtype=torch.bfloat16).unbind(1)]
  ix=torch.arange(n,device='cuda')
  for beta,t in [(0,.1),(.25,.1),(.5,.1),(.5,.2),(1,.05),(1,.1),(1,.2),(1,0),(1,1)]:
   ref=reference(q,k,v,a,b,beta,t,ix)
   y=fn(q,k,v,a,b,beta,t).view(1,n,4,128).transpose(1,2).float()
   if not beta:y0=y
   assert torch.equal(y[:,:,:b],y0[:,:,:b])
   e=(ref-y).abs()
   print(name,n,beta,t,e.mean().item(),e.max().item(),flush=True)
   assert e.mean()<.002 and e.max()<.03
