import torch,math,importlib,sys
(q,k,v),s=torch.load('../input.pt',weights_only=True)
a,b,_=s[-2];n=q.shape[2];h=q.shape[1]
fn=importlib.import_module(sys.argv[1]+'.op').fused
native=torch.load('../native.pt',weights_only=True)
ix=torch.tensor([0,a-1,a,b-1,b,b+1,b+45,b+128,16415,33527,49007,56071,n-1],device='cuda')
configs=[(0,0),(.25,.1),(.5,.1),(.5,.2),(1,.05),(1,.1),(1,.2)]
torch.backends.cuda.matmul.allow_tf32=False
def stats(x,y):
 u=torch.zeros(5,dtype=torch.float64,device='cuda')
 for l in range(0,x.shape[1],512):
  xx=x[:,l:l+512].double();yy=y[:,l:l+512].double();e=(xx-yy).abs()
  u+=torch.stack([e.sum(),e.square().sum(),xx.square().sum(),yy.square().sum(),(xx*yy).sum()])
 m,r,c,d,w=u.tolist()
 print('full exact mae rmse cosine',m/x.numel(),(r/x.numel())**.5,w/math.sqrt(c*d),flush=True)
for beta,t in configs:
 y=fn(q,k,v,a,b,beta,t)
 assert torch.isfinite(y).all()
 if beta==0:
  exact=y
  stats(y,native)
 assert torch.equal(y[:,:b],exact[:,:b])
 errs=[];referrs=[]
 for u in range(0,h,4):
  z=q[:,u:u+4,ix].float()@k[:,u:u+4].float().transpose(2,3)/math.sqrt(128)
  mask=(torch.arange(n,device='cuda')>=a)&(torch.arange(n,device='cuda')<b)
  ja=z.masked_fill(mask,-torch.inf);au=z.masked_fill(~mask,-torch.inf)
  prior=(au.logsumexp(-1)-z.logsumexp(-1)).exp()
  gate=((1-beta)*prior+beta*t).unsqueeze(-1)
  prob=torch.where((ix>=b)[None,None,:,None],(1-gate)*ja.softmax(-1)+gate*au.softmax(-1),z.softmax(-1))
  ref=prob@v[:,u:u+4].float()
  errs.append((y.view(1,n,h,128)[:,ix,u:u+4].transpose(1,2).float()-ref).abs())
  referrs.append((native.view(1,n,h,128)[:,ix,u:u+4].transpose(1,2).float()-ref).abs())
 e=torch.cat(errs)
 print(beta,t,'vs FP32 MAE max, native deviation',e.mean().item(),e.max().item(),torch.cat(referrs).mean().item(),flush=True)
 assert e.mean()<.004 and e.max()<.1
