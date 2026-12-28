import sys
sys.path.insert(0,'..')
import torch,statistics,sys,time
from H3FusedAudio.op import fused
import torch.nn.functional as F
(q,k,v),s=torch.load('input.pt',weights_only=True)
a,b,_=next(x for x in s if x[2]=='audio')
def call(g):
 if g==0:return F.scaled_dot_product_attention(q,k,v).transpose(1,2).view(1,q.shape[2],-1)
 return fused(q,k,v,a,b,g)
def compare(x,y):
 # Evaluate in chunks so FP32 validation never affects benchmark peaks.
 z=torch.zeros(6,dtype=torch.float64,device=q.device)
 for i in range(0,x.shape[1],1024):
  xx=x[:,i:i+1024].double();yy=y[:,i:i+1024].double();e=(xx-yy).abs()
  z+=torch.stack([e.sum(),e.square().sum(),xx.square().sum(),yy.square().sum(),(xx*yy).sum(),(e!=0).sum()])
 d,r,u,t,w,c=z.tolist()
 print('mae rmse cos mismatch',d/x.numel(),(r/x.numel())**.5,w/(u*t)**.5,c/x.numel(),flush=True)
print(q.shape,q.stride(),s,flush=True)
native=call(0)
compare(native,torch.load('native.pt',weights_only=True))
compare(native,call(1))
del native
def measure(g):
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 init=torch.cuda.memory_allocated()
 st=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
 st.record();o=call(g);end.record();end.synchronize()
 return round(st.elapsed_time(end),3),(torch.cuda.max_memory_allocated()-init)/2**20
times={0:[],1:[],1.5:[]}
for i in range(int(sys.argv[1])+1):
 for g in ([0,1,1.5] if i%2==0 else [1.5,1,0]):
  t,m=measure(g);print(i,g,t,m,flush=True)
  if i:times[g].append(t)
print('median', {g:statistics.median(t) for g,t in times.items()},flush=True)
