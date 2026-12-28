import sys
sys.path.insert(0,'..')
import torch,sys,statistics,importlib
from torch.nn.functional import scaled_dot_product_attention as sdpa
(q,k,v),s=torch.load('input.pt',weights_only=True)
a,b,_=next(x for x in s if x[2]=='audio')
fn=importlib.import_module(sys.argv[1]+'.op').fused
def run(g):
 if g==0:return sdpa(q,k,v).transpose(1,2).view(1,q.shape[2],-1)
 return fn(q,k,v,a,b,g)
for g in (0,1.5):run(g)
torch.cuda.synchronize()
ts={0:[],1:[],1.5:[]}
for i in range(9):
 for g in [[0,1.5,1],[1.5,1,0],[1,0,1.5]][i%3]:
  start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
  start.record();y=run(g);end.record();end.synchronize();t=start.elapsed_time(end)
  ts[g].append(t);del y
 print(i,*[round(v[-1],3) for v in ts.values()],flush=True)
print('medians',*[statistics.median(t) for t in ts.values()])
