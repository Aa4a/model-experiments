import torch,sys,statistics,importlib
sys.path.append('..')
(q,k,v),s=torch.load('../input.pt',weights_only=True)
a,b,_=s[-2];h=q.shape[1];n=q.shape[2]
def pick(name):
 if name=='native':return lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v).transpose(1,2).view(1,n,-1)
 if name=='v2':
  from H3FusedAudio.op import fused
  return lambda:fused(q,k,v,a,b,1.5)
 fn=importlib.import_module(name+'.op').fused
 return lambda:fn(q,k,v,a,b,.25,.10)
modes={m:pick(m) for m in sys.argv[2:]}
times={m:[] for m in modes}
for i in range(int(sys.argv[1])+1):
 for m in (list(modes) if i%2==0 else list(modes)[::-1]):
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats();init=torch.cuda.memory_allocated()
  st=torch.cuda.Event(enable_timing=True);ed=torch.cuda.Event(enable_timing=True)
  st.record();y=modes[m]();ed.record();ed.synchronize()
  t=st.elapsed_time(ed);mem=(torch.cuda.max_memory_allocated()-init)/2**20
  if i:times[m].append(t)
  print(i,m,t,mem,flush=True)
  del y
print({m:statistics.median(t) for m,t in times.items()})
