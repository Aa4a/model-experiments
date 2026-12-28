import sys
sys.path.insert(0,'..')
import sys, torch,importlib
from torch.nn.functional import scaled_dot_product_attention as sdpa
fn=importlib.import_module(sys.argv[1]+'.op').fused
(q,k,v),segments=torch.load('input.pt',weights_only=True)
a,b,_=next(t for t in segments if t[2]=='audio')
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
 eager=fn(q,k,v,a,b,1.5)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph,stream=stream):
  y=fn(q,k,v,a,b,1.5)
 graph.replay()
 print('replay',torch.equal(y,eager),flush=True)
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
  z=fn(q,k,v,a,b,1.5)
  torch.cuda.synchronize()
 print([(e.name,e.device_time_total) for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA])
