import inspect,torch,json,pathlib
import comfy.ldm.minimax.model as m
base=pathlib.Path(__file__).resolve().parents[2]
orig=m.optimized_attention
def probe(*a,**kw):
 q,k,v=[c.peek() for c in a[:3]]
 if q.shape[2]<30000:return orig(*a,**kw)
 caller=inspect.currentframe()
 while caller and 'layout' not in caller.f_locals:caller=caller.f_back
 layout=caller.f_locals['layout']
 print('PROBE',q.shape,q.dtype,[x.stride() for x in (q,k,v)],layout.segments,kw['preferred_attention'].function,kw['transformer_options'].keys(),flush=True)
 torch.save(((q,k,v),list(layout.segments)),base/'input.pt')
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
  y=orig(*a,**kw)
  torch.cuda.synchronize()
 print('PROFILE',p.key_averages().table(sort_by='self_cuda_time_total',row_limit=12),flush=True)
 torch.save(y,base/'native.pt')
 raise RuntimeError('Probe finished, stopping before next block')
m.optimized_attention=probe
NODE_CLASS_MAPPINGS={'ProbeDummy':type('Dummy',(),{'INPUT_TYPES':classmethod(lambda cls:{'required':{}}),'RETURN_TYPES':(),'FUNCTION':'noop','CATEGORY':'test'})}
