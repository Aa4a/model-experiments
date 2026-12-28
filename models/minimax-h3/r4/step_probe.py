import torch,time
import comfy.ldm.minimax.model as m
orig=m.optimized_attention
events=[]
def probe(*args,**kw):
 opt=kw['transformer_options']
 if args[0].peek().shape[2]!=71108:return orig(*args,**kw)
 layout=opt['minimax_h3_layout']
 i=opt['block_index']
 if i==0 and events:
  torch.cuda.synchronize()
  t=[a.elapsed_time(b) for a,b in events]
  print('R0PROFILE',len(t),sum(t),min(t),max(t),events[0][0].elapsed_time(events[-1][1]),t,flush=True)
  raise RuntimeError('R0 data collected')
 a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
 a.record()
 y=orig(*args,**kw)
 b.record();events.append((a,b))
 return y
m.optimized_attention=probe
NODE_CLASS_MAPPINGS={'R0Measure':type('Dummy',(),{'INPUT_TYPES':classmethod(lambda cls:{'required':{}}),'RETURN_TYPES':(),'FUNCTION':'noop','CATEGORY':'test'})}
