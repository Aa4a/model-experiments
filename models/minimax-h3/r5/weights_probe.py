import torch,json,pathlib
import comfy.ldm.minimax.model as m
orig=m.optimized_attention
results=[]
def probe(*args,**kw):
 opt=kw['transformer_options']
 if args[0].peek().shape[2]!=71108:return orig(*args,**kw)
 i=opt['block_index']
 if i==0 and results:
  pathlib.Path('../r5/distribution.json').write_text(json.dumps(results,indent=2))
  raise RuntimeError('R5 first native step measured')
 a,b,_=opt['minimax_h3_layout'].segments[-2]
 q,k,v=(t.peek() for t in args[:3])
 query=q[:,:,b::64,:]
 def lse(key,value):
  return torch.ops.aten._scaled_dot_product_flash_attention.default(query,key,value,0.,False,False)[1]
 g=(lse(k[:,:,a:b,:],v[:,:,a:b,:])-lse(k,v)).exp().float()
 stats=torch.quantile(g,torch.tensor([.05,.5,.9,.99],device=g.device))
 results.append(dict(layer=i,count=g.numel(),mean=g.mean().item(),p05=stats[0].item(),p50=stats[1].item(),p90=stats[2].item(),p99=stats[3].item(),max=g.max().item()))
 print('GATE',results[-1],flush=True)
 return orig(*args,**kw)
m.optimized_attention=probe
NODE_CLASS_MAPPINGS={'R5Measure':type('Dummy',(),{'INPUT_TYPES':classmethod(lambda cls:{'required':{}}),'RETURN_TYPES':(),'FUNCTION':'noop','CATEGORY':'test'})}
