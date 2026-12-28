import torch
(q,k,v),s=torch.load('input.pt',weights_only=True)
with torch.profiler.profile() as p:
 y=torch.nn.functional.scaled_dot_product_attention(q,k,v)
 torch.cuda.synchronize()
for t in p.events():
 if 'flash_fwd_kernel' in t.name:print(t.name[:550])
print(y.stride())
