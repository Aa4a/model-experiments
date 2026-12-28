import torch
(q,k,v),s=torch.load('input.pt',weights_only=True)
torch.nn.functional.scaled_dot_product_attention(q,k,v)
torch.cuda.synchronize()
