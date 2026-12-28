import ctypes as C, math, pathlib,torch,functools
@functools.lru_cache(None)
def load(device):
 lib=C.CDLL(str(pathlib.Path(__file__).with_name('audio.so')))
 lib.run.argtypes=[C.c_void_p]*4+[C.c_int]*5+[C.c_float,C.c_float,C.c_void_p]
 if lib.setup():raise RuntimeError('H3 kernel shared memory setup failed')
 return lib

def fused(q,k,v,a,b,beta,target):
 batch,h,n,d=q.shape
 if not (batch==1 and d==128 and 0<=a<b<n and 0<=beta<=1 and 0<=target<=1 and b<=((n-1)//64)*64 and q.is_cuda and q.dtype==torch.bfloat16 and all(t.shape==q.shape and t.device==q.device and t.dtype==q.dtype and t.stride()[1:]==q.stride()[1:] and t.data_ptr()%16==0 for t in (q,k,v)) and q.stride(1)==128 and q.stride(3)==1 and q.stride(2)%8==0 and 0<q.stride(2)*n<2**31):
  raise ValueError('unsupported h3 shape or stride')
 with torch.cuda.device(q.device):
  lib=load(q.device)
  out=torch.empty((1,n,h*d),device=q.device,dtype=q.dtype)
  err=lib.run(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),n,h,q.stride(2),a,b,beta,target,torch.cuda.current_stream().cuda_stream)
  if err:raise RuntimeError(f'CUDA launch error {err}')
  return out
