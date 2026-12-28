"""H3 SM120 inference node. Only generated audio keys -> generated video queries."""
import functools,logging,math,torch
from .op import fused
log=logging.getLogger('H3Audio')

@functools.lru_cache(maxsize=32)
def spans(segments,n):
 if len(segments)<2 or segments[-1][2]!='video' or segments[-2][2]!='audio':return None
 a,b,_=segments[-2]
 if not (0<=a<b<n and segments[-1][:2]==(b,n)):return None
 return a,b

class AudioOverride:
 def __init__(self,gamma,strict):
  self.gamma=gamma
  self.strict=strict
  self.seen=set()
 def __call__(self,func,q,k,v,heads,**kw):
  opt=kw.get('transformer_options',{})
  layout=opt.get('minimax_h3_layout')
  if 'block_index' not in opt: return func(q,k,v,heads,**kw)
  try:
   if layout is None or not kw.get('skip_reshape') or kw.get('skip_output_reshape') or kw.get('mask') is not None or kw.get('scale') is not None or kw.get('enable_gqa') or kw.get('is_causal'):
    raise ValueError('Unsupported layout/mask/scale')
   if torch.cuda.get_device_capability(q.device)!=(12,0):raise ValueError('SM120 required')
   p=spans(tuple(layout.segments),q.shape[2])
   if not p:raise ValueError('Expected final generated audio,video pair')
   out=fused(q,k,v,*p,self.gamma)
  except (OSError,ValueError,RuntimeError) as e:
   if self.strict:raise
   if 'fallback' not in self.seen:
    log.warning('H3 Audio fallback: %s',e);self.seen.add('fallback')
   return func(q,k,v,heads,**kw)
  if p not in self.seen:
   log.info('H3 Fused Audio Attention: gamma=%g audio=%s video_end=%d',self.gamma,p,q.shape[2]);self.seen.add(p)
  return out

class H3FusedAudioAttention:
 @classmethod
 def INPUT_TYPES(cls):
  return {'required':{'model':('MODEL',),'mode':(['modality_bias','dual_softmax'],),'audio_to_video_gamma':('FLOAT',{'default':1.5,'min':0.05,'max':4.0,'step':0.05}),'strict':('BOOLEAN',{'default':True})}}
 CATEGORY='H3/Experimental'
 RETURN_TYPES=('MODEL',)
 FUNCTION='patch'
 def patch(self,model,mode,audio_to_video_gamma,strict):
  if mode!='modality_bias':raise NotImplementedError('dual_softmax reserved for R5; no independent Softmax in R0-R4')
  if type(model.get_model_object('diffusion_model')).__name__!='MiniMaxH3Model':raise ValueError('MiniMax H3 required')
  m=model.clone()
  o=m.model_options.setdefault('transformer_options',{})
  if o.get('optimized_attention_override') or o.get('patches_replace',{}).get('dit'):raise ValueError('Remove existing attention/DiT patches, including StripeAttn')
  o['optimized_attention_override']=AudioOverride(audio_to_video_gamma,strict)
  return (m,)

NODE_CLASS_MAPPINGS={'H3FusedAudioAttention':H3FusedAudioAttention}
NODE_DISPLAY_NAME_MAPPINGS={'H3FusedAudioAttention':'H3 Fused Audio Attention'}
