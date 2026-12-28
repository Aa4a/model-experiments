"""H3 inference only. Generated video rows use two independently normalized distributions."""
import logging,math,torch
from .dual.op import fused as dual
from .bias.op import fused as bias
logger=logging.getLogger('h3.r5')

class Override:
    def __init__(self,beta,target,strict):
        self.beta,self.target,self.strict=beta,target,strict
        self.last_layout=None
        self.calls=0

    def __call__(self,func,q,k,v,heads,**kw):
        opt=kw.get('transformer_options',{})
        if 'block_index' not in opt:
            return func(q,k,v,heads,**kw)
        layout=opt.get('minimax_h3_layout')
        if layout is None or kw.get('mask') is not None or not kw.get('skip_reshape') or kw.get('skip_output_reshape') or kw.get('scale') is not None or kw.get('is_causal') or kw.get('enable_gqa'):
            if self.strict:raise ValueError('Unexpected H3 layout or SDPA options')
            return func(q,k,v,heads,**kw)
        if layout is not self.last_layout:
            seg=layout.segments
            if len(seg)<2 or seg[-2][2]!='audio' or seg[-1][2]!='video' or seg[-2][1]!=seg[-1][0] or seg[-1][1]!=q.size(2):
                if self.strict:raise ValueError('Expected terminal generated audio, video pair')
                return func(q,k,v,heads,**kw)
            self.a,self.b,_=seg[-2]
            self.last_layout=layout
        try:
            out=dual(q,k,v,self.a,self.b,self.beta,self.target)
        except (ValueError,OSError) as e:
            if self.strict:raise
            logger.warning('Fallback to V2 gamma=1: %s',e)
            return bias(q,k,v,self.a,self.b,1.)
        self.calls+=1
        if self.calls in (1,50,1000):
            logger.info('R5 dual calls=%s beta=%g gate=%g audio=[%s,%s)',self.calls,self.beta,self.target,self.a,self.b)
        return out

class H3Dual:
    CATEGORY='H3/Experimental'
    RETURN_TYPES=('MODEL',)
    FUNCTION='patch'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('MODEL',),'mode':(['dual_softmax','modality_bias'],),
          'fusion':(['adaptive','exact','fixed'],),'beta':('FLOAT',{'default':.25,'min':0.,'max':1.,'step':.05}),
          'target_gate':('FLOAT',{'default':.1,'min':0.,'max':1.,'step':.01}),
          'strict':('BOOLEAN',{'default':True})}}
    def patch(self,model,mode,fusion,beta,target_gate,strict):
        if type(model.get_model_object('diffusion_model')).__name__!='MiniMaxH3Model':raise ValueError('MiniMax H3 only')
        if torch.cuda.get_device_capability()!=(12,0):raise ValueError('SM120 build')
        if not (0<=beta<=1 and 0<=target_gate<=1):raise ValueError('Gate outside [0,1]')
        m=model.clone()
        opt=m.model_options.setdefault('transformer_options',{})
        if opt.get('optimized_attention_override') or opt.get('patches_replace',{}).get('dit'):
            raise ValueError('Remove StripeAttn and other attention patches')
        if mode=='modality_bias':
            from .bias import AudioOverride
            cb=AudioOverride(1.,strict)
        else:
            cb=Override({'exact':0.,'adaptive':beta,'fixed':1.}[fusion],target_gate,strict)
        opt['optimized_attention_override']=cb
        return (m,)

NODE_CLASS_MAPPINGS={'H3FusedAudioAttentionR5':H3Dual}
NODE_DISPLAY_NAME_MAPPINGS={'H3FusedAudioAttentionR5':'H3 Fused Audio Attention R5'}
