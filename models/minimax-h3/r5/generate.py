"""Generate isolated inference-only FlashAttention SM120 specializations."""
from pathlib import Path as P
import sys,subprocess,shutil
tag=sys.argv[1]
version,M,N,W=map(int,sys.argv[2:])
d=P(tag);d.mkdir(exist_ok=True)
v2=P('../H3FusedAudio')
src=P('../fa/csrc/flash_attn/src/flash_fwd_kernel.h').read_text()
src=src.replace('gLSE(row) = lse(mi);','/* no LSE output */').replace('gLSE(row) = INFINITY;','/* no LSE output */')
start=src.index('    for (; n_block >= n_block_min; --n_block)')
end=src.index('    // Epilogue',start)
body=src[start:end]
main=src[:start]
tail=src[end:]
biaspos=body.index('        softmax.template softmax_rescale_o')
mask="""
        #pragma unroll
        for(int nj=0;nj<size<2>(acc_s);++nj){
          #pragma unroll
          for(int mi=0;mi<size<1>(acc_s);++mi){
            #pragma unroll
            for(int z=0;z<4;++z){
              int qi=m_block*kBlockM+(tidx/32)*16+(tidx%32)/4+mi*kNWarps*16+(z/2)*8;
              int kj=n_block*kBlockN+nj*8+(tidx%4)*2+(z%2);
              bool au=kj>=params.audio_begin && kj<params.audio_end;
              MASK_ACTION
            }
          }
        }
"""
jointmask=mask.replace('MASK_ACTION','if(au && qi>=params.audio_end) acc_s(z,mi,nj)=-INFINITY;')
amask=mask.replace('MASK_ACTION','if(!au) acc_s(z,mi,nj)=-INFINITY;')
mid=body
extra=''
if version==31:
 extra="""
    auto acc_a=make_fragment_like(acc_o); clear(acc_a);
    FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> sm_a;
"""
 # Interleaved dual states. QK computed once, fragment copied only inside registers.
 op="""
        if(n_block >= params.lo && n_block < params.hi){
          auto sa=make_fragment_like(acc_s);cute::copy(acc_s,sa);
"""+mask.replace('MASK_ACTION','if(!au) sa(z,mi,nj)=-INFINITY; else if(qi>=params.audio_end) acc_s(z,mi,nj)=-INFINITY;')+"""
          if(n_block==params.hi-1)sm_a.template softmax_rescale_o<true,false>(sa,acc_a,params.scale_softmax_log2);
          else sm_a.template softmax_rescale_o<false,false>(sa,acc_a,params.scale_softmax_log2);
          Tensor pa=FLASH_NAMESPACE::convert_type<Element>(sa);
          Tensor ta=make_tensor(pa.data(),FLASH_NAMESPACE::convert_layout_acc_Aregs<typename Kernel_traits::TiledMma>(pa.layout()));
          FLASH_NAMESPACE::gemm_rs(acc_a,ta,tOrVt,tOsVt,tiled_mma,smem_tiled_copy_V,smem_thr_copy_V);
        }
"""
 mid=body[:biaspos]+op+body[biaspos:]
 phase='auto la=sm_a.template normalize_softmax_lse<false>(acc_a,params.scale_softmax,1.f);'
else:
 mid=body[:biaspos]+"""        if(n_block >= params.lo && n_block < params.hi){
"""+jointmask+'        }\n'+body[biaspos:]
 if version>=33:
  # Video-only CTAs jump over whole audio tiles. Keep both edge tiles.
  mid=mid.replace('if (n_block > n_block_min) {','''int next_k=n_block-1;
        if (m_block*kBlockM>=params.audio_end && n_block==params.hi-1 && params.hi-1>params.lo) next_k=params.lo;
        if (next_k>=0) {''').replace('tKgK(_, _, _, n_block - 1)','tKgK(_, _, _, next_k)')
  mid=mid[:mid.rindex('    }')]+'        n_block=next_k+1;\n    }\n'
  fast=body.replace('n_block >= n_block_min','n_block >= params.hi').replace('if (n_block > n_block_min)', 'if (true)')
  mid=fast+mid
 # K/V range always before last K tile. Last partial tile only occurs in joint pass.
 ab=body.replace('for (; n_block >= n_block_min; --n_block)', 'for (n_block=params.hi-1; n_block>=params.lo; --n_block)').replace('if (n_block > n_block_min)', 'if (n_block > params.lo)')
 ab=ab.replace('        softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_local>(acc_s, acc_o, params.scale_softmax_log2);',amask+'''
        if(n_block==params.hi-1)softmax.template softmax_rescale_o<true,false>(acc_s,acc_o,params.scale_softmax_log2);
        else softmax.template softmax_rescale_o<false,false>(acc_s,acc_o,params.scale_softmax_log2);''')
 phase="""
      auto saved=make_fragment_like(acc_o);cute::copy(acc_o,saved);
      clear(acc_o);
      __syncthreads();
      FLASH_NAMESPACE::copy<true,Is_even_K>(gmem_tiled_copy_QKV,tKgK(_,_,_,params.hi-1),tKsK,tKVcKV,tKVpKV);
      cute::cp_async_fence();
"""+ab+"""
      auto la=softmax.template normalize_softmax_lse<false>(acc_o,params.scale_softmax,1.f);
"""
fuse="""
      auto jo=make_tensor(JO.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
      auto ao=make_tensor(AO.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
      auto res=make_tensor(acc_o.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
      #pragma unroll
      for(int r=0;r<size<0>(res);++r){
        int qi=m_block*kBlockM+(tidx/32)*16+(tidx%32)/4+(r/2)*kNWarps*16+(r%2)*8;
        float prior=1.f/(1.f+__expf(lse(r)-la(r)));
        float gate=qi<params.audio_end?0.f:((1.f-params.beta)*prior+params.beta*params.target);
        #pragma unroll
        for(int j=0;j<size<1>(res);++j)res(r,j)=(1.f-gate)*jo(r,j)+gate*ao(r,j);
      }
""".replace('JO','acc_o' if version==31 else 'saved').replace('AO','acc_a' if version==31 else 'acc_o')
cut=tail.index('    // Convert acc_o')
branch='if((m_block+1)*kBlockM>params.audio_end)' if version>=33 else ''
patched=main+extra+mid+tail[:cut]+branch+' {\n'+phase+fuse+'\n}\n'+tail[cut:]
(d/'patched.cuh').write_text(patched)
code=(v2/'kernel.cu').read_text().replace('128,128,64,8',f'128,{M},{N},{W}').replace('float bias','float beta,float target').replace('float beta,float target;','float beta,target;').replace('p.bias=bias;', 'p.beta=beta;p.target=target;').replace('h3bias','h3dual').replace('(n+127)/128,1,h',f'(n+{M-1})/{M},1,h').replace(',256,T::kSmemSize',f',{32*W},T::kSmemSize')
(d/'kernel.cu').write_text(code)
op=(v2/'op.py').read_text().replace('[C.c_float,C.c_void_p]','[C.c_float,C.c_float,C.c_void_p]').replace('a,b,gamma','a,b,beta,target').replace('math.isfinite(gamma) and gamma>0',f'0<=beta<=1 and 0<=target<=1 and b<=((n-1)//{N})*{N}').replace('math.log(gamma)*math.sqrt(128)','beta,target')
(d/'op.py').write_text(op)
build=(v2/'build.py').read_text()
(d/'compile.py').write_text(build[:build.index('s=(fa/')]+build[build.index('inc=pathlib'):])
subprocess.run([sys.executable,str(d/'compile.py'),'../fa'],check=True)
