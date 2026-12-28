import pathlib,sys,subprocess,torch
base=pathlib.Path(__file__).resolve().parent
src=pathlib.Path(sys.argv[1]).resolve()/'csrc'
fa=src/'flash_attn/src'
s=(fa/'flash_fwd_kernel.h').read_text()
s=s.replace('gLSE(row) = lse(mi);','/* inference: no LSE store */').replace('gLSE(row) = INFINITY;','/* no LSE */')
bias="""
        if (uint32_t(n_block - params.lo) < params.count) {
            #pragma unroll
            for(int nj=0;nj<size<2>(acc_s);++nj){
                #pragma unroll
                for(int mi=0;mi<size<1>(acc_s);++mi){
                    #pragma unroll
                    for(int z=0;z<4;++z){
                        int qi=m_block*kBlockM+(tidx/32)*16+(tidx%32)/4+mi*kNWarps*16+(z/2)*8;
                        int kj=n_block*kBlockN+nj*8+(tidx%4)*2+(z%2);
                        if(qi>=params.audio_end && kj>=params.audio_begin && kj<params.audio_end)
                            acc_s(z,mi,nj)+=params.bias;
                    }
                }
            }
        }
"""
# Also handle an audio/video boundary in the last, masked key tile.
pos=s.index('        mask.template apply_mask')
s=s[:pos]+bias+s[pos:]
start=s.index('    for (; n_block >= n_block_min; --n_block)')
end=s.index('    // Epilogue',start)
fast=s[start:end].replace('n_block >= n_block_min','n_block >= params.hi').replace('if (n_block > n_block_min)', 'if (true)')
pos=s.index('        mask.template apply_mask</*Causal_mask=*/false>')
s=s[:start]+fast+s[start:pos]+bias+s[pos:]
(base/'patched.cuh').write_text(s)
inc=pathlib.Path(torch.__file__).parent/'include'
cmd=['/usr/local/cuda/bin/nvcc','-O3','-std=c++17','--use_fast_math','--expt-relaxed-constexpr','--expt-extended-lambda','-Xcompiler=-fPIC','-Xptxas=-v','-arch=sm_120','--shared','-I'+str(fa),'-I'+str(src/'cutlass/include'),'-I'+str(inc),'-I'+str(inc/'torch/csrc/api/include'),'kernel.cu','-o','audio.so']
subprocess.run(cmd,cwd=base,check=True)
