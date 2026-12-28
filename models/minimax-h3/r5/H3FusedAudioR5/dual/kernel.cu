#include "flash.h"
#include "patched.cuh"
using namespace FLASH_NAMESPACE;
using T=Flash_fwd_kernel_traits<128,128,64,8,false,false,cutlass::bfloat16_t>;
struct Params:Flash_fwd_params {int lo,hi;unsigned count;int audio_begin,audio_end;float beta,target;};
__global__ void h3dual(__grid_constant__ const Params params){
 compute_attn_1rowblock<T,false,false,false,false,false,true,false,false>(params,0,blockIdx.z,blockIdx.x);
}
extern "C" int setup(){
 return cudaFuncSetAttribute(h3dual,cudaFuncAttributeMaxDynamicSharedMemorySize,T::kSmemSize);
}
extern "C" int run(void*q,void*k,void*v,void*out,int n,int h,int r,int a,int b,float beta,float target,cudaStream_t stream){
 Params p{};
 p.q_ptr=q;p.k_ptr=k;p.v_ptr=v;p.o_ptr=out;
 p.q_row_stride=p.k_row_stride=p.v_row_stride=r;
 p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=128;
 p.o_row_stride=128*h;p.b=1;p.h=p.h_k=h;p.h_h_k_ratio=1;
 p.d=p.d_rounded=128;p.seqlen_q=p.seqlen_k=n;
 p.seqlen_q_rounded=p.seqlen_k_rounded=(n+127)/128*128;
 p.scale_softmax=1.f/sqrtf(128.f);p.scale_softmax_log2=p.scale_softmax*1.4426950408889634;
 p.rp_dropout=1.f;p.p_dropout=1.f;p.window_size_left=p.window_size_right=-1;
 p.lo=a/T::kBlockN;p.hi=(b+T::kBlockN-1)/T::kBlockN;p.count=p.hi-p.lo;p.audio_begin=a;p.audio_end=b;p.beta=beta;p.target=target;
 h3dual<<<dim3((n+127)/128,1,h),256,T::kSmemSize,stream>>>(p);
 return cudaGetLastError();
}
