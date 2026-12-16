// BGJ INT8 pair-filter kernel
#include <cuda_fp16.h>
#include <stdint.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#ifndef TILE
#define TILE 16
#endif

__device__ __forceinline__ int dp4a_acc(int a,int b,int acc){
#if __CUDA_ARCH__ >= 610
    return __dp4a(a,b,acc);
#else
    int8_t* aa=reinterpret_cast<int8_t*>(&a);
    int8_t* bb=reinterpret_cast<int8_t*>(&b);
    #pragma unroll
    for(int i=0;i<4;++i) acc+=int(aa[i])*int(bb[i]);
    return acc;
#endif
}

extern "C" __global__
void pair_filter_kernel(const int8_t* __restrict__ A,const int8_t* __restrict__ B,
                        const float* __restrict__ nA,const float* __restrict__ nB,
                        int m,int n,int k,float alpha,
                        int2* __restrict__ out,int* __restrict__ ctr){
    int row=blockIdx.y*TILE+threadIdx.y;
    int col=blockIdx.x*TILE+threadIdx.x;
    if(row>=m||col>=n||row>=col) return;
    extern __shared__ int8_t sm[]; int8_t* As=sm; int8_t* Bs=sm+TILE*k;
    int acc=0;
    for(int t=0;t<k;t+=4){
        if(threadIdx.x==0) *(int*)(As+threadIdx.y*k+t)=*(const int*)(A+row*k+t);
        if(threadIdx.y==0) *(int*)(Bs+threadIdx.x*k+t)=*(const int*)(B+col*k+t);
        __syncthreads();
        acc=dp4a_acc(*(int*)(As+threadIdx.y*k+t),*(int*)(Bs+threadIdx.x*k+t),acc);
        __syncthreads();}
    if(fabsf(float(acc))>alpha*nA[row]*nB[col]){
        int id=atomicAdd(ctr,1); out[id]=make_int2(row,col);}
}

void launch_pair_kernel(uintptr_t Ap,uintptr_t np,int m,int k,float alpha,
                        uintptr_t op,uintptr_t cp){
    dim3 blk(TILE,TILE),grd((m+TILE-1)/TILE,(m+TILE-1)/TILE);
    size_t shm=2ULL*TILE*k*sizeof(int8_t);
    pair_filter_kernel<<<grd,blk,shm>>>(
        reinterpret_cast<int8_t*>(Ap),reinterpret_cast<int8_t*>(Ap),
        reinterpret_cast<float*>(np),reinterpret_cast<float*>(np),
        m,m,k,alpha,
        reinterpret_cast<int2*>(op),reinterpret_cast<int*>(cp));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("launch",&launch_pair_kernel,"BGJ INT8 pair-filter kernel");
}
