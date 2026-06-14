"""Built-in CUDA<->CUDA example cases and a runner.

These back both `volta demos` (CLI) and the top-level `run_demos.py` shim.
"""
from __future__ import annotations

from .checker import check
from .simulator import LaunchConfig, ParamSpec, TensorSpec
from .toolchain import cuda_to_ptx


def _tensors(*specs):
    return [ParamSpec("tensor", TensorSpec(n, role, ne)) for n, role, ne in specs]


# --- vector add ------------------------------------------------------------
_ADD_REF = r'''extern "C" __global__ void k(const float*a,const float*b,float*y){
  int i=threadIdx.x; y[i]=a[i]+b[i]; }'''
_ADD_EQ = r'''extern "C" __global__ void k(const float*a,const float*b,float*y){
  int i=threadIdx.x; y[i]=b[i]+a[i]; }'''
_ADD_BUG = r'''extern "C" __global__ void k(const float*a,const float*b,float*y){
  int i=threadIdx.x; y[i]=a[i]-b[i]; }'''
_vadd_cfg = lambda: LaunchConfig(8, _tensors(("a", "in", 8), ("b", "in", 8), ("y", "out", 8)))

# --- reduction -------------------------------------------------------------
_RED_TREE = r'''extern "C" __global__ void k(const float*x,float*y){
  __shared__ float buf[8]; int t=threadIdx.x; buf[t]=x[t]; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(t<s) buf[t]+=buf[t+s]; __syncthreads(); }
  if(t==0) y[0]=buf[0]; }'''
_RED_NAIVE = r'''extern "C" __global__ void k(const float*x,float*y){
  int t=threadIdx.x; if(t==0){ float a=0.f; for(int i=0;i<8;i++) a+=x[i]; y[0]=a; } }'''
_RED_RACY = r'''extern "C" __global__ void k(const float*x,float*y){
  __shared__ float buf[8]; int t=threadIdx.x; buf[t]=x[t]; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(t<s) buf[t]+=buf[t+s]; }
  if(t==0) y[0]=buf[0]; }'''
_red_cfg = lambda: LaunchConfig(8, _tensors(("x", "in", 8), ("y", "out", 8)))

# --- matmul ----------------------------------------------------------------
_MM_NAIVE = r'''extern "C" __global__ void k(const float*A,const float*B,float*C){
  int t=threadIdx.x,r=t/4,c=t%4; float a=0.f;
  for(int k=0;k<4;k++) a+=A[r*4+k]*B[k*4+c]; C[r*4+c]=a; }'''
_MM_TILED = r'''extern "C" __global__ void k(const float*A,const float*B,float*C){
  __shared__ float As[16],Bs[16]; int t=threadIdx.x,r=t/4,c=t%4;
  As[t]=A[t]; Bs[t]=B[t]; __syncthreads(); float a=0.f;
  for(int k=0;k<4;k++) a+=As[r*4+k]*Bs[k*4+c]; C[t]=a; }'''
_MM_BUG = r'''extern "C" __global__ void k(const float*A,const float*B,float*C){
  int t=threadIdx.x,r=t/4,c=t%4; float a=0.f;
  for(int k=0;k<4;k++) a+=A[r*4+k]*B[c*4+k]; C[r*4+c]=a; }'''
_mm_cfg = lambda: LaunchConfig(16, _tensors(("A", "in", 16), ("B", "in", 16), ("C", "out", 16)))

# --- softmax (exp via __expf -> ex2.approx) ---------------------------------
_SM_NAIVE = r'''extern "C" __global__ void k(const float*x,float*y){
  __shared__ float buf[4]; int t=threadIdx.x; buf[t]=__expf(x[t]); __syncthreads();
  float s=0.f; for(int i=0;i<4;i++) s+=buf[i]; y[t]=buf[t]/s; }'''
_SM_SHIFT = r'''extern "C" __global__ void k(const float*x,float*y){
  __shared__ float buf[4]; int t=threadIdx.x;
  float m=x[0]; for(int i=1;i<4;i++) m=fmaxf(m,x[i]);
  buf[t]=__expf(x[t]-m); __syncthreads();
  float s=0.f; for(int i=0;i<4;i++) s+=buf[i]; y[t]=buf[t]/s; }'''
_SM_BUG = r'''extern "C" __global__ void k(const float*x,float*y){
  int t=threadIdx.x; y[t]=__expf(x[t]); }'''
_sm_cfg = lambda: LaunchConfig(4, _tensors(("x", "in", 4), ("y", "out", 4)))

# --- attention (naive vs FlashAttention online form) ------------------------
# seq_q=4 (one thread per query row), seq_k=4, d=4.
_ATTN_NAIVE = r'''extern "C" __global__ void k(const float*Q,const float*K,const float*V,float*O){
  int i=threadIdx.x; float scale=0.5f; float s[4]; float m=-1e30f;
  for(int j=0;j<4;j++){ float d=0.f; for(int e=0;e<4;e++) d+=Q[i*4+e]*K[j*4+e]; s[j]=d*scale; m=fmaxf(m,s[j]); }
  float Z=0.f; for(int j=0;j<4;j++) Z+=__expf(s[j]-m);
  for(int e=0;e<4;e++){ float o=0.f; for(int j=0;j<4;j++) o+=__expf(s[j]-m)*V[j*4+e]; O[i*4+e]=o/Z; } }'''
_ATTN_ONLINE = r'''extern "C" __global__ void k(const float*Q,const float*K,const float*V,float*O){
  int i=threadIdx.x; float scale=0.5f;
  float s0=0.f; for(int e=0;e<4;e++) s0+=Q[i*4+e]*K[e]; s0*=scale;
  float m=s0,l=1.0f; float acc[4]; for(int e=0;e<4;e++) acc[e]=V[e];
  for(int j=1;j<4;j++){ float s=0.f; for(int e=0;e<4;e++) s+=Q[i*4+e]*K[j*4+e]; s*=scale;
    float mn=fmaxf(m,s); float corr=__expf(m-mn); float p=__expf(s-mn);
    l=l*corr+p; for(int e=0;e<4;e++) acc[e]=acc[e]*corr+p*V[j*4+e]; m=mn; }
  for(int e=0;e<4;e++) O[i*4+e]=acc[e]/l; }'''
_ATTN_BUG = _ATTN_ONLINE.replace("acc[e]=acc[e]*corr+p*V[j*4+e]", "acc[e]=acc[e]+p*V[j*4+e]")
_attn_cfg = lambda: LaunchConfig(4, _tensors(
    ("Q", "in", 16), ("K", "in", 16), ("V", "in", 16), ("O", "out", 16)))


# (name, reference_src, optimized_src, config_factory, expected_equivalent)
CASES = [
    ("vadd: ref vs commuted",                 _ADD_REF,  _ADD_EQ,    _vadd_cfg, True),
    ("vadd: ref vs subtraction bug",          _ADD_REF,  _ADD_BUG,   _vadd_cfg, False),
    ("reduce: tree vs naive sequential",      _RED_TREE, _RED_NAIVE, _red_cfg,  True),
    ("reduce: tree vs missing-barrier (race)", _RED_TREE, _RED_RACY,  _red_cfg,  False),
    ("matmul: naive vs shared-tiled",         _MM_NAIVE, _MM_TILED,  _mm_cfg,   True),
    ("matmul: naive vs transposed-B bug",     _MM_NAIVE, _MM_BUG,    _mm_cfg,   False),
    ("softmax: naive vs max-shifted (stable)", _SM_NAIVE, _SM_SHIFT, _sm_cfg,   True),
    ("softmax: naive vs unnormalized bug",    _SM_NAIVE, _SM_BUG,    _sm_cfg,   False),
    ("attention: naive vs FlashAttention online", _ATTN_NAIVE, _ATTN_ONLINE, _attn_cfg, True),
    ("attention: naive vs missing-correction bug", _ATTN_NAIVE, _ATTN_BUG, _attn_cfg, False),
]


def run_demos() -> int:
    """Run every built-in case, print a summary table, return a process code."""
    print(f"{'case':<42}{'expected':<11}{'result':<16}{'ok'}")
    print("-" * 75)
    all_ok = True
    for name, ref, opt, cfg, expect_eq in CASES:
        res = check(cuda_to_ptx(ref), cuda_to_ptx(opt), cfg())
        ok = (bool(res) == expect_eq)
        all_ok &= ok
        exp = "EQUIV" if expect_eq else "NOT-EQUIV"
        got = "EQUIV" if res else "NOT-EQUIV"
        print(f"{name:<42}{exp:<11}{got:<16}{'PASS' if ok else 'FAIL'}")
    print("-" * 75)
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1
