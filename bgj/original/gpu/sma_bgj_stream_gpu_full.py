#!/usr/bin/env python3
# BGJ-3 sieve – GPU (128-dim lightweight)

from __future__ import annotations
import math, argparse, random, time, logging, os
from collections import defaultdict
import numpy as np, torch
from torch.utils.cpp_extension import load
from fpylll import IntegerMatrix, LLL

# ─── logging ──────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-4s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("BGJ")

# ─── hyper-params (light) ─────────────
ALPHA     = (0.200, 0.210, 0.280)
B_TIER    = (32, 8, 2)
K_CENTER  = 32
L_SIZE    = 16384           # Initial list size
PAIR_CAP  = 1_000_000
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
USER_BASIS_TXT = "/kaggle/input/svpchallenge/svpchallengedim128seed0.txt"

# ─── compile CUDA (auto arch) ─────────
if DEVICE == "cuda":
    prop = torch.cuda.get_device_properties(0)
    arch = f"{prop.major}.{prop.minor}"
    archN= arch.replace(".","")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    cflags = ["-O3","--use_fast_math",
              f"-gencode=arch=compute_{archN},code=sm_{archN}"]
else:
    cflags = []

def load_kernel():
    mod = load("bgj_kernel", ["bgj_kernel.cu"],
               extra_cuda_cflags=cflags, verbose=True)
    log.info("CUDA kernel loaded ✓"); return mod.launch
PAIR_KERNEL = load_kernel()

# ─── load basis ───────────────────────
def get_basis(dim:int):
    print("⇢ LLL preprocessing …", flush=True)
    M=IntegerMatrix.from_file(USER_BASIS_TXT)
    LLL.reduction(M, delta=0.99)
    B=np.array([[M[i,j] for j in range(dim)] for i in range(dim)], float)
    sign, logdet = np.linalg.slogdet(B)
    gh = math.sqrt(dim/(2*math.pi*math.e))*math.exp(logdet/dim)
    print("⇠ LLL done", flush=True)
    return B, logdet, gh

# ─── utilities ────────────────────────
class DualHashPair:
    def __init__(self,n,bits=32):
        rng=np.random.default_rng(0xBEEF)
        self.R1=rng.standard_normal((bits,n))
        self.R2=rng.standard_normal((bits,n))
        self.tab:set[int]=set()
    def _sig(self,v,R): return sum((int(b)<<i) for i,b in enumerate(R@v>0))
    def seen(self,a,b):
        k=((self._sig(a,self.R1)^self._sig(b,self.R1))<<32)|\
           (self._sig(a,self.R2)^self._sig(b,self.R2))
        if k in self.tab: return True
        self.tab.add(k); return False

def quant_int8(M:np.ndarray):
    s=127.0/max(1e-9,np.abs(M).max())
    Q=np.round(M*s).astype(np.int8)
    return Q, np.linalg.norm(Q.astype(np.float32),axis=1)

# ─── solver ───────────────────────────
class Solver:
    def __init__(self,B):
        self.B=B; self.n=B.shape[0]
        self.coeff=[]; self.data=[]
        self.Q=np.linalg.qr(B.T)[0]
        self.hash=DualHashPair(self.n)
        self.L=L_SIZE
        self.gpu_calls=0

    def _add(self,c): self.coeff.append(c.copy()); self.data.append((c@self.B).astype(np.float32))

    def init_list(self):
        rng=np.random.default_rng(0)
        for i in range(self.n):
            e=np.zeros(self.n,np.int32); e[i]=1; self._add(e); self._add(-e)
        while len(self.coeff)<self.L:
            c=rng.integers(-12,13,size=self.n,dtype=np.int32)
            if c.any(): self._add(c)
        idx=np.argsort([np.linalg.norm(v) for v in self.data])
        self.coeff=[self.coeff[i] for i in idx]
        self.data =[self.data [i] for i in idx]
        self.short=np.linalg.norm(self.data[0])
        log.info("λ0 = %.3f | list=%d", self.short, len(self.coeff))
        print("⇢ init_list done", flush=True)

    # GPU pair
    def _pair_gpu(self, coeff_np, data_np, alpha):
        m,k=data_np.shape
        Q,norms=quant_int8(data_np)
        A=torch.from_numpy(Q).to(DEVICE)
        norms_t=torch.from_numpy(norms).to(device=DEVICE,dtype=torch.float32)

        out=torch.empty(PAIR_CAP*2,dtype=torch.int32,device=DEVICE)
        ctr=torch.zeros(1,dtype=torch.int32,device=DEVICE)

        self.gpu_calls+=1
        print(f"GPU call {self.gpu_calls} | m={m}", flush=True)   
        PAIR_KERNEL(A.data_ptr(),norms_t.data_ptr(),
                    m,k,float(alpha),out.data_ptr(),ctr.data_ptr())
        torch.cuda.synchronize()
        print("GPU done", flush=True)                             
        
        pair_cnt=min(ctr.item(), PAIR_CAP)
        pairs=out[:pair_cnt*2].cpu().numpy().reshape(pair_cnt,2)

        new=[]
        for i,j in pairs:
            if i>=j or self.hash.seen(coeff_np[i],coeff_np[j]): continue
            diff=coeff_np[i]-coeff_np[j]
            if diff.any(): new.append(diff.astype(np.int32))
        return new

    # recursive sieve
    def _sieve(self,tier,idxs):
        if tier==3: return []
        out=[]
        for b in range(1, B_TIER[tier]+1):
            centres=random.sample(idxs,min(K_CENTER,len(idxs)))
            C=np.stack([self.data[i] for i in centres])
            C/=np.linalg.norm(C,axis=1,keepdims=True)

            buckets=defaultdict(list)
            for i in idxs:
                dots=np.abs(C@self.data[i])
                for c,v in enumerate(dots):
                    if v>ALPHA[tier]*np.linalg.norm(self.data[i]):
                        buckets[c].append(i)

            for ids in buckets.values():
                out.extend(self._sieve(tier+1,ids))
                if len(ids)<2: continue
                coeff_np=np.stack([self.coeff[i] for i in ids])
                data_np =np.stack([self.data [i] for i in ids])
                out.extend(self._pair_gpu(coeff_np,data_np,ALPHA[tier]))

            if tier==0:
                print(f"tier0 bucket {b}/{B_TIER[0]} done", flush=True)
        return out

    def iterate(self):
        new=0
        for d in self._sieve(0,list(range(len(self.coeff)))):
            v=d@self.B
            if np.linalg.norm(v)<self.short:
                self._add(d); new+=1
        idx=np.argsort([np.linalg.norm(v) for v in self.data])[:self.L]
        self.coeff=[self.coeff[i] for i in idx]
        self.data =[self.data [i] for i in idx]
        self.short=np.linalg.norm(self.data[0])
        return new

    def solve(self,max_iter=20,min_iter=5):
        self.init_list()
        print("⇢ start iterations", flush=True)
        t0=time.time(); it=0; stall=0
        while True:
            it+=1; new=self.iterate()
            log.info("iter %2d | λ=%.4f | +%d",it,self.short,new)
            stall=stall+1 if new==0 else 0
            if it>=max_iter or (it>=min_iter and stall>=3): break
        return self.short,time.time()-t0,it

# ─── CLI ───────────────────────────────
def main():
    p=argparse.ArgumentParser(); p.add_argument("--dim",type=int,default=128)
    args=p.parse_args()
    B,logdet,gh=get_basis(args.dim)
    lam,t,it=Solver(B).solve()
    det_root=math.exp(logdet/args.dim)
    print("\n=== SUMMARY ===")
    print(f"λ = {lam:.4f}")
    print(f"λ/GH   = {lam/gh:.4f}")
    print(f"Hermite= {lam/det_root:.4f}")
    print(f"Time   = {t/60:.1f} min ({it} iter)")

if __name__=="__main__":
    main()
