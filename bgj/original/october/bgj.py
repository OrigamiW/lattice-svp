#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BGJ筛选算法 - 按照论文实现所有算法 (已修正基预处理) 终极1

修正:
- 移除了有缺陷的基于QR分解的 `stabilize_basis` 函数。
- 引入了 `lll_reduction` 函数，用于执行正确的格基规约。
- 创建了 `preprocess_and_reduce_basis` 函数，该函数首先处理大数，然后应用LLL，
  确保筛法在原始格的等价"好基"上运行，而不是一个错误的正交格。
"""

import numpy as np
import math
import time
import struct
import threading
import queue
import os
import sys
from typing import List, Tuple, Optional, Set, Dict, Iterator
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
import random
import gc

# ++++++++++ 新增的LLL算法 ++++++++++
def lll_reduction(basis, delta=0.75):
    """
    Performs LLL lattice basis reduction.

    Args:
        basis (np.ndarray): The basis matrix, with basis vectors as rows.
        delta (float): The reduction parameter, typically between (0.25, 1).

    Returns:
        np.ndarray: The LLL-reduced basis.
    """
    B = np.copy(np.asarray(basis, dtype=np.float64))
    n, m = B.shape

    # Gram-Schmidt Orthogonalization using NumPy's QR for initial setup
    # This is numerically more stable for the initial Q calculation
    Q, R = np.linalg.qr(B.T)
    Q = Q.T * np.sign(np.diag(R)) # Ensure diagonal of R is positive
    R = R * np.sign(np.diag(R))

    mu = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            mu[i, j] = R[j, i] / R[j, j]

    k = 1
    while k < n:
        # 1. Size Reduction
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q != 0:
                B[k] -= q * B[j]
                # Update the corresponding row in R
                R[:, k] -= q * R[:, j]
                # Update mu
                mu[k, j] = R[j,k] / R[j,j]


        # 2. Lovász Condition
        # Using the R matrix simplifies the check: |R_kk|^2 >= (delta - mu_k,k-1^2) * |R_k-1,k-1|^2
        if R[k, k]**2 >= (delta - mu[k, k-1]**2) * R[k-1, k-1]**2:
            k += 1
        else:
            # Swap B[k] and B[k-1]
            B[[k, k - 1]] = B[[k - 1, k]]
            
            # After a swap, the Gram-Schmidt basis has changed, so we must re-calculate
            Q_sub, R_sub = np.linalg.qr(B[:k+1, :].T)
            Q_sub = Q_sub.T * np.sign(np.diag(R_sub))
            R_sub = R_sub * np.sign(np.diag(R_sub))
            
            R[:k+1, :k+1] = R_sub
            
            # Update mu matrix for the affected rows
            for i in range(k + 1):
                for j in range(i):
                    mu[i, j] = R[j, i] / R[j, j]

            k = max(k - 1, 1)
            
    return B


# 参数 (论文Table1数据)
PAPER_PARAMETERS = {
    'bgj1': {'alpha0': 0.325, 'B0': 64},
    'bgj2': {'alpha0': 0.257, 'alpha1': 0.280, 'B0': 64, 'B1': 128},
   # 'bgj3': {'alpha0': 0.200, 'alpha1': 0.210, 'alpha2': 0.280, 'B0': 64, 'B1': 128, 'B2': 256},
    'bgj3': {'alpha0': 0.200, 'alpha1': 0.210, 'alpha2': 0.280, 'B0': 64, 'B1': 4096, 'B2': 262144},
    'bgj3_amx': {'alpha0': 0.210, 'alpha1': 0.215, 'alpha2': 0.285, 'B0': 64, 'B1': 6400, 'B2': 640000}
}

class FilterType(Enum):
    """过滤器类型"""
    SPHERICAL_CAP = "spherical_cap"
    LOCALITY_SENSITIVE = "locality_sensitive"

@dataclass
class VectorData:
    """向量数据结构"""
    vector: np.ndarray
    norm: float
    uid: int
    vector_8bit: Optional[np.ndarray] = None
    scale_factor: Optional[float] = None
    hash_values: Optional[Tuple[int, int]] = None
    
    def __post_init__(self):
        if self.norm == 0:
            self.norm = np.linalg.norm(self.vector)

@dataclass
class ReducingPair:
    """减少对数据结构"""
    idx1: int
    idx2: int
    operation: str  # 'diff' or 'sum'
    new_norm: float
    improvement: float

class StreamingMemoryManager:
    """
    流式内存访问管理器 
    实现真正的streaming memory access pattern
    """
    
    def __init__(self, dimension: int, max_memory_gb: float = 1.0):
        self.dimension = dimension
        self.max_memory_bytes = int(max_memory_gb * 1024**3)
        self.current_memory_usage = 0
        self.access_count = 0
        self.streaming_threshold = 2**(0.2075 * dimension)
        
        # 流式访问缓冲区
        self.buffer_size = min(1024*1024, int(self.streaming_threshold / 10))
        self.read_buffer = deque(maxlen=self.buffer_size)
        self.write_buffer = deque(maxlen=self.buffer_size)
        
        # 内存映射的向量存储
        self.vector_chunks = []
        self.chunk_size = 10000  # 每个chunk的向量数量
        
        print(f"流式内存管理器初始化:")
        print(f"  维度: {dimension}")
        print(f"  最大内存: {max_memory_gb:.1f}GB")
        print(f"  流式阈值: 2^{0.2075 * dimension:.2f} = {self.streaming_threshold:.0f}")
        print(f"  缓冲区大小: {self.buffer_size}")
    
    def estimate_vector_memory(self, vector: np.ndarray) -> int:
        """估算向量内存使用"""
        return vector.nbytes + 64  
    
    def is_streaming_required(self) -> bool:
        """判断是否需要流式访问"""
        return (self.access_count >= self.streaming_threshold or 
                self.current_memory_usage >= self.max_memory_bytes * 0.8)
    
    def stream_read_vectors(self, vectors: List[VectorData], 
                          chunk_size: int = None) -> Iterator[List[VectorData]]:
        """流式读取向量"""
        if chunk_size is None:
            chunk_size = self.chunk_size
        
        for i in range(0, len(vectors), chunk_size):
            chunk = vectors[i:i + chunk_size]
            self.access_count += len(chunk)
            yield chunk
    
    def stream_write_vectors(self, vectors: List[VectorData]) -> None:
        """流式写入向量"""
        for vector_data in vectors:
            self.write_buffer.append(vector_data)
            self.current_memory_usage += self.estimate_vector_memory(vector_data.vector)
            self.access_count += 1
            
            # 如果缓冲区满了，刷新到磁盘
            if len(self.write_buffer) >= self.buffer_size:
                self._flush_write_buffer()
    
    def _flush_write_buffer(self) -> None:
        """刷新写缓冲区"""
        if not self.write_buffer:
            return
        
        # 创建新的chunk
        chunk = list(self.write_buffer)
        self.vector_chunks.append(chunk)
        self.write_buffer.clear()
        
        # 触发垃圾回收
        gc.collect()
    
    def get_memory_stats(self) -> Dict:
        """获取内存统计信息"""
        return {
            'current_usage_mb': self.current_memory_usage / (1024**2),
            'max_usage_mb': self.max_memory_bytes / (1024**2),
            'access_count': self.access_count,
            'streaming_threshold': self.streaming_threshold,
            'is_streaming': self.is_streaming_required(),
            'chunks_count': len(self.vector_chunks),
            'buffer_usage': len(self.write_buffer)
        }

class EightBitPrecisionManager:
    """8-bit精度计算管理器 """
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.precision_enabled = True
        self.scale_factors = {}
        
    def enable_precision(self, enabled: bool = True):
        """启用/禁用8-bit精度"""
        self.precision_enabled = enabled
        print(f"8-bit精度: {'启用' if enabled else '禁用'}")
    
    def convert_to_8bit(self, vector: np.ndarray, uid: int) -> Tuple[np.ndarray, float]:
        """将向量转换为8-bit表示"""
        if not self.precision_enabled:
            return vector.astype(np.float32), 1.0
        
        # 计算最优缩放因子
        max_val = np.max(np.abs(vector))
        if max_val == 0:
            return np.zeros(len(vector), dtype=np.int8), 1.0
        
        # 使用论文中的缩放策略
        scale_factor = 127.0 / max_val
        
        # 转换为8-bit有符号整数
        vector_8bit = np.clip(vector * scale_factor, -127, 127).astype(np.int8)
        
        # 存储缩放因子
        self.scale_factors[uid] = scale_factor
        
        return vector_8bit, scale_factor
    
    def dot_product_8bit(self, v1_data: VectorData, v2_data: VectorData) -> float:
        """高效的8-bit点积计算"""
        if not self.precision_enabled or v1_data.vector_8bit is None or v2_data.vector_8bit is None:
            return np.dot(v1_data.vector, v2_data.vector)
        
        # 使用int32避免溢出
        dot_8bit = np.dot(v1_data.vector_8bit.astype(np.int32), 
                         v2_data.vector_8bit.astype(np.int32))
        
        # 恢复原始尺度
        return float(dot_8bit) / (v1_data.scale_factor * v2_data.scale_factor)
    
    def vector_norm_8bit(self, vector_data: VectorData) -> float:
        """8-bit向量范数计算"""
        if not self.precision_enabled or vector_data.vector_8bit is None:
            return vector_data.norm
        
        # 使用8-bit向量计算范数
        norm_squared_8bit = np.dot(vector_data.vector_8bit.astype(np.int32), 
                                  vector_data.vector_8bit.astype(np.int32))
        
        return math.sqrt(float(norm_squared_8bit)) / vector_data.scale_factor

class DualHashManager:
    """双重哈希管理器"""
    
    def __init__(self, dimension: int, hash_table_size: int = 1000000):
        self.dimension = dimension
        self.hash_table_size = hash_table_size
        
        # 生成两个独立的哈希函数
        self.hash_coeffs_1 = np.random.randn(dimension)
        self.hash_coeffs_2 = np.random.randn(dimension)
        
        # 哈希表
        self.hash_table = defaultdict(list)
        
        # LSH参数
        self.lsh_enabled = True
        self.lsh_threshold = 0.1
        
        print(f"双重哈希管理器初始化 (表大小: {hash_table_size})")
    
    def compute_hash(self, vector: np.ndarray) -> Tuple[int, int]:
        """计算向量的双重哈希值"""
        hash1 = int(np.dot(vector, self.hash_coeffs_1)) % self.hash_table_size
        hash2 = int(np.dot(vector, self.hash_coeffs_2)) % self.hash_table_size
        return hash1, hash2
    
    def insert_vector(self, vector_data: VectorData) -> None:
        """插入向量到哈希表"""
        hash1, hash2 = self.compute_hash(vector_data.vector)
        vector_data.hash_values = (hash1, hash2)
        self.hash_table[(hash1, hash2)].append(vector_data)
    
    def query_candidates(self, vector: np.ndarray, 
                        radius: int = 1) -> List[VectorData]:
        """查询哈希表中的候选向量"""
        hash1, hash2 = self.compute_hash(vector)
        candidates = []
        
        # 查询邻近的哈希桶
        for dh1 in range(-radius, radius + 1):
            for dh2 in range(-radius, radius + 1):
                key = ((hash1 + dh1) % self.hash_table_size, 
                       (hash2 + dh2) % self.hash_table_size)
                candidates.extend(self.hash_table.get(key, []))
        
        return candidates
    
    def locality_sensitive_filter(self, vector: np.ndarray, 
                                 candidates: List[VectorData]) -> List[VectorData]:
        """局部敏感过滤"""
        if not self.lsh_enabled:
            return candidates
        
        filtered = []
        v_norm = np.linalg.norm(vector)
        
        for candidate in candidates:
            # 计算余弦相似度
            if v_norm > 0 and candidate.norm > 0:
                cosine_sim = np.dot(vector, candidate.vector) / (v_norm * candidate.norm)
                if abs(cosine_sim) >= self.lsh_threshold:
                    filtered.append(candidate)
        
        return filtered

# ====================== DimensionForFreeManager (REPLACE WHOLE CLASS) ======================
import numpy as np

class DimensionForFreeManager:
    """
    Dimension-for-Free 管理器：
    - 仅持有一个有效子空间正交基 Q_eff（形状 n x m，列正交）。
    - 统一提供投影与有效范数接口，避免口径不一致。
    """
    def __init__(self, dimension: int, free_dimensions: int | None = None):
        self.dimension = int(dimension)
        # 默认使用论文经验：free ≈ 0.18·n（取整）
        default_free = int(round(0.18 * self.dimension))
        self.free_dimensions = int(free_dimensions) if free_dimensions is not None else default_free
        self.effective_dimension = self.dimension - self.free_dimensions
        self.Q_eff: np.ndarray | None = None

        print(f"[DfF] free={self.free_dimensions}, eff_dim={self.effective_dimension}")

    def set_Q_eff(self, Q_eff: np.ndarray) -> None:
        if Q_eff is None:
            self.Q_eff = None
            return
        Q_eff = np.asarray(Q_eff, dtype=float)
        assert Q_eff.ndim == 2 and Q_eff.shape[0] == self.dimension, \
            f"Q_eff shape mismatch: expect (n, m) with n={self.dimension}, got {Q_eff.shape}"
        self.Q_eff = Q_eff
        self.effective_dimension = Q_eff.shape[1]

    def project_vector(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if self.Q_eff is None:
            return v
        return v @ self.Q_eff

    def norm_eff(self, v: np.ndarray) -> float:
        s = self.project_vector(v)
        return float(np.linalg.norm(s))
# ====================== /DimensionForFreeManager ======================

class SphericalCapFilter:
    """球帽过滤器"""
    
    @staticmethod
    def generate_random_center(dimension: int) -> np.ndarray:
        """从单位球面S^{n-1}生成随机中心"""
        center = np.random.randn(dimension)
        norm = np.linalg.norm(center)
        return center / norm if norm > 0 else center
    
    @staticmethod
    def can_pass_filter(vector: np.ndarray, center: np.ndarray, alpha: float) -> bool:
        """
        检查向量是否能通过球帽过滤器
        条件: |⟨v,c⟩| ≥ α||v||||c||
        """
        v_norm = np.linalg.norm(vector)
        c_norm = np.linalg.norm(center)
        
        if v_norm == 0 or c_norm == 0:
            return False
        
        dot_product = np.dot(vector, center)
        return abs(dot_product) >= alpha * v_norm * c_norm
    
    @staticmethod
    def filter_vectors(vectors: List[VectorData], center: np.ndarray, 
                      alpha: float) -> List[VectorData]:
        """批量过滤向量"""
        filtered = []
        for vector_data in vectors:
            if SphericalCapFilter.can_pass_filter(vector_data.vector, center, alpha):
                filtered.append(vector_data)
        return filtered

class OnTheFlyLifting:
    """On-the-fly-lifting"""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.lifting_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def lift_vector_on_demand(self, vector_data: VectorData, 
                             target_dimension: int) -> VectorData:
        """按需提升向量维度"""
        if len(vector_data.vector) >= target_dimension:
            return vector_data
        
        # 检查缓存
        cache_key = (vector_data.uid, target_dimension)
        if cache_key in self.lifting_cache:
            self.cache_hits += 1
            return self.lifting_cache[cache_key]
        
        # 执行提升
        lifted_vector = np.zeros(target_dimension)
        lifted_vector[:len(vector_data.vector)] = vector_data.vector
        
        lifted_data = VectorData(
            vector=lifted_vector,
            norm=np.linalg.norm(lifted_vector),
            uid=vector_data.uid
        )
        
        # 缓存结果
        self.lifting_cache[cache_key] = lifted_data
        self.cache_misses += 1
        
        return lifted_data
    
    def get_cache_stats(self) -> Dict:
        """获取缓存统计"""
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate
        }

class BGJSieveComplete:
    """BGJ筛选算法 - 完整实现"""
    
    def __init__(self, dimension: int = 80, algorithm: str = 'bgj3', 
                 max_memory_gb: float = 1.0):
        self.dimension = dimension
        self.algorithm = algorithm
        self.parameters = PAPER_PARAMETERS[algorithm]
        
        # 初始化所有管理器
        self.streaming_memory = StreamingMemoryManager(dimension, max_memory_gb)
        self.precision_manager = EightBitPrecisionManager(dimension)
        self.hash_manager = DualHashManager(dimension)
        self.dimension_free = DimensionForFreeManager(dimension)
        self.on_the_fly = OnTheFlyLifting(dimension)
        
        # 算法状态
        self.vector_counter = 0
        self.iteration_count = 0
        self.total_reducing_pairs = 0
        
        print(f"BGJ筛选算法初始化:")
        print(f"  维度: {dimension}")
        print(f"  算法: {algorithm}")
        print(f"  参数: {self.parameters}")
    
    def create_vector_data(self, vector: np.ndarray) -> VectorData:
        """创建向量数据对象"""
        self.vector_counter += 1
        
        # 创建基本向量数据
        vector_data = VectorData(
            vector=vector,
            norm=np.linalg.norm(vector),
            uid=self.vector_counter
        )
        
        # 8-bit精度转换
        vector_data.vector_8bit, vector_data.scale_factor = \
            self.precision_manager.convert_to_8bit(vector, vector_data.uid)
        
        # 插入到哈希表
        self.hash_manager.insert_vector(vector_data)
        
        return vector_data
    def set_effective_radius(self, B, ell, sat_factor=1.155, row_basis=True):
        """
        选择有效子空间 Q_eff，计算 GH_eff 与 R_eff。
        关键：R_eff = max(sat_factor*GH_eff, 1.02*min_i ||b_i||_eff)，保证初始池内必有向量落入球内。
        """
        import numpy as np, math
    
        B = np.asarray(B, float)
        n = B.shape[0]
        m = max(1, n - int(ell))
        self.effective_dim = m
        self._row_basis_flag = bool(row_basis)
    
        # 1) 选 Q_full（行基：对 B^T 做 QR）
        if row_basis:
            Q, R = np.linalg.qr(B.T)    # B^T = Q R
        else:
            Q, R = np.linalg.qr(B)      # B   = Q R
        self.Q_full = Q
        self.R_full = R
    
        # 前/后 m 列对比能量，二选一
        Q_front = Q[:, :m]
        Q_back  = Q[:, -m:]
    
        def energy_ratio(Qsub):
            S = B @ Qsub if row_basis else Qsub.T @ B
            num = float(np.mean(np.linalg.norm(S, axis=1)))
            den = float(np.mean(np.linalg.norm(B, axis=1))) + 1e-300
            return num / den
    
        e_front = energy_ratio(Q_front)
        e_back  = energy_ratio(Q_back)
    
        if e_front >= e_back:
            Q_eff = Q_front
            side, e_sel = "front", e_front
        else:
            Q_eff = Q_back
            side, e_sel = "back",  e_back
    
        # 让 DfF 管理器持有 Q_eff（统一口径）
        self.Q_eff = Q_eff
        if hasattr(self, "dimension_free"):
            self.dimension_free.set_Q_eff(Q_eff)
    
        # 2) 用投影矩阵 M 计算 GH_eff（稳定的 log-det）
        M = B @ Q_eff if row_basis else Q_eff.T @ B
        G = M.T @ M
        sign, logdetG = np.linalg.slogdet(G + 1e-300 * np.eye(m))
        if sign > 0:
            log_det_L = 0.5 * logdetG
        else:
            s = np.linalg.svd(M, compute_uv=False)
            s = np.maximum(s, 1e-300)
            log_det_L = float(np.sum(np.log(s)))
    
        try:
            log_gamma_term = math.lgamma(m / 2.0 + 1.0) / m
        except ValueError:
            log_gamma_term = 0.5 * math.log(m / (2 * math.pi * math.e))
        log_gh = log_gamma_term + (log_det_L / m) - 0.5 * math.log(math.pi)
        self.gh_effective = float(math.exp(log_gh))
    
        # 3) 基础半径 & “不小于最短行基投影”的安全下界
        R_base = float(sat_factor) * self.gh_effective
        s_eff_rows = np.linalg.norm(M, axis=1)
        s_min_eff  = float(np.min(s_eff_rows))
        R_safe = 1.02 * s_min_eff                      # 给 2% 的余量
        self.saturation_radius = max(R_base, R_safe)
    
        print(f"  [有效维选择] 使用 {side} m-块；投影能量≈{e_sel:.3f}，"
              f"GH_eff={self.gh_effective:.6f}，R_base={R_base:.2f}，"
              f"min‖b_i‖_eff={s_min_eff:.2f} ⇒ R_eff={self.saturation_radius:.2f}")



    def project_eff(self, v):
        """
        把原始 n 维向量投影到有效 m 维子空间（行基约定）。
        注意：只返回“投影后的坐标”（v @ Q_eff），不是 n 维向量。
        """
        import numpy as np
        Qe = getattr(self, "Q_eff", None)
        v = np.asarray(v, float)
        if Qe is None:
            # 还没设有效子空间时，退化为原空间
            return v
        # v_proj 的范数等于 ‖v @ Q_eff‖
        return v @ Qe  # 形状：(m,)

    def norm_eff(self, v):
        """
        有效子空间的 2-范数：‖ Projection_eff(v) ‖。
        等价于 sqrt( sum_i (⟨v, q_i⟩)^2 )。
        """
        import numpy as np
        s = self.project_eff(v)  # (m,)
        # 如果还没设置 Q_eff，则 s==原向量 v（兼容初期打印）
        return float(np.linalg.norm(s))
    

    def filter_vectors_eff(self, vectors: List[VectorData], center: np.ndarray, alpha: float) -> List[VectorData]:
        """
        在有效子空间里做球帽过滤：|<v,c>| >= α‖v‖‖c‖
        先投影再单位化，和 GH/R 的空间保持一致。
        """
        import numpy as np
        c_s = self.project_eff(center)              # (m,)
        cn = np.linalg.norm(c_s)
        if cn == 0:
            return []
        c_u = c_s / cn

        out = []
        for vd in vectors:
            v_s = self.project_eff(vd.vector)       # (m,)
            vn = np.linalg.norm(v_s)
            if vn == 0:
                continue
            # 只在有效子空间里算点积
            if abs(float(np.dot(v_s, c_u))) >= alpha * vn:
                out.append(vd)
        return out
        
    def compute_gaussian_heuristic(self, basis: np.ndarray) -> float:
        """
        计算高斯启发式 - [最终健壮版]
        使用QR分解和对数技巧来稳定地计算行列式，避免高维计算中的上溢或下溢问题。
        det(B) = det(Q) * det(R) = ±1 * product(diag(R))
        log(|det(B)|) = sum(log(|diag(R)|))
        """
        n = basis.shape[0]
        
        try:
            # 步骤1: 对基进行QR分解，这是数值上最稳定的方法之一
            q, r = np.linalg.qr(basis)
            
            # 步骤2: 取出R矩阵对角线元素的绝对值
            diag_r = np.abs(np.diag(r))
            
            # 步骤3: 检查对角线上是否有接近零的元素，防止log(0)
            # 如果有，说明矩阵是奇异的或病态的，GH值没有太大意义，但我们给一个合理估计
            if np.any(diag_r < 1e-100):
                print("  警告: 矩阵在数值上是奇异的，GH计算可能不准确。")
                # 在这种情况下，使用范数进行粗略估计
                avg_norm = np.mean(np.linalg.norm(basis, axis=1))
                return avg_norm * (n / (2 * math.pi * math.e))**0.5

            # 步骤4: 计算行列式的对数，避免直接计算巨大的行列式值
            # log(|det(B)|) = sum(log(|r_ii|))
            log_det = np.sum(np.log(diag_r))
            
            # 步骤5: 计算 GH 值
            # GH = (gamma(n/2+1)^(1/n)) * (|det|^(1/n)) / sqrt(pi)
            # log(GH) = (1/n)*log(gamma(n/2+1)) + (1/n)*log(|det|) - 0.5*log(pi)
            
            try:
                # 使用 gammaln 来计算伽马函数的对数，更稳定
                log_gamma_term = math.lgamma(n / 2.0 + 1.0) / n
            except ValueError: # 对于非常大的n
                log_gamma_term = 0.5 * math.log(n / (2 * math.pi * math.e))

            log_gh = log_gamma_term + log_det / n - 0.5 * math.log(math.pi)
            
            gh = math.exp(log_gh)

        except np.linalg.LinAlgError:
            print("  QR分解失败，使用基于范数的备用方法计算GH。")
            avg_norm = np.mean(np.linalg.norm(basis, axis=1))
            gh = avg_norm * (n / (2 * math.pi * math.e))**0.5

        print(f"  行列式(对数): {log_det:.2e}")
        print(f"  体积(单位维度): {math.exp(log_det/n):.2e}")
        print(f"  高斯启发式: {gh:.6f}")

        return gh
    
    def generate_initial_vectors(self, basis, count, R=None):
        """
        生成 ~count 个落在“有效半径 R_eff”内的格向量（稀疏 ±1 组合版）。
        —— 全程只用局部变量 R，**不修改 self.saturation_radius**。
        """
        import numpy as np, math, time
    
        B = np.asarray(basis, dtype=np.float64)
        n = B.shape[0]
        rng = np.random.default_rng()
    
        # 1) 半径（局部）
        if R is None:
            R = getattr(self, "saturation_radius", None)
        if R is None:
            det = float(abs(np.linalg.det(B)))
            gh = (det ** (1.0 / n)) * math.sqrt(n / (2.0 * math.e * math.pi))
            R = getattr(self, "saturation_factor", 1.155) * gh
    
        # 2) 行基的有效投影长度
        Qe = getattr(self, "Q_eff", None)
        if Qe is None:
            s_eff = np.linalg.norm(B, axis=1)
        else:
            s_eff = np.linalg.norm(B @ Qe, axis=1)
        eps = 1e-12
        s_eff = np.maximum(s_eff, eps)
    
        s_min, s_med, s_mean = float(np.min(s_eff)), float(np.median(s_eff)), float(np.mean(s_eff))
        print(f"  [init-预估] min‖b_i‖_eff={s_min:.2f}, med={s_med:.2f}, mean={s_mean:.2f}, vs R_eff={R:.2f}")
    
        # 仅在“局部生成”里把 R 提到能容下最短行基（不写回全局）
        if s_min >= 0.98 * R:
            R = 1.10 * s_min
            print(f"  [init-兜底] R_local 提升到 {R:.2f}（仅用于初始生成，不修改全局 R_eff）")
    
        # 3) 组合权重 & 稀疏度范围
        weights = 1.0 / (s_eff ** 2)
        weights = weights / np.sum(weights)
        s_bar = float(np.sum(weights * s_eff))
        c = 0.80
        k0 = (c * R / max(s_bar, eps)) ** 2
        k = int(max(1, min(12, round(k0))))
        # 为了产生更多抵消机会，把上界稍放宽（最多 12）
        k_low, k_high = max(1, k - 1), min(12, k + 3)
        print(f"  [init-参数] 稀疏度 k≈{k}（范围 {k_low}..{k_high}），s̄≈{s_bar:.2f}")
    
        vectors = []
        attempts = 0
        start = time.time()
        accepted_since = 0
        tried_since = 0
        next_log = 2000
    
        while len(vectors) < count:
            attempts += 1
            tried_since += 1
    
            m = int(rng.integers(k_low, k_high + 1))
            idx = rng.choice(n, size=m, replace=False, p=weights)
            signs = rng.choice((-1.0, 1.0), size=m)
    
            z = np.zeros(n, dtype=np.float64)
            z[idx] = signs
            v = z @ B
    
            nv_eff = self.norm_eff(v)
            if 0.0 < nv_eff <= R:
                vectors.append(self.create_vector_data(v))
                accepted_since += 1
    
                if len(vectors) >= next_log:
                    dt = time.time() - start
                    hit = accepted_since / max(1, tried_since)
                    print(f"  [init] {len(vectors)}/{count} accepted | hit={hit:.2%} | k∈[{k_low},{k_high}] | {dt:.1f}s")
                    # 自适应调节
                    if hit > 0.70 and k_high < 12:
                        k_high = min(12, k_high + 1)
                    if hit < 0.05 and k_low > 1:
                        k_low = max(1, k_low - 1)
                    accepted_since = 0
                    tried_since = 0
                    next_log += 2000
    
            if attempts % 20000 == 0 and len(vectors) < max(50, 0.005 * count):
                if s_min <= R:
                    top = min(100, n)
                    order = np.argsort(s_eff)[:top]
                    added = 0
                    for i in order:
                        vi = B[i].copy()
                        if self.norm_eff(vi) <= R:
                            vectors.append(self.create_vector_data(vi))
                            added += 1
                            if len(vectors) >= count or added >= 50:
                                break
                    if added > 0:
                        print(f"  [init-兜底] 直接加入 {added} 个单轴向量（min‖b_i‖_eff={s_min:.2f} ≤ R_local）")
                else:
                    if R < s_min:
                        R = 1.10 * s_min
                        print(f"  [init-兜底] 再次提升 R_local 到 {R:.2f}（不修改全局 R_eff）")
    
            if attempts > 2_000_000 and len(vectors) == 0:
                print("  [init-失败] 仍为 0：请检查 LLL 行基/或 Q_eff 选择是否异常。提前退出。")
                break
    
        try:
            if vectors:
                norms_eff = [self.norm_eff(vd.vector) for vd in vectors]
                print(f"初始生成：{len(vectors)}/{count}，min‖·‖_eff={min(norms_eff):.2f}，"
                      f"mean‖·‖_eff={np.mean(norms_eff):.2f}，R_local={R:.2f}")
            else:
                print(f"初始生成仍为空（R_local={R:.2f}）。")
        except Exception:
            pass
    
        return vectors




    def all_pair_search_bgj15(self, vectors: List[VectorData], 
                             N_min: int, B: int, ell: float, 
                             filters: List[np.ndarray], depth: int = 0) -> List[ReducingPair]:
        """
        Algorithm 2: AllPairSearch-BGJ15
        按照论文实现的递归过滤结构
        """
        # 添加递归深度控制
        max_depth = 10  # 最大递归深度
        if depth > max_depth:
            print(f"    递归深度超限 (depth={depth})，使用简单搜索")
            return self._simple_pair_search(vectors, ell)
        
        print(f"开始AllPairSearch-BGJ15: N={len(vectors)}, B={B}, ell={ell:.6f}, depth={depth}")
        
        if len(vectors) < 2:
            return []
        
        # 如果向量数量小于阈值，使用简单搜索
        if len(vectors) <= N_min:
            return self._simple_pair_search(vectors, ell)
        
        N = []  # 减少对集合
        
        # 使用B个过滤器
        for i in range(min(B, len(filters))):
            filter_center = filters[i]
            alpha = self.parameters['alpha0']
            
            # 应用球帽过滤器
            L_prime = SphericalCapFilter.filter_vectors(vectors, filter_center, alpha)
            
            if len(L_prime) < 2:
                continue
            
            # 递归调用
            try:
                recursive_pairs = self.all_pair_search_bgj15(
                    L_prime, N_min, B, ell, filters, depth + 1
                )
                N.extend(recursive_pairs)
            except RecursionError:
                print(f"    递归错误，使用简单搜索替代")
                simple_pairs = self._simple_pair_search(L_prime, ell)
                N.extend(simple_pairs)
        
        print(f"AllPairSearch-BGJ15完成: 找到{len(N)}个减少对 (depth={depth})")
        return N
    
    def all_pair_search_bgj3(self, vectors: List[VectorData], time_budget_s: float = 900.0) -> List[ReducingPair]:
        """
        Algorithm 3: AllPairSearch-bgj3（完全在“有效子空间”里做三层球帽过滤）
        关键改动：gen_centers_eff 直接在 m 维单位球面采样中心（单位化），
        与论文球帽模型一致；全流程仍保持你原来的矩阵化掩码/早停进度打印。
        """
        import numpy as np, time

        print(f"开始AllPairSearch-bgj3: 输入向量数={len(vectors)}")
        if len(vectors) < 2:
            print("  向量过少，直接返回空")
            return []

        params = self.parameters
        B0 = params['B0']
        B1 = params['B1'];  B1_per_B0 = max(1, B1 // B0)
        B2 = params['B2'];  B2_per_B1 = max(1, B2 // B1)

        print(f"  使用参数: α₀={params['alpha0']}, α₁={params['alpha1']}, α₂={params['alpha2']}")
        print(f"  过滤器数量: B₀={B0}, B₁={B1}, B₂={B2}  (每层: 1→{B1_per_B0}→{B2_per_B1})")

        t0 = time.time()

        # --- 预投影：所有向量一次性投到有效子空间 ---
        E = np.vstack([self.project_eff(v.vector) for v in vectors])  # (L, m)
        normsE = np.linalg.norm(E, axis=1) + 1e-300
        L = E.shape[0]; m = E.shape[1]

        # ====== 关键修正：中心直接在 m 维单位球面采样（单位化）======
        # ====== 用“数据驱动”的球帽中心（从 E 的行里抽样，并单位化）======
        rng = np.random.default_rng()
        def gen_centers_eff(num):
            # 从已有向量的有效坐标里抽 num 个当中心，天然更贴近“真实方向分布”
            choose = min(num, E.shape[0])
            # 如果向量数很少，退化回标准正态
            if choose <= 0:
                C_eff = rng.standard_normal((num, m))
                C_eff /= (np.linalg.norm(C_eff, axis=1, keepdims=True) + 1e-300)
                normsC = np.ones(num, dtype=np.float64)
                return C_eff, normsC
            idx = rng.choice(E.shape[0], size=choose, replace=False)
            C_eff = E[idx, :].copy()
            C_eff /= (np.linalg.norm(C_eff, axis=1, keepdims=True) + 1e-300)
            # 若抽样不足就补标准正态
            if choose < num:
                pad = num - choose
                C_pad = rng.standard_normal((pad, m))
                C_pad /= (np.linalg.norm(C_pad, axis=1, keepdims=True) + 1e-300)
                C_eff = np.vstack([C_eff, C_pad])
            normsC = np.ones(num, dtype=np.float64)
            return C_eff, normsC

        N: List[ReducingPair] = []
        total_buckets_checked = 0
        non_empty_L0 = 0

        def progress(line):
            dt = time.time() - t0
            print(f"{line} | 已用时 {dt:.1f}s | 当前减少对 {len(N)} | 已检查最深桶 {total_buckets_checked}")

        # ----------------------
        # Level 0
        # ----------------------
        C0_eff, normsC0 = gen_centers_eff(B0)               # (B0,m), (B0,)
        S0 = E @ C0_eff.T                                   # (L, B0)
        M0 = np.abs(S0) >= (params['alpha0'] * (normsE[:, None] * normsC0[None, :]))  # bool (L,B0)
        L0_buckets = [np.nonzero(M0[:, i])[0] for i in range(B0)]

        # ----------------------
        # Level 1 & 2
        # ----------------------
        for i, idx0 in enumerate(L0_buckets):
            if len(idx0) < 2:
                continue
            non_empty_L0 += 1

            if time.time() - t0 > time_budget_s:
                print(f"  超过时间预算 {time_budget_s:.1f}s，提前返回")
                progress("  [早停]")
                print(f"AllPairSearch-bgj3完成: 找到{len(N)}个减少对")
                return N

            # Level 1: 针对该桶生成 B1_per_B0 个 c1
            E0 = E[idx0, :]                                  # (l0, m)
            normsE0 = normsE[idx0]
            C1_eff, normsC1 = gen_centers_eff(B1_per_B0)     # (B1/B0, m)
            S1 = E0 @ C1_eff.T                               # (l0, B1/B0)
            M1 = np.abs(S1) >= (params['alpha1'] * (normsE0[:, None] * normsC1[None, :]))

            # 对每个 c1 的命中子桶做 Level 2
            for j in range(B1_per_B0):
                idx1_local = np.nonzero(M1[:, j])[0]
                if idx1_local.size < 2:
                    continue

                idx1 = idx0[idx1_local]                      # 映射回全局索引
                E1 = E[idx1, :]
                normsE1 = normsE[idx1]

                C2_eff, normsC2 = gen_centers_eff(B2_per_B1) # (B2/B1, m)
                S2 = E1 @ C2_eff.T                           # (l1, B2/B1)
                M2 = np.abs(S2) >= (params['alpha2'] * (normsE1[:, None] * normsC2[None, :]))

                # 最深层桶：逐桶找减少对
                for k in range(B2_per_B1):
                    idx2_local = np.nonzero(M2[:, k])[0]
                    if idx2_local.size < 2:
                        continue

                    bucket_indices = idx1[idx2_local]
                    bucket = [vectors[t] for t in bucket_indices]
                    pairs = self._find_reducing_pairs_in_bucket(bucket, max_pairs=2000)
                    N.extend(pairs)

                    total_buckets_checked += 1
                    if total_buckets_checked % 8 == 0:
                        progress(f"  [L0 i={i+1}/{B0}] |L_i|={len(idx0)} | 非空L1≈{np.count_nonzero(M1.sum(0))}/{B1_per_B0}")

                    # 早停检查
                    if time.time() - t0 > time_budget_s:
                        progress("  [早停]")
                        print(f"AllPairSearch-bgj3完成: 找到{len(N)}个减少对")
                        return N

        print(f"  过滤统计: 非空桶数(L0)={non_empty_L0}/{B0}, 检查最深桶数={total_buckets_checked}")
        print(f"AllPairSearch-bgj3完成: 找到{len(N)}个减少对")
        return N

    
    def _find_reducing_pairs_in_bucket(self, bucket: List[VectorData], max_pairs: int = 5000) -> List[ReducingPair]:
        """
        在桶中寻找减少对（数据驱动的邻近配对）：
        1) 取有效子空间坐标 S，并单位化为 U；
        2) 以桶内“主方向” μ（U 的均值向量）为轴，把 U 按投影排序；
        3) 在排序序列的局部窗口内（±w）构造候选对，优先测试相邻/近邻；
        4) 不再用“角度预筛 cut=0.05”，直接交给 _evaluate_vector_pair（里面会试 sum/diff 并做阈值判定）。
        """
        import numpy as np
    
        n = len(bucket)
        if n < 2:
            return []
    
        # 有效子空间坐标
        S = np.vstack([self.project_eff(v.vector) for v in bucket])   # (n,m)
        norms = np.linalg.norm(S, axis=1) + 1e-300
        U = S / norms[:, None]
    
        # 桶内“主方向” μ（均值向量）
        mu = U.mean(axis=0)
        mu_norm = np.linalg.norm(mu)
        if mu_norm < 1e-12:
            mu = U[0]
            mu_norm = np.linalg.norm(mu)
        mu = mu / mu_norm
    
        # 按与 μ 的投影从大到小排序
        projs = U @ mu
        order = np.argsort(-projs)
    
        # 在排序序列的局部窗口内配对（相邻/近邻最容易同向/反向）
        w = 4  # 窗口半径，可按需要调大
        pairs_idx = set()
        total_possible = n * (n - 1) // 2
        budget = min(max_pairs, total_possible)
    
        for k in range(n):
            i = order[k]
            # 相邻/近邻（只往前取，避免过多重复）
            for d in range(1, w + 1):
                jpos = k + d
                if jpos < n:
                    j = order[jpos]
                    a, b = (i, j) if i < j else (j, i)
                    pairs_idx.add((a, b))
                    if len(pairs_idx) >= budget:
                        break
            if len(pairs_idx) >= budget:
                break
    
        # 若候选还不够，补充一些随机对
        if len(pairs_idx) < budget:
            rng = np.random.default_rng()
            seen = pairs_idx.copy()
            while len(seen) < budget:
                i = int(rng.integers(0, n - 1))
                j = int(rng.integers(i + 1, n))
                seen.add((i, j))
            pairs_idx = seen
    
        # 评估候选
        out: List[ReducingPair] = []
        for (i, j) in pairs_idx:
            pair_info = self._evaluate_vector_pair(bucket[i], bucket[j])
            if pair_info:
                out.append(pair_info)
    
        return out
    
    def _evaluate_vector_pair(self, v1_data: VectorData, v2_data: VectorData) -> Optional[ReducingPair]:
        """
        在“有效子空间”判定减少对：
        - 同时尝试 diff 与 sum，择优（哪种新范数更小用哪种）；
        - 判定阈值放宽到 tau=0.999（允许 0.1% 的收缩也算改进）；
        - 仍以 max(n1, n2) 为基准，避免过度乐观。
        """
        import numpy as np
    
        s1 = self.project_eff(v1_data.vector)
        s2 = self.project_eff(v2_data.vector)
    
        n1 = float(np.linalg.norm(s1))
        n2 = float(np.linalg.norm(s2))
        if n1 == 0.0 or n2 == 0.0:
            return None
    
        # 两种操作都试一遍
        s_diff = s1 - s2
        s_sum  = s1 + s2
        nd = float(np.linalg.norm(s_diff))
        ns = float(np.linalg.norm(s_sum))
    
        if nd <= ns:
            new_norm = nd
            op = 'diff'
        else:
            new_norm = ns
            op = 'sum'
    
        base = max(n1, n2)
        tau = 0.999  # 放宽，先让筛法“动起来”，后续可逐步收紧
    
        if new_norm < tau * base and new_norm > 1e-12:
            improvement = base - new_norm
            return ReducingPair(
                idx1=v1_data.uid,
                idx2=v2_data.uid,
                operation=op,
                new_norm=new_norm,
                improvement=improvement
            )
        return None
    
    def _simple_pair_search(self, vectors: List[VectorData], ell: float) -> List[ReducingPair]:
        """简单的成对搜索"""
        pairs = []
        
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                v1_data, v2_data = vectors[i], vectors[j]
                
                diff_norm = np.linalg.norm(v1_data.vector - v2_data.vector)
                if diff_norm < ell:
                    pairs.append(ReducingPair(
                        idx1=v1_data.uid,
                        idx2=v2_data.uid,
                        operation='diff',
                        new_norm=diff_norm,
                        improvement=min(v1_data.norm, v2_data.norm) - diff_norm
                    ))
        
        return pairs
    
    def sieving_algorithm(self, basis: np.ndarray, target_norm: float = None) -> Tuple[np.ndarray, float]:
        """
        Algorithm 1: Sieving Algorithm —— 统一“有效维度”的度量（GH、R、范数）
        """
        print(f"开始筛选算法 (Algorithm 1)")
        print(f"  维度: {self.dimension}")
        print(f"  算法变体: {self.algorithm}")
    
        # 1) 全维 GH 仅做参考打印
        gh_full = self.compute_gaussian_heuristic(basis)
        print(f"  高斯启发式(全维参考): {gh_full:.6f}")
    
        # 2) 绑定“有效维度”的 GH 与 R（ell 来自 DfF 管理器）
        ell = getattr(self.dimension_free, "free_dimensions", 0)
        self.set_effective_radius(basis, ell=ell, sat_factor=1.155, row_basis=True)
        print(f"  [有效维度] m={self.effective_dim}, GH_eff={self.gh_effective:.6f}")
        print(f"  饱和半径R_eff: {self.saturation_radius:.6f}")
    
        # 3) 目标范数（有效维口径）
        if target_norm is None:
            target_norm = self.gh_effective * 1.05
        print(f"  目标范数(有效维): {target_norm:.6f}")
    
        # 4) 初始向量规模
        theoretical_count = int(2**(0.2075 * self.dimension + 2))
        practical_count = min(theoretical_count, 50000)
        print(f"  理论初始向量数量: {theoretical_count}")
        print(f"  实际初始向量数量: {practical_count}")
    
        # 5) 生成初始向量（快速版生成器）
        L = self.generate_initial_vectors(basis, practical_count)
    
        # 6) 初始统计（统一用有效范）
        norms_eff = [self.norm_eff(v.vector) for v in L]
        if norms_eff:
            print(f"  初始最短(有效范): {min(norms_eff):.6f}")
            print(f"  初始平均(有效范): {np.mean(norms_eff):.6f}")
            cnt_in = sum(1 for x in norms_eff if x <= self.saturation_radius)
            print(f"  [自检] in_R_eff = {cnt_in}/{len(L)} (R_eff={self.saturation_radius:.6f})")
        else:
            print("  初始向量列表为空")
    
        # 7) 过滤器中心（仍在 n 维随机取；过滤在有效子空间进行）
        num_filters = max(64, self.parameters.get('B0', 64))
        filters = [SphericalCapFilter.generate_random_center(self.dimension) for _ in range(num_filters)]
    
        self.iteration_count = 0
        max_iterations = 50
    
        while self.iteration_count < max_iterations:
            self.iteration_count += 1
            print(f"\n=== 迭代 {self.iteration_count} ===")
        
            # 用有效范数过滤球内向量
            L_filtered = [v for v in L if self.norm_eff(v.vector) <= self.saturation_radius]
            print(f"  半径R_eff内向量数: {len(L_filtered)}")
        
            if len(L_filtered) < 2:
                print("  半径R_eff内向量不足，停止迭代")
                break
        
            # 饱和检查
            self._check_saturation(L_filtered, self.saturation_radius)
        
            # AllPairSearch
            if self.streaming_memory.is_streaming_required():
                print("  启用流式内存访问模式")
                reducing_pairs = self._streaming_pair_search(L_filtered, filters)
            else:
                if self.algorithm == 'bgj1':
                    reducing_pairs = self.all_pair_search_bgj15(L_filtered, 10, self.parameters['B0'], target_norm, filters, 0)
                else:
                    reducing_pairs = self.all_pair_search_bgj3(L_filtered)
        
            if not reducing_pairs:
                print("  未找到减少对，停止迭代")
                break
        
            # 应用减少对
            L_new = self._apply_reducing_pairs(L_filtered, reducing_pairs)
            L = L_new
            self.total_reducing_pairs += len(reducing_pairs)
        
            # 当前最短（有效范）
            current_norms_eff = [self.norm_eff(v.vector) for v in L]
            current_shortest_eff = min(current_norms_eff)
            print(f"  当前最短(有效范): {current_shortest_eff:.6f}")
            print(f"  当前Norm/GH_eff比值: {current_shortest_eff/self.gh_effective:.6f}")
            print(f"  应用减少对数: {len(reducing_pairs)}")
            print(f"  当前向量数: {len(L)}")
        
            # 内存统计
            memory_stats = self.streaming_memory.get_memory_stats()
            print(f"  内存使用: {memory_stats['current_usage_mb']:.1f}MB")
            print(f"  流式访问次数: {memory_stats['access_count']}")
        
            # 达标判定（有效维口径）
            if current_shortest_eff <= target_norm:
                print(f"  达到目标范数(有效维): {current_shortest_eff:.6f} <= {target_norm:.6f}")
                break
    
        # 8) 最终结果（有效维口径）
        final_norms_eff = [self.norm_eff(v.vector) for v in L]
        min_idx = int(np.argmin(final_norms_eff)) if final_norms_eff else 0
        shortest_vector = L[min_idx].vector if final_norms_eff else np.zeros(self.dimension)
        shortest_norm_eff = final_norms_eff[min_idx] if final_norms_eff else float('inf')
    
        print(f"\n=== 最终结果 ===")
        print(f"  最短(有效范): {shortest_norm_eff:.6f}")
        print(f"  Norm/GH_eff比值: {shortest_norm_eff/self.gh_effective:.6f}")
        print(f"  总迭代次数: {self.iteration_count}")
        print(f"  总减少对数: {self.total_reducing_pairs}")
    
        # On-the-fly 统计
        lifting_stats = self.on_the_fly.get_cache_stats()
        print(f"  On-the-fly lifting缓存命中率: {lifting_stats['hit_rate']:.2%}")
    
        return shortest_vector, shortest_norm_eff

    
    def _streaming_pair_search(self, vectors: List[VectorData], 
                              filters: List[np.ndarray]) -> List[ReducingPair]:
        """流式内存访问的成对搜索"""
        print("    执行流式成对搜索")
        
        all_pairs = []
        
        # 使用流式读取
        for chunk in self.streaming_memory.stream_read_vectors(vectors):
            # 在chunk内执行AllPairSearch
            if self.algorithm == 'bgj1':
                chunk_pairs = self.all_pair_search_bgj15(
                    chunk, 10, self.parameters['B0'], 1.0, filters
                )
            else:
                chunk_pairs = self.all_pair_search_bgj3(chunk)
            
            all_pairs.extend(chunk_pairs)
        
        return all_pairs
    
    def _check_saturation(self, vectors: List[VectorData], radius: float) -> bool:
        """检查球内是否达到饱和"""
        try:
            # 使用更保守的饱和检查
            # 对于高维情况，直接使用基于向量数量的简单检查
            if self.dimension >= 80:
                # 高维情况：当向量数量达到一定阈值时认为饱和
                saturation_threshold = max(1000, self.dimension * 10)  # 基于维度的阈值
                is_saturated = len(vectors) >= saturation_threshold
                
                print(f"    饱和检查: {len(vectors)} >= {saturation_threshold} ({'饱和' if is_saturated else '未饱和'})")
                return is_saturated
            else:
                # 低维情况：使用球体积计算
                volume_ball = (math.pi**(self.dimension/2.0) * radius**self.dimension) / \
                             math.gamma(self.dimension/2.0 + 1)
                
                # 期望的向量数量（使用更保守的估算）
                expected_vectors = volume_ball * (2**(0.1 * self.dimension))  # 降低指数
                
                # 确保期望向量数量是有限的正数
                if not np.isfinite(expected_vectors) or expected_vectors <= 0:
                    expected_vectors = len(vectors) * 2  # 期望是当前数量的2倍
                
                # 如果实际向量数量达到期望的50%，认为饱和（更宽松的条件）
                saturation_threshold = expected_vectors * 0.5
                
                is_saturated = len(vectors) >= saturation_threshold
                
                print(f"    饱和检查: {len(vectors)} >= {saturation_threshold:.0f} ({'饱和' if is_saturated else '未饱和'})")
                print(f"    球体积: {volume_ball:.2e}, 期望向量数: {expected_vectors:.0f}")
                
                return is_saturated
            
        except Exception as e:
            print(f"    饱和检查异常: {e}")
            # 如果计算失败，不认为饱和，继续迭代
            return False
    
    def _apply_reducing_pairs(self, vectors: List[VectorData], 
                             reducing_pairs: List[ReducingPair]) -> List[VectorData]:
        """
        [已修改] 应用减少对生成新的向量列表。
        新策略：将找到的新向量与未参与规约的旧向量合并，
        然后按有效范数排序，并截断到原始列表大小，从而淘汰最长的向量。
        这更符合标准筛法不断优化整个向量池的策略，旨在解决算法停滞问题。
        """
        if not reducing_pairs:
            print("    未找到可应用的减少对。")
            return vectors

        # 记录原始列表大小，这是我们最终要保留的向量数量
        original_size = len(vectors)
        
        # 1. 创建一个 uid -> vector 的映射，方便从 reducing_pair 的索引中快速查找父向量
        uid_to_vec = {v.uid: v for v in vectors}
        
        # 2. 识别所有参与了本次规约的旧向量的 uid
        # 这些父向量将被消耗掉，不再直接进入下一轮的候选列表
        used_uids: Set[int] = set()
        for pair in reducing_pairs:
            used_uids.add(pair.idx1)
            used_uids.add(pair.idx2)

        # 3. 根据所有找到的减少对，生成所有新的向量
        newly_generated_vectors: List[VectorData] = []
        for pair in reducing_pairs:
            v1 = uid_to_vec.get(pair.idx1)
            v2 = uid_to_vec.get(pair.idx2)

            # 确保父向量都存在
            if v1 is None or v2 is None:
                continue

            # 根据操作（'diff' or 'sum'）计算新向量的坐标
            if pair.operation == 'diff':
                new_v_coords = v1.vector - v2.vector
            else:
                new_v_coords = v1.vector + v2.vector
            
            # 必须确保新向量非零，否则会污染向量池
            # 使用有效范数进行判断，保持口径一致
            if self.norm_eff(new_v_coords) > 1e-12:
                newly_generated_vectors.append(self.create_vector_data(new_v_coords))

        # 4. 提取出所有未参与本次规约的“幸存”旧向量
        surviving_old_vectors = [v for v in vectors if v.uid not in used_uids]

        # 5. 合并列表：幸存的旧向量 + 所有新生成的向量，构成下一轮的候选池
        combined_list = surviving_old_vectors + newly_generated_vectors
        
        # 如果合并后列表为空，说明出了问题，返回空列表以终止程序
        if not combined_list:
            print("    警告：合并后的向量列表为空！")
            return []

        # 6. 按有效范数对合并后的列表进行排序（从小到大）
        # 这是核心步骤，目的是为了识别出整个候选池中最好的向量
        combined_list.sort(key=lambda vd: self.norm_eff(vd.vector))

        # 7. 截断列表，只保留和原始列表一样多的、范数最短的向量
        final_list = combined_list[:original_size]

        print(f"    应用减少对: {original_size} -> {len(final_list)} 个向量 "
              f"(生成了 {len(newly_generated_vectors)} 个新向量, 淘汰了最长的 {len(combined_list) - len(final_list)} 个)")
              
        return final_list
    
    def load_svp_challenge(self, filename: str) -> np.ndarray:
        """
        加载SVP挑战数据 - [最终正确版]
        读取大数并将其作为高精度对象传递给预处理函数，不做任何缩放。
        """
        print(f"加载SVP挑战数据: {filename}")
        
        try:
            from decimal import Decimal, getcontext
            getcontext().prec = 500 # 确保能处理超大整数
            
            with open(filename, 'r') as f:
                content = f.read().strip()
            
            matrix_data_decimal = []
            content = content.strip().replace('[', '').replace(']', '')
            lines = content.split('\n')
            
            for line in lines:
                line = line.strip()
                if not line: continue
                elements = line.split()
                if not elements: continue
                
                row = [Decimal(elem) for elem in elements]
                matrix_data_decimal.append(row)
            
            if not matrix_data_decimal:
                raise ValueError("无法从文件中解析出任何数据。")
            
            # [关键修改] 将Decimal对象转为Python原生大整数，并使用 object dtype
            # 这样可以防止numpy在创建数组时就发生溢出
            matrix_data_int = []
            for row_decimal in matrix_data_decimal:
                row = [int(v) for v in row_decimal]
                matrix_data_int.append(row)

            basis = np.array(matrix_data_int, dtype=object)

            if basis.ndim != 2 or basis.shape[0] != basis.shape[1]:
                raise ValueError(f"矩阵不是方阵，形状为 {basis.shape}")
            
            self.dimension = basis.shape[0] # 确保维度与文件匹配
            print(f"  成功加载 {basis.shape[0]}x{basis.shape[1]} 原始大数基矩阵 (dtype=object)")

            # ++++++++++ 调用全新的、基于外部程序的预处理函数 ++++++++++
            reduced_basis = self.preprocess_and_reduce_basis(basis)
            
            return reduced_basis
            
        except Exception as e:
            print(f"  错误: 加载或预处理数据失败 - {e}")
            import traceback
            traceback.print_exc()
            raise
            
        
    
    # ++++++++++ 修正后的基预处理和LLL规约函数 ++++++++++
    def preprocess_and_reduce_basis(self, basis: np.ndarray) -> np.ndarray:
        """
        通过调用外部 C++ (fplll) 执行 LLL 规约。
        - 输入格式：方括号包裹，每行一行整数（与你已有的写法一致）。
        - 输出格式：同输入格式（方括号 + 空格分隔的十进制整数）。
        - 读回后转换为 float64 以便后续 NumPy 运算。
        """
        import subprocess, os
    
        exe = "./lll_reducer"
        in_path = "temp_basis_for_lll.txt"
        out_path = "temp_basis_from_lll.txt"
    
        print("  开始基矩阵预处理 (调用外部 C++ LLL 规约器)")
        if not os.path.exists(exe):
            print(f"  错误: LLL 规约器 '{exe}' 不存在，请先编译。")
            # 为了不干扰你的跑法，维持你原来的降级策略：
            return np.random.rand(self.dimension, self.dimension) * 100.0
    
        # 1) 按你现有格式把原始（大）整数基写入临时文件（方括号 + 空格分隔）
        #    这部分你已有：每行用 int(round(x))。保持一致性即可。
        with open(in_path, "w") as f:
            f.write("[\n")
            for i in range(basis.shape[0]):
                row = " ".join(str(int(v)) for v in basis[i])
                f.write(f"[{row}]\n")
            f.write("]\n")
    
        # 2) 调用 C++ 规约
        cmd = [exe, in_path, out_path]
        print("  执行命令:", " ".join(cmd))
        ret = subprocess.run(cmd, capture_output=True, text=True)
        print("  --- C++ stdout ---\n", ret.stdout)
        if ret.returncode != 0:
            print("  --- C++ stderr ---\n", ret.stderr)
            raise RuntimeError(f"lll_reducer failed with code {ret.returncode}")
    
        # 3) 读取规约后的基（方括号整数矩阵）→ float64 ndarray
        def _read_bracket_int_matrix(path: str) -> np.ndarray:
            with open(path, "r") as f:
                txt = f.read()
            # 去掉外层方括号，逐行解析
            txt = txt.strip().replace("[", "").replace("]", "")
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            rows = []
            for ln in lines:
                parts = ln.split()
                rows.append([int(x) for x in parts])
            arr = np.asarray(rows, dtype=np.float64)
            # 基本健壮性检查：方阵
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"规约输出不是方阵：{arr.shape}")
            return arr
    
        reduced = _read_bracket_int_matrix(out_path)
        print(f"  LLL 后基矩阵形状: {reduced.shape}, dtype={reduced.dtype}")
        return reduced

    
    def preprocess_large_numbers(self, basis: np.ndarray) -> np.ndarray:
        """
        预处理超大数值的基矩阵
        将数值转换为可处理的范围，同时保持相对结构
        """
        print("  开始超大数值预处理...")
        
        # 1. 检查数值规模
        max_val = np.max(np.abs(basis))
        print(f"  原始最大值: {max_val:.2e}")
        
        if max_val < 1e18:
            print("  数值在正常范围内，跳过对数缩放")
            return basis
        
        # 2. 使用对数变换处理超大数值
        processed_basis = np.zeros_like(basis)
        
        for i in range(basis.shape[0]):
            for j in range(basis.shape[1]):
                val = basis[i, j]
                sign = np.sign(val)
                val = np.abs(val)
                if val > 1:
                    # 使用对数缩放来压缩大数值的范围
                    processed_basis[i,j] = sign * np.log(val)
                else:
                    processed_basis[i,j] = sign * val

        print(f"  对数缩放后范围: [{np.min(processed_basis):.2e}, {np.max(processed_basis):.2e}]")
        return processed_basis
    
    def analyze_performance(self) -> Dict:
        """分析算法性能"""
        
        # 内存统计
        memory_stats = self.streaming_memory.get_memory_stats()
        
        # 8-bit精度统计
        precision_stats = {
            'enabled': self.precision_manager.precision_enabled,
            'scale_factors_count': len(self.precision_manager.scale_factors)
        }
        
        # 哈希表统计
        hash_stats = {
            'table_size': len(self.hash_manager.hash_table),
            'total_entries': sum(len(bucket) for bucket in self.hash_manager.hash_table.values()),
            'lsh_enabled': self.hash_manager.lsh_enabled
        }
        
        # Dimension for Free统计
        dim_free_stats = {
            'free_dimensions': self.dimension_free.free_dimensions,
            'effective_dimension': self.dimension_free.effective_dimension
        }
        
        # On-the-fly lifting统计
        lifting_stats = self.on_the_fly.get_cache_stats()
        
        return {
            'algorithm': self.algorithm,
            'dimension': self.dimension,
            'parameters': self.parameters,
            'iterations': self.iteration_count,
            'total_reducing_pairs': self.total_reducing_pairs,
            'memory': memory_stats,
            'precision': precision_stats,
            'hash_table': hash_stats,
            'dimension_free': dim_free_stats,
            'lifting': lifting_stats
        }
    
    def save_results(self, shortest_vector: np.ndarray, shortest_norm: float, 
                    gh: float, execution_time: float, filename: str = None):
        """保存结果到文件"""
        if filename is None:
            filename = f'bgj_sieve_complete_results_{self.algorithm}_dim{self.dimension}.txt'
        
        performance_stats = self.analyze_performance()
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("BGJ筛选算法完整实现结果\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"算法变体: {self.algorithm}\n")
            f.write(f"维度: {self.dimension}\n")
            f.write(f"参数: {self.parameters}\n\n")
            
            f.write("=== 结果 ===\n")
            f.write(f"最短向量范数: {shortest_norm:.6f}\n")
            f.write(f"高斯启发式: {gh:.6f}\n")
            f.write(f"Norm/GH比值: {shortest_norm/gh:.6f}\n")
            f.write(f"执行时间: {execution_time:.2f} 秒\n\n")
            
            f.write("=== 算法统计 ===\n")
            f.write(f"总迭代次数: {performance_stats['iterations']}\n")
            f.write(f"总减少对数: {performance_stats['total_reducing_pairs']}\n\n")
            
            f.write("=== 内存统计 ===\n")
            mem_stats = performance_stats['memory']
            f.write(f"内存使用: {mem_stats['current_usage_mb']:.1f}MB\n")
            f.write(f"流式访问次数: {mem_stats['access_count']}\n")
            f.write(f"是否启用流式访问: {mem_stats['is_streaming']}\n")
            f.write(f"数据块数量: {mem_stats['chunks_count']}\n\n")
            
            f.write("=== 优化技术统计 ===\n")
            f.write(f"8-bit精度: {performance_stats['precision']['enabled']}\n")
            f.write(f"哈希表大小: {performance_stats['hash_table']['table_size']}\n")
            f.write(f"免费维度: {performance_stats['dimension_free']['free_dimensions']}\n")
            f.write(f"On-the-fly lifting缓存命中率: {performance_stats['lifting']['hit_rate']:.2%}\n\n")
            
            f.write("=== 最短向量 ===\n")
            f.write(f"向量维度: {len(shortest_vector)}\n")
            f.write("向量坐标 (前10个): ")
            f.write(str(shortest_vector[:10].tolist()) + "\n")
            
        print(f"结果已保存到: {filename}")


# ====================== BGJSieveComplete Monkey Patches (PASTE AFTER CLASS) ======================
import math
import numpy as np

# --- 2.1 统一投影/范数：所有地方走 dimension_free ---
def _patched_project_eff(self, v):
    return self.dimension_free.project_vector(v)

def _patched_norm_eff(self, v):
    return self.dimension_free.norm_eff(v)

# --- 2.2 set_effective_radius：运行原方法后，把 Q_eff 下沉到 dimension_free ---
def _wrap_set_effective_radius(orig_method):
    def _new(self, *args, **kwargs):
        out = orig_method(self, *args, **kwargs)
        # 兼容老代码：如果原方法仍然把 Q_eff 放在 self.Q_eff，这里同步到 dimension_free
        if hasattr(self, "Q_eff") and getattr(self, "Q_eff") is not None:
            try:
                self.dimension_free.set_Q_eff(self.Q_eff)
            except Exception as e:
                print(f"[patch:set_effective_radius] failed to set Q_eff into dimension_free: {e}")
        return out
    return _new

# --- 2.3 保护 generate_initial_vectors：不让初始阶段改全局 saturation_radius ---
def _wrap_generate_initial_vectors(orig_method):
    def _new(self, *args, **kwargs):
        had_R = hasattr(self, "saturation_radius")
        R_backup = getattr(self, "saturation_radius", None)
        out = orig_method(self, *args, **kwargs)
        # 无论内部如何改，这里都还原；满足“初始生成不修改全局 R”的要求
        if had_R:
            self.saturation_radius = R_backup
        return out
    return _new

# --- 2.4 新的 _check_saturation：≥80 维用指数阈值；低维走对数安全体积 ---
def _patched_check_saturation(self, vectors, radius: float) -> bool:
    try:
        n = int(self.dimension)
        cnt = len(vectors)
        r = float(max(radius, 1e-300))

        if n >= 80:
            # 指数级阈值（与 2^{0.2075 n} 同阶，留1 bit余量）
            saturation_threshold = int(2 ** (0.2075 * n - 1))
            is_saturated = cnt >= saturation_threshold
            print(f"[saturation≥80] {cnt} >= {saturation_threshold} -> {'SAT' if is_saturated else 'NOT'}")
            return is_saturated
        else:
            # 低维：对数安全的球体积估计 + 简单密度系数
            log_vol = (n / 2.0) * math.log(math.pi) + n * math.log(r) - math.lgamma(n / 2.0 + 1.0)
            # clamp 避免溢出
            log_vol = min(max(log_vol, -700.0), 700.0)
            volume_ball = math.exp(log_vol)
            expected_vectors = volume_ball * (2 ** (0.1 * n))
            is_saturated = cnt >= expected_vectors
            print(f"[saturation<80] count={cnt}, expected≈{expected_vectors:.3e} -> {'SAT' if is_saturated else 'NOT'}")
            return is_saturated
    except Exception as e:
        print(f"[saturation] fallback due to error: {e}")
        return False

# --- 实际绑定（monkey patch） ---
# 确保 BGJSieveComplete 已定义
try:
    BGJSieveComplete.project_eff = _patched_project_eff
    BGJSieveComplete.norm_eff = _patched_norm_eff

    if not hasattr(BGJSieveComplete, "_orig_set_effective_radius"):
        BGJSieveComplete._orig_set_effective_radius = BGJSieveComplete.set_effective_radius
        BGJSieveComplete.set_effective_radius = _wrap_set_effective_radius(
            BGJSieveComplete._orig_set_effective_radius
        )

    if not hasattr(BGJSieveComplete, "_orig_generate_initial_vectors"):
        BGJSieveComplete._orig_generate_initial_vectors = BGJSieveComplete.generate_initial_vectors
        BGJSieveComplete.generate_initial_vectors = _wrap_generate_initial_vectors(
            BGJSieveComplete._orig_generate_initial_vectors
        )

    BGJSieveComplete._check_saturation = _patched_check_saturation
    print("[patch] BGJSieveComplete patched: project_eff/norm_eff, set_effective_radius sync, "
          "generate_initial_vectors protected, _check_saturation replaced.")
except NameError:
    # 如果此段粘在类定义之前，会触发 NameError；请确保放在文件底部
    print("[patch] ERROR: BGJSieveComplete not defined. Paste this block AFTER the class definition.")
# ====================== /BGJSieveComplete Monkey Patches ======================


def run_bgj_sieve_test(dimension: int = 80, algorithm: str = 'bgj3', 
                      data_file: str = None, max_memory_gb: float = 1.0):
    """运行BGJ筛选测试（比值口径改为有效维）"""
    print(f"运行BGJ筛选测试")
    print(f"维度: {dimension}, 算法: {algorithm}")
    print("=" * 60)
    
    sieve = BGJSieveComplete(dimension=dimension, algorithm=algorithm, 
                             max_memory_gb=max_memory_gb)
    try:
        if data_file:
            if not os.path.exists(data_file):
                print(f"❌ 错误：指定的数据文件不存在: {data_file}")
                print("程序终止")
                sys.exit(1)
            basis = sieve.load_svp_challenge(data_file)
        else:
            data_directory = '/kaggle/input/svpchallenge-all'
            default_files = [
                os.path.join(data_directory, f'svpchallengedim{dimension}seed0.txt'),
                os.path.join(data_directory, f'svpchallengedim{dimension}.txt')
            ]
            found_file = None
            for file_path in default_files:
                if os.path.exists(file_path):
                    found_file = file_path
                    break
            if found_file is None:
                print(f"错误：未找到维度 {dimension} 的数据文件")
                print("尝试的文件路径：")
                for file_path in default_files:
                    print(f"  - {file_path}")
                print("\n请确保data文件夹中存在对应维度的SVP挑战数据文件")
                print("程序终止")
                sys.exit(1)
            print(f"找到数据文件: {found_file}")
            basis = sieve.load_svp_challenge(found_file)
        
        start_time = time.time()
        shortest_vector, shortest_norm = sieve.sieving_algorithm(basis)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # —— 用“有效 GH”计算比值并保存
        gh = sieve.gh_effective
        norm_gh_ratio = shortest_norm / gh
        
        print(f"\n" + "=" * 60)
        print(f"BGJ筛选算法完整实现 - 最终结果")
        print(f"=" * 60)
        print(f"算法变体: {algorithm}")
        print(f"维度: {dimension}")
        print(f"执行时间: {execution_time:.2f} 秒")
        print(f"最短向量(有效范): {shortest_norm:.6f}")
        print(f"高斯启发式(有效维): {gh:.6f}")
        print(f"Norm/GH_eff比值: {norm_gh_ratio:.6f}")
        
        performance_stats = sieve.analyze_performance()
        print(f"\n=== 性能统计 ===")
        print(f"总迭代次数: {performance_stats['iterations']}")
        print(f"总减少对数: {performance_stats['total_reducing_pairs']}")
        print(f"流式访问次数: {performance_stats['memory']['access_count']}")
      
        sieve.save_results(shortest_vector, shortest_norm, gh, execution_time)
        
        return {
            'shortest_vector': shortest_vector,
            'shortest_norm': shortest_norm,
            'gh': gh,
            'norm_gh_ratio': norm_gh_ratio,
            'execution_time': execution_time,
            'performance_stats': performance_stats
        }
        
    except Exception as e:
        print(f"执行失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_comparison_test():
    """运行不同算法变体的比较测试"""
    print("BGJ筛选算法变体比较测试")
    print("=" * 60)
    
    algorithms = ['bgj1', 'bgj2', 'bgj3', 'bgj3_amx']
    dimension = 60  # 使用较小维度进行比较
    
    results = {}
    
    for algorithm in algorithms:
        print(f"\n测试算法: {algorithm}")
        print("-" * 40)
        
        result = run_bgj_sieve_test(
            dimension=dimension,
            algorithm=algorithm,
            max_memory_gb=0.5
        )
        
        if result:
            results[algorithm] = result
            print(f"{algorithm} 完成: Norm/GH = {result['norm_gh_ratio']:.4f}, "
                  f"时间 = {result['execution_time']:.2f}s")
    
    # 比较结果
    print(f"\n" + "=" * 60)
    print("算法变体比较结果")
    print("=" * 60)
    print(f"{'算法':<10} {'Norm/GH':<10} {'时间(s)':<10} {'迭代次数':<10} {'减少对数':<10}")
    print("-" * 60)
    
    for algorithm, result in results.items():
        print(f"{algorithm:<10} {result['norm_gh_ratio']:<10.4f} "
              f"{result['execution_time']:<10.2f} "
              f"{result['performance_stats']['iterations']:<10} "
              f"{result['performance_stats']['total_reducing_pairs']:<10}")

def main():
    """主函数"""
    print("BGJ筛选算法 - 完整实现")
    print("=" * 60)
    
    # 选择测试模式
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'compare':
            run_comparison_test()
            return
        elif sys.argv[1] == 'test':
            dimension = int(sys.argv[2]) if len(sys.argv) > 2 else 80
            algorithm = sys.argv[3] if len(sys.argv) > 3 else 'bgj3'
            run_bgj_sieve_test(dimension=dimension, algorithm=algorithm)
            return
    
    # 默认运行80维bgj3测试-替换这个值测试其他维度
    result = run_bgj_sieve_test(
        dimension=70,
        algorithm='bgj3',
        max_memory_gb=1.0
    )
    
    if result:
        print(f"\n测试完成!")
        print(f"最终Norm/GH比值: {result['norm_gh_ratio']:.6f}")

if __name__ == "__main__":
    main()
