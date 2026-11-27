# from chunk_v11, but fuses kkt_v1b + inv_uw_v1 into kkt_inv_uw_v1
# (avoids materializing A in gmem)

import os
from pathlib import Path

import torch
import triton
import tvm_ffi
from torch import Tensor

os.environ["TVM_FFI_CUDA_ARCH_LIST"] = "10.0a"

CURRENT_DIR = Path(__file__).parent


lib_path = tvm_ffi.cpp.build(
    name="gdn_prefill_cuda_v12",
    cuda_files=[
        str(CURRENT_DIR / "cuda_prep_meta_v2.cu"),
        str(CURRENT_DIR / "cuda_kkt_inv_uw_v1.cu"),
        str(CURRENT_DIR / "cuda_h_v2b.cu"),
        str(CURRENT_DIR / "cuda_o_v1.cu"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=[
        "-O3",
        "--use_fast_math",
        "-lineinfo",
    ],
    extra_ldflags=["-lcuda"],
)
mod = tvm_ffi.load_module(lib_path)


def run(
    q: Tensor,  # [T, 4, 128] bf16
    k: Tensor,  # [T, 4, 128] bf16
    v: Tensor,  # [T, 8, 128] bf16
    state: Tensor,  # [N, 8, 128, 128] f32
    A_log: Tensor,  # [8] f32
    a: Tensor,  # [T, 8] bf16
    dt_bias: Tensor,  # [8] f32
    b: Tensor,  # [T, 8] bf16
    cu_seqlens: Tensor,  # [N + 1] int64
    scale: float,  # f32 scalar
):
    T, _, K_dim = k.shape
    N, H, V_dim, _ = state.shape

    BT = 64

    '''
    N - 1 sequences have the minimum length, one token each → one chunk per sequence
    The remaining sequence has T - (N - 1) tokens → ceil(remaining / 64) chunks
    '''
    upper_bound_chunks = (N - 1) + triton.cdiv(T - (N - 1), BT)

    # chunk_offsets[i]     = first global chunk id for sequence i
    chunk_offsets = q.new_empty(N + 1, dtype=torch.int32)
    # chunk_indices[global_chunk_id] = [sequence_id, local_chunk_id].
    # Sequence i owns chunk_indices[chunk_offsets[i] : chunk_offsets[i + 1]].
    chunk_indices = q.new_empty((upper_bound_chunks, 2), dtype=torch.int32)
    total_chunks_ptr = chunk_offsets[N:]  # shape [1]

    pad_T = upper_bound_chunks * BT # padded amount of tokens according to our upper bound

    # compute chunk_indices, chunk_offsets. Each thread handles one sequence.
    mod.prep_meta_v2(cu_seqlens, chunk_indices, chunk_offsets)

    g_cu = torch.empty_like(a, dtype=torch.float32) # [T, 8]  fp32

    # fused KKT + inverse + UW (no A in gmem)
    u = q.new_empty(pad_T, H, V_dim) # [pad_T, 8, 128] bf16
    w = q.new_empty(pad_T, H, V_dim) # [pad_T, 8, 128] bf16

    '''
    kernel does the following math: 

    A[i,j] = KKT[i,j] * beta[i] * G[i] / G[j]   for i > j
    Ai     = inverse(I + A)
    Ab     = Ai * beta[j]
    Abg    = Ab * G[j]

    U = Ab  @ V
    W = Abg @ K

    Persisted global stores:
    U    # bf16 [pad_T, 8, 128]
    W    # bf16 [pad_T, 8, 128]
    g_cu # f32  [T, 8]

    U and W are stores like:
    U[global_chunk_id * 64 : (global_chunk_id + 1) * 64]
    So there are two places where we will have padding
    the final chunk can have upto 63 padded tokens. 
    We can have overall leftover chunks that are completely not populated.
    Former is zeroed, second is never written. new_empty has it never initialized.
    
    '''
    mod.kkt_inv_uw_v1(
        k,
        v,
        u,
        w,
        A_log,
        a,
        dt_bias,
        b,
        g_cu,
        cu_seqlens,
        chunk_indices,
        total_chunks_ptr,
    )

    # per chunk intermediate state
    h = k.new_empty(upper_bound_chunks, H, V_dim, K_dim)
    final_state = torch.empty_like(state, dtype=torch.float32)
    v_new = q.new_empty(pad_T, H, V_dim)
    v_new_chunks = v_new.view(upper_bound_chunks, BT, H, V_dim)

    profiler = None

    '''
    S₀ = input state

    for chunk c:
        h[c]     = S_c   # 	[K=128, V=128]
        V_p[c]   = U[c] - W[c] @ S_c # 	[L=64, V=128]
        S_{c+1}  = G_end * S_c # G_end is scalar [K=128, V=128]
                + K[c].T @ (V_p[c] * G_end / G)

    final_state = S_last

    persisted work:
    h[chunk]   # one snapshot before each chunk
    final_state[n] # one snapshot after the last chunk of sequence n
    '''
    mod.h_v2b(
        k,
        u,
        w,
        v_new,
        g_cu,
        h,
        state,
        final_state,
        cu_seqlens,
        chunk_offsets,
        profiler,
    )

    o = torch.empty_like(v)

    '''
    O = scale * (
    G * (Q @ S_in)
    + ((Q @ K.T) * M_p) @ V_p
)
    
    '''
    mod.o_v1(
        q,
        k,
        v_new_chunks,
        h,
        g_cu,
        o,
        cu_seqlens,
        chunk_indices,
        total_chunks_ptr,
        scale,
    )

    return o, final_state
