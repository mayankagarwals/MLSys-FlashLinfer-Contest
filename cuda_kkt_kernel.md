# CUDA KKT Kernel Notes

## Chunk metadata

```cpp
chunk_indices_ptr[global_chunk_id] = {seq_id, chunk_id}
cu_seqlens_ptr[seq_id] = bos
```

## Shared-memory allocation

| Offset from `smem` | Region | Size | Purpose |
|---:|---|---:|---|
| 0–16 KiB | `V`, stage 0 | 16 KiB | Input tile |
| 16–32 KiB | `K`, stage 0 | 16 KiB | Input tile |
| 32–48 KiB | `V`, stage 1 | 16 KiB | Input tile |
| 48–64 KiB | `K`, stage 1 | 16 KiB | Input tile |
| 64–80 KiB | `V`, stage 2 | 16 KiB | Input tile |
| 80–96 KiB | `K`, stage 2 | 16 KiB | Input tile |
| 96–104 KiB | `A_smem` | 8 KiB | Gated, lower-triangular KKT matrix |
| 104–112 KiB | `Ai_smem` | 8 KiB | Inverse of \(I + A\) |
| 112–128 KiB | `U_smem` | 16 KiB | BF16 epilogue staging for `U` |
| 128–144 KiB | `W_smem` | 16 KiB | BF16 epilogue staging for `W` |
| 144 KiB | `beta_smem` | 256 B | 64 FP32 beta values |
| 144 KiB + 256 B | `g_cu_smem` | 256 B | 64 FP32 values of \(\exp(g_{\mathrm{cu}})\) |
| 144 KiB + 512 B | `g_raw_smem` | 256 B | 64 FP32 cumulative log-gate values; also temporarily holds warp sums |
| 144 KiB + 768 B | Five barrier arrays | 120 B | `tma`, `kkt`, `inv`, `uw`, `epi`: three 8-byte barriers each |
| 144 KiB + 888 B | `taddr` | 4 B | Storage for the TMEM allocation address |

## Tensor-memory allocation

| TMEM columns | Stage | Data-path offset 0 | Data-path offset 16 |
|---:|---:|---|---|
| 0–127 | 0 | `KKT` → `U` | `W` |
| 128–255 | 1 | `KKT` → `U` | `W` |
| 256–383 | 2 | `KKT` → `U` | `W` |
| 384–415 | 0 | `Ab` | `Abg` |
| 416–447 | 1 | `Ab` | `Abg` |
| 448–479 | 2 | `Ab` | `Abg` |
| 480–511 | — | Unassigned by this layout | Unassigned by this layout |

## Warp responsibilities

### Warp 0

One thread:

- [Initializes all mbarriers](#mbarrier-initialization-and-staging).
- Calls [`fence_mbarrier_init`](#mbarrier-initialization-fence). TODO.

### Warp 1

One thread:

- Prefetches the `V` and `K` tensor maps. TODO.

### Synchronization point 1

See the [mbarrier initialization fence](#mbarrier-initialization-fence) note.

```cpp
__syncthreads();
```

### Warp 9: TMA producer

One thread:

1. Starts with `stage = 0`, `parity = 1`.
2. For each assigned `global_chunk_id`:
   - [Waits](#mbarriers) on the stage's `uw_mbar` at `parity`, confirming that the loaded `K` and `V` have been consumed.
   - TMA-loads into `V_smem` and `K_smem` using `tma_mbar`.
   - Increments `stage`.
   - If `stage == 0`, [flips parity](#stage-and-parity-rotation). Reaching this point means the preceding parity has been waited for.

### Warp 8: KKT and U/W computation

```cpp
tcgen05_alloc(taddr, 512);
```

1. Starts with `stage = 0`, `parity = 0`.
2. For each assigned `global_chunk_id`:
   - Sets `this_kkt_tmem = this_U_tmem = U_tmem + V_dim * stage_id`.
   - [Waits](#mbarriers) on the stage's `epi_mbar` at `parity ^ 1`. TODO.
   - Waits on the stage's `tma_mbar` at `parity`.
   - Calls `tcgen05_fence_after_thread_sync`. TODO.
3. One thread:
   - For `i = 0; i < K_dim / 64` and `j = 0; j < 64 / 16`, performs an `m64n64k16` MMA stored in `this_kkt_tmem`.
   - Calls `tcgen05_commit(kkt_mbar + stage_id * 8)`.
4. Waits on `inv_mbar + stage_id * 8` at `parity`.
5. Calls `tcgen05_fence_after_thread_sync`.
6. One thread computes `U = Ab @ V` and `W = Abg @ K`.
7. Increments `stage`; if `stage == 0`, [flips parity](#stage-and-parity-rotation).

### Warps 4–7: gating and inverse

1. **Phase 1**
   - Stores in `beta_smem_ptr`, `g_cu_smem_ptr`, and `g_raw_smem_ptr`.
   - Reads the global `g_cu_ptr[T, H]`.
2. **Phase 2**
   - If `warp_id_ == 0`, waits for `kkt_mbar`.
   - Calls `bar_sync<1>(128)`.
   - Calls `tcgen05_fence_after_thread_sync`.
   - Loads KKT from TMEM into registers, scales by beta and `g`, and stores in `A_smem` after applying the triangular mask.
3. **Phase 3**
   - Calculates the inverse and stores it in `Ai_smem`.
4. **Phase 4**
   - Calculates and stores `Ab[4]` and `Abg[4]`.

### Warps 0–3: epilogue

- Load `U` and `W` from TMEM into registers and store them in shared memory.
- Store from shared memory to TMEM.

## Mbarrier initialization and staging

Initialize all mbarriers:

- `tma_mbar`, `kkt_mbar`, and `uv_mbar`: arrival count of 1.
- `inv_mbar` and `epi_mbar`: arrival count of 128.

### Stage and parity rotation

As chunks are processed, stages rotate as follows:

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 | … |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage_id` | 0 | 1 | 2 | 0 | 1 | 2 | … |
| `parity` | `p` | `p` | `p` | `p ^ 1` | `p ^ 1` | `p ^ 1` | … |

If `stage == 0`, flip parity. The next use of a stage then waits for the new barrier cycle instead of mistaking the previous cycle's completion for the current one.

## Mbarriers

| Operation | Meaning |
|---|---|
| `mbarrier_init(uint32_t mbar_addr, int count)` | Initializes with an arrival count. |
| `mbarrier_arrive(uint32_t mbar_addr)` | Decrements the arrival count. |
| `mbarrier_arrive_expect_tx(uint32_t mbar_addr, int size)` | Decrements the arrival count and increments the transaction count. |
| `mbarrier_wait(uint32_t mbar_addr, int phase)` | Spins until the mbarrier reaches the supplied phase. |

When the transaction count finishes, it triggers `complete_tx` with [release semantics](#acquire-and-release-semantics). The phase flips when the arrival and transaction counts first both reach zero.

### Acquire and release semantics

The PTX ISA defines these rules. Following them ensures that work before a release is visible to work after an acquire.

### Mbarrier initialization fence

`fence_mbarrier_init` followed by synchronization point 1 is still TODO; for now, treat it as required after mbarrier initialization for synchronization.
