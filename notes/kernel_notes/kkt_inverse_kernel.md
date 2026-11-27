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

0. tcgen05_alloc(taddr, 512);
1. Starts with `stage = 0`, `parity = 0`.
2. For each assigned `global_chunk_id`:
   - Sets `this_kkt_tmem = this_U_tmem = U_tmem + V_dim * stage_id`.
   - [Waits](#mbarriers) on the stage's `epi_mbar` at `parity ^ 1`. wait for previous tma to complete its read in epilogue 
   - Waits on the stage's `tma_mbar` at `parity`. wait for tma to be loaded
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

- start from stage_id = 0 , parity = 0 
- For each global_chunk_id i'm responsible for 
   -  this_U_tmem = U_tmem + V_dim * stage_id
   -  warp 0: mbarrier_wait(uw_mbar + stage_id * 8, parity). could have been any warp. just want to trigger cp async buulk wait also before waiting for all threads
   -  warp 1: single thread :  cp_async_bulk_wait_group_read<0>(); waiting for tma's we will issue later
   - bar_sync<2>(128); we dont have stages as far as u_smem is concerned. that's why every iteration is depndent on previous in epilogue. compeltely.
   - [`tcgen05_fence_after_thread_sync()`](#tcgen05fenceafter_thread_sync)
   - [load from this_U_tmem into 64 fp32 registers per thread which is stored in smem](#loading-u-from-tmem-and-storing-in-smem)
   - [load W similarly into smem.](#loading-w-from-tmem-and-storing-in-smem)
   - both are stored in [swizzled manner](#swizzle-128b-with-16b-atomicity)
   - bar_sync<2>(128); TODO: obviously this is so tma gets a completely written smem. thinking if there is room to start tma before?
   - asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"); TODO: Why? (the larger understand synchronization initiative)
   - warp 1: single thread: 
      - tma both from smem to global memory
      - cp_async_bulk_commit_group();: // commit both as one group so later we can just wait for them as one group
   - increment stage. if stage == 0 flip parity

### Cleanup
__syncthreads();  // all threads see end   
deallocate tmem with one warp (takes one warp)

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

### tcgen05_alloc

128 rows always. you can initialize number of columns


### cp.async.bulk.wait_group.read N
- no earlier committed bulk async groups may still be pending at the requested completion point
- also only covers groups committed by the executing thread

### tcgen05.fence::after_thread_sync
- Todo, i think we can undersatnd cross gpu sync better 
- For now: The fence ensures that the later tcgen05.ld is ordered after the relevant synchronization and earlier tcgen05 work.


### Loading U from tmem and storing in smem 

- tcgen05_ld<SHAPE::_16x256b, V_dim / 8>(u_tmp, warp_id * 32, this_U_tmem);
   - u_tmp is 64 float registers float u_tmp[V_dim / 2]
   - next two parameters are the tmem row and column. 
   - warp collective instruction . 32 threads will load 16 rows , 128 columns (64 fp32 registers can hold 128 bf16 values)
   - ptx isa documents the register layout based on instruction 
      - Let w be the warp ID, t the thread’s lane ID within that warp, and q range from 0 to 15. Then:
      - int row = 16 * w + t / 4; int col = 8 * q + 2 * (t % 4);
      - u_tmp[4*q + 0] = U[row][col];
      - u_tmp[4*q + 1] = U[row][col + 1];
      - u_tmp[4*q + 2] = U[row + 8][col];
      - u_tmp[4*q + 3] = U[row + 8][col + 1];
      - 16 rows per warp. each thread gets 2 rows and 2 cols for one iteratoin. we have 16 such iterations (q). In one iteration, 16x256b -> 16 lanes. 256 bits or 16 bf16 elements. 2 cols per thread implies. 64 cols over a warp 

- for (int i = 0; i < V_dim / 64; i++) // 2 halves
   - for (int j = 0; j < 64 / 16; j++)  // 16 value col per half 
      - pack 8 bf16 values in tmp[4]. across the warp this is the relevant 16x16 tile
      - use swizzling to store in swizzled fashion 


### Loading W from tmem and storing in smem 
- tcgen05 load is same as U but with this_U_tmem | (16U << 16U). This sets lane offset as 16

| Epilogue warp | U: TMEM lanes | W: TMEM lanes |
|---:|---:|---:|
| 0 | 0–15 | 16–31 |
| 1 | 32–47 | 48–63 |
| 2 | 64–79 | 80–95 |
| 3 | 96–111 | 112–127 |

After loading into registers but storing in smem we also have 
- tcgen05_fence_before_thread_sync. Todo 
- mbarrier_arrive(epi_mbar + stage_id * 8);. this signals the kkt mma that this tmem is now free to write into because kkt and u/w are sharing the tmem space

### Swizzle 128B with 16B atomicity
- 8 rows , each has 128B. 16B atomicity. 8 elements per unit. 


### tma_store_4d(&U_tmap, U_smem, 0, global_chunk_id * BT, 0, head_id)

- boxDim: {64, BT, dim / 64, 1}
- globalDim[rank] = {64, T, dim / 64, H_};
- globalStrides[rank - 1] = {H_ * dim * sizeof(nv_bfloat16),128, dim * sizeof(nv_bfloat16)}
- CU_TENSOR_MAP_SWIZZLE_128B


### Warp 4-7 details

- stage_id = 0, parity = 0 
- load A_log_val, dt_bias_val for head_id from global memory
- Initialize first 48 rows of Ai_smem as 0 
   - to avoid conditional loading later on because Ai_smem is lower triangular
   - not very important todo: mechanics of this
- For every global_chunk_id i'm responsible for 

   - Phase 1: 
      - there are 4 warps, but we will only use first 64 (BT) 
      - compute beta_val and g_val for the token with formulas if token is within eos (last chunk will have extra) else it is 0.0
      - store in beta_smem_ptr 
      - Later TODO: some gymnastics to calculate the cumulative g_val
      - Store in global memory g_cu_ptr for next kernel
      - Store in g_raw_smem_ptr, g_cu_smem_ptr

   - Phase 2: 
      - wait for kkt_mbar of this stage and parity(warp 0 does waiting, could have been any warp as we are going to make all warps wait on this); bar_sync<1>(128);
      - [`tcgen05_fence_after_thread_sync()`](#tcgen05fenceafter_thread_sync)
      - for(i = 0; i < BT/16; ++i)
         - float kkt[8]; <- Use same kind of tcgen05 loading as we did for U and W but instead of having 16 iterations, have 2. one iteration of each thread will contain two rows and two columns. again similar format as of ldmatrix. This is warp collective instruction
         - we read kkt mma result from tmem. 16 columsn at a time. 4 warps is 64 lanes.
         - multiply by beta and gr-gc 
         - store swizzled in A_smem
      - bar_sync<1>(128);
   
   - Phase 3: 
      -  Todo
   
   - Phase 4: 
      - Compute Ab, Abg → tmem 
