// Fused kkt_v1b + inv_uw_v1 kernel.
//
// Math (per chunk, per head; BT=64, K_dim=V_dim=128):
//
//   beta   = sigmoid(b)                                    in  [BT]
//   g      = -exp(A_log) * softplus(a + dt_bias)           in  [BT]
//   g_cu   = cumsum(g) along chunk                         in  [BT]
//
//   KKT    = K @ K^T                                       in  [BT, BT]
//   A[i,j] = KKT[i,j] * beta[i] * exp(g_cu[i] - g_cu[j])   if i > j  (strictly lower tri)
//          = 0                                             otherwise
//
//   Ai     = (I + A)^{-1}                                  in  [BT, BT]
//
//   U      = (Ai * beta[j])               @ V              in  [BT, V_dim]
//   W      = (Ai * beta[j] * exp(g_cu[j])) @ K             in  [BT, K_dim]
//
// Inputs (gmem):  K, V, a, b, A_log, dt_bias
// Outputs (gmem): U, W (bf16), g_cu (fp32, used by downstream H/O kernels)
// Intermediate A lives only in smem — it does not round-trip through HBM.
//
// Warp specialization (10 warps = 320 threads per CTA):
//   warps 0..3 : EPI — epilogue warps. Drain U/W from tmem, pack fp32→bf16 into
//                smem in swizzled layout, then TMA-store U and W to gmem.
//   warps 4..7 : INV — compute warps. Do beta/g_cu prep, apply KKT mask into A,
//                invert (I+A), produce Ab/Abg in tmem for the U/W MMA.
//   warp 8     : MMA — single warp whose elected lane issues tcgen05.mma and
//                tcgen05.commit for KKT (MMA #1) and U/W (MMA #2).
//   warp 9     : TMA — single warp whose elected lane issues tma_load for K, V
//                and drives the TMA->smem pipeline stages.
//
// How it works (per chunk, steady state):
//   TMA:    load K, V                            [uw_mbar wait → tma_mbar arrive]
//   MMA #1: KKT = K @ K^T                        [tma_mbar + epi_mbar wait → kkt_mbar arrive]
//   INV P1: beta, g_cu from a, b, A_log          (parallel with KKT MMA)
//             beta  = sigmoid(b), writes to beta_smem
//             g_cu  = cumsum(-exp(A_log)*softplus(a+dt_bias)) via warp scan
//             stores g_cu to gmem + exp(g_cu) to g_cu_smem
//   INV P2: wait kkt_mbar, tcgen05_ld KKT from tmem into regs,
//           mask (strict-lower + time-valid) and scale by beta·exp(g-g.T),
//           sts_b32x4 the bf16 result into A_smem in ldmatrix-swizzled layout
//   INV P3: block-triangular inverse of (I+A) in smem
//             - each warp owns one diagonal [16,16] tile: Newton-Schulz (3 iters)
//             - off-diag by 1 (warps 1..3): Ai_{i,i-1} = -Ai_{i,i} @ A_{i,i-1} @ Ai_{i-1,i-1}
//             - off-diag by 2 (warps 0..1): Ai_{2,0}, Ai_{3,1} with 2-term sum
//             - off-diag by 3 (warp 0):     Ai_{3,0} with 3-term sum
//   INV P4: Ab = Ai*β[j], Abg = Ab*exp(g_cu[j])  [uw_mbar wait (prev) → inv_mbar arrive]
//             ldmatrix Ai_smem → scale by beta/g_cu → tcgen05_st into Ab/Abg tmem
//   MMA #2: U = Ab@V, W = Abg@K                  [inv_mbar wait → uw_mbar arrive]
//             tcgen05_mma_tmem: A-operand lives in tmem (Ab/Abg), B in smem (V/K)
//   EPI:    tmem → smem → TMA store U, W         [uw_mbar wait → epi_mbar arrive]
//             tcgen05_ld U/W (fp32) → fp32x2_to_bf16x2 pack → stmatrix into
//             swizzled U_smem/W_smem → tma_store_4d to gmem
//
// Fusion helps in:
//   (a) A stays in smem — no HBM round-trip for the per-chunk 64x64 attention-like matrix.
//   (b) bf16 packing + swizzle happen in one pass directly after tmem read
//       (A_smem is written in the layout ldmatrix expects for Phase 3).
//   (c) TMEM aliasing keeps footprint tight: KKT output aliases the low 64 cols
//       of U's tmem slot; U overwrites once inv has drained KKT into A_smem.
//   (d) beta/g prep overlaps with KKT MMA instead of running in its own kernel.

#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include "cuda_utils.h"

__host__ __device__ inline
int cdiv_fuse(int a, int b) { return (a + b - 1) / b; }

__device__ inline
uint32_t fp32x2_to_bf16x2_fuse(float a, float b) {
  uint32_t tmp;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(tmp) : "f"(b), "f"(a));
  return tmp;
}
__device__ inline
void bf16x2_to_fp32x2_fuse(float *out, uint32_t data) {
  asm volatile("shl.b32 %0, %2, 16;\n"
               "and.b32 %1, %2, 0xFFFF0000;"
              : "=f"(out[0]), "=f"(out[1]) : "r"(data));
}

__device__ inline
void lds_f32x2_fuse(float *data, uint32_t addr) {
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(data[0]), "=f"(data[1]) : "r"(addr));
};

__device__ inline
void sts_b32x4_fuse(uint32_t addr, const uint32_t *data) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
              :: "r"(addr),
                 "r"(data[0]), "r"(data[1]), "r"(data[2]), "r"(data[3]));
};

__device__ __forceinline__
void mma_bf16_fuse(float d[4], uint32_t a[4], uint32_t b[2], float c[4]) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
      "r"(b[0]), "r"(b[1]),
      "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

constexpr int H = 8;
constexpr int Hg = 4;
constexpr int BT = 64;
constexpr int K_dim = 128;
constexpr int V_dim = 128;

constexpr int K_size = BT * K_dim * sizeof(nv_bfloat16);
constexpr int V_size = BT * V_dim * sizeof(nv_bfloat16);
constexpr int STAGE_SIZE = K_size + V_size;

constexpr int A_size = BT * BT * sizeof(nv_bfloat16);

constexpr int NUM_WARPS = 4 + 4 + 2;
constexpr int WARP_SIZE = 32;
constexpr int TB_SIZE = NUM_WARPS * WARP_SIZE;

template <int NUM_STAGES>
__global__
__block_size__((TB_SIZE, 1, 1))
void kkt_inv_uw_v1_kernel_cutlass(
  const __grid_constant__ CUtensorMap K_tmap,  // [total_T, Hg, K_dim]
  const __grid_constant__ CUtensorMap V_tmap,  // [total_T, H, V_dim]
  const __grid_constant__ CUtensorMap U_tmap,  // [pad_T, H, V_dim]
  const __grid_constant__ CUtensorMap W_tmap,  // [pad_T, H, V_dim]
  const float       *A_log_ptr,                // [H]
  const nv_bfloat16 *a_ptr,                    // [total_T, H]
  const float       *dt_bias_ptr,              // [H]
  const nv_bfloat16 *b_ptr,                    // [total_T, H]
        float       *g_cu_ptr,                 // [total_T, H]
  const int64_t     *cu_seqlens_ptr,           // [N+1]
  const int32_t     *chunk_indices_ptr,        // [total_num_chunks, 2]
  const int32_t     *total_chunks_ptr
) {
  const int tid = threadIdx.x;
  const int warp_id = warp_uniform(tid / WARP_SIZE);
  const int lane_id = tid % WARP_SIZE;

  const int head_id = blockIdx.x;
  const int bid = blockIdx.y;
  const int total_chunks = total_chunks_ptr[0];

  extern __shared__ __align__(1024) char smem_ptr[];
  const uint32_t smem = __cvta_generic_to_shared(smem_ptr);

  const uint32_t A_smem     = smem + NUM_STAGES * STAGE_SIZE;
  const uint32_t Ai_smem    = A_smem + A_size;
  const uint32_t U_smem     = Ai_smem + A_size;
  const uint32_t W_smem     = U_smem + V_size;
  const uint32_t beta_smem  = W_smem + K_size;
  const uint32_t g_cu_smem  = beta_smem + BT * (uint32_t)sizeof(float);
  const uint32_t g_raw_smem = g_cu_smem + BT * (uint32_t)sizeof(float);

  const uint32_t tma_mbar = g_raw_smem + BT * (uint32_t)sizeof(float);
  const uint32_t kkt_mbar = tma_mbar + NUM_STAGES * 8;
  const uint32_t inv_mbar = kkt_mbar + NUM_STAGES * 8;
  const uint32_t uw_mbar  = inv_mbar + NUM_STAGES * 8;
  const uint32_t epi_mbar = uw_mbar + NUM_STAGES * 8;

  const uint32_t taddr = epi_mbar + NUM_STAGES * 8;

  // KKT aliases U's low 64 cols. U eventually writes full 128 cols, overwriting.
  const uint32_t U_tmem  = 0;
  const uint32_t Ab_tmem = U_tmem + V_dim * NUM_STAGES;

  if (warp_id == 0) {
    if (elect_sync()) {
      for (int i = 0; i < NUM_STAGES; i++) {
        // asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count));
        /*
        i is 0..2 because 3 stages
        i*8 advances by 64 bit mbarrier object (8 bytes)
        */
        mbarrier_init(tma_mbar + i * 8, 1); 
        mbarrier_init(kkt_mbar + i * 8, 1);
        mbarrier_init(inv_mbar + i * 8, 128);
        mbarrier_init(uw_mbar + i * 8, 1);
        mbarrier_init(epi_mbar + i * 8, 128);
      }
      // asm volatile("fence.mbarrier_init.release.cluster;");
      /*
      
      mbarrier_init: Restricts the fence’s ordering effect to prior mbarrier.init operations.
      release: Provides release ordering for those initializations.
      cluster: The scope of the ordering guarantee. This includes the CTA; it doesn’t mean this kernel necessarily uses multiple CTAs in a cluster.

      */
      fence_mbarrier_init();
    }
  }
  else if (warp_id == 1) {
    if (elect_sync()) {
      // asm volatile("prefetch.tensormap [%0];" :: "l"(tmap_ptr));
      prefetch_tensormap(&V_tmap);
      prefetch_tensormap(&K_tmap);
    }
  }
  __syncthreads(); // why?

  if (warp_id == NUM_WARPS - 1) {

    /*
    TLDR: 
    we want to load V and K tensors. 
    We have 3 stages. We issue TMA for all 3 stages 
    we have grid of shape (8, 18).
    A block is responsible for (head, chunks relevant to bid)
    in a for loop, every chunk relevant to this bid will initiate the copy of it's (head, BT) slice into shared memory

    we cycle through stages so we can trigger 3 TMA operations concurrently.

    loop iteration        :   0      1      2      3      4      5 ...
    chunk                 :   0      18      36      54      72      90 ...
    stage_id:                 0      1      2      0      1      2 ...

    Before stage 0 is reused for chunk 54, the TMA warp waits on its uw_mbar dependency, ensuring the chunk 0 data has been consumed.
    */


    // TMA warp
    if (elect_sync()) {
      int stage_id = 0;
      int parity = 1;

      const int k_head_id = head_id / (H / Hg); // (head_id/2). this will only be 0..3 (4 QK heads in this problem)

      // we have fixed 18 bids per head. We are dividing all our chunks across these 
      for (int global_chunk_id = bid; global_chunk_id < total_chunks; global_chunk_id += gridDim.y) {
        //{sequence_id, local_chunk_id}
        const int2 tmp = reinterpret_cast<const int2 *>(chunk_indices_ptr)[global_chunk_id];
        const int seq_id = tmp.x;
        const int chunk_id = tmp.y;
        // token this sequence starts at
        const int bos = cu_seqlens_ptr[seq_id];

        /*
        
        stage_id = 0: [ V_size ][ K_size ]
        stage_id = 1: [ V_size ][ K_size ]
        stage_id = 2: [ V_size ][ K_size ]
        V_size = 64 × 128 × sizeof(bf16) = 16,384 bytes
        K_size = 16,384 bytes
        STAGE_SIZE = V_size + K_size = 32,768 bytes

        */

        const uint32_t V_smem = smem + stage_id * STAGE_SIZE;
        const uint32_t K_smem = V_smem + V_size;

        const int off_t = bos + chunk_id * BT; // starting global token index for this chunk
        const int mbar = tma_mbar + stage_id * 8;

        mbarrier_wait(uw_mbar + stage_id * 8, parity);
        /*
        To copy a tensor from global mem to shared mem 
        you need shared mem pointer to know where to send to 
        You need to know tensor map to tell us given 4d index how to copy 
        here 4d index is (0, off_t, 0, head_id)
        this is the global view   uint64_t globalDim[rank] = {64, T, dim / 64, H_};
        this is the shared mem view {64, BT, dim / 64, 1}
        WE are going to copy all values for given (Head, BT) slice into shared memory
        one head and one chunk of that head at a time. 

        Todo: Why Evict First is used for V tensor

        arrival count was set for this mbarrier above itself as 1. 
        now it is set to zero. And expect_tx is set. once write is complete, complete_tx will happen

        */
        tma_load_4d(V_smem, &V_tmap, 0, off_t, 0, head_id, mbar, EVICT_FIRST);
        tma_load_4d(K_smem, &K_tmap, 0, off_t, 0, k_head_id, mbar);
        
        /*
        asm volatile(
          "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
          :: "r"(mbar_addr), "r"(size) : "memory");
        */
        mbarrier_arrive_expect_tx(mbar, K_size + V_size);

        stage_id = (stage_id + 1) % NUM_STAGES;
        if (stage_id == 0)
          parity ^= 1;
      }
    }
  }
  else if (warp_id == NUM_WARPS - 2) {
    // MMA warp: all 32 threads poll barriers; only the elected lane issues tcgen.
    // bad name. clearer name: mma_lane_elected as this is single lane elected in this warp
    const uint32_t mma_warp_elected = elect_sync();

    // warp is required to allocate. Remember 128 rows are always allocated in tmem. We are just saying
    // how many columsn to allocate. here that is maximum possible columns (512).
    /*
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
              :: "r"(smem_result_addr), "r"(columns));

    Layout : 
    columns   0 .. 127  : U/W, stage 0
    columns 128 .. 255  : U/W, stage 1
    columns 256 .. 383  : U/W, stage 2
    columns 384 .. 415  : Ab/Abg, stage 0
    columns 416 .. 447  : Ab/Abg, stage 1
    columns 448 .. 479  : Ab/Abg, stage 2
    columns 480 .. 511  : unused padding
    */
    tcgen05_alloc(taddr, 512);

    int stage_id = 0;
    int parity = 0;

    for (int global_chunk_id = bid; global_chunk_id < total_chunks; global_chunk_id += gridDim.y) {
      /*

      */
      const uint32_t V_smem = smem + stage_id * STAGE_SIZE;
      const uint32_t K_smem = V_smem + V_size;

      /*
      U_tmem is initialized as 0. 
      */
      const uint32_t this_U_tmem = U_tmem + V_dim * stage_id;
      /*
      in tmem, we index with (row index, col index)
      (16 << 16U) shifts 16 by 16 bit. So we are setting row as 16. 
      we keep this_U_tmem's column. 
      */
      const uint32_t this_W_tmem = this_U_tmem | (16U << 16U);
      const uint32_t this_Ab_tmem  = Ab_tmem + (BT / 2) * stage_id;
      const uint32_t this_Abg_tmem = this_Ab_tmem | (16U << 16U);
      // KKT aliases U slot
      const uint32_t this_kkt_tmem = this_U_tmem;

      // --- MMA #1: KKT = K @ K^T ---
      // Wait for TMA (K) ready AND for prev iter's U/W drained by epi.
      // epi_mbar guards the aliased U tmem cols.
      /*
      tma_mbar waits for the current chunk’s K and V loads to finish.
epi_mbar waits for the previous use of this stage to finish reading U and W from TMEM.
      
      */
      mbarrier_wait(epi_mbar + stage_id * 8, parity ^ 1);
      mbarrier_wait(tma_mbar + stage_id * 8, parity);
      // needed by ptx to order tcgen after mbarrier waits
      //   asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      tcgen05_fence_after_thread_sync();

      // only one thread issues MMA
      if (mma_warp_elected) {
        /*
        I descriptor tells the a type, b type, dtype accumulator 
        the M and N shape for this MMA. 
        */
        constexpr uint32_t kkt_idesc = make_tcgen05_idesc(BT, BT);
        /*
        (2ULL << 61ULL)  // 128B swizzle mode
        128B = 64 * 2B (bf16) elements

        we are storing in smem as boxDim = {64, BT, 2, 1};

          token 0, features   0..63  // 128B swizzle.             
          token 1, features   0..63              
          ...
          token 63, features  0..63               
          token 0, features  64..127
           token 1, features  64..127
           ...
           token 63, features  64..127
        */
        /*
        bits 32..45: stride-dimension byte offset (Sbo)
        46-48: descriptor versoin : 1 
        61-63: swizzle mode extension
        LBO is implicit for swizzled canonical layout (16 Bytes)
        SBO here is 8*128 bytes -> 8 * 64 bf16 elements. totally K has 128 colums but it is split by the 
        i loop below
        All of this can be seen in ptx docs.
        */

        constexpr uint64_t kdesc_base = (desc_encode(8 * 128) << 32ULL) 
                                      | (1ULL << 46ULL) | 
                                      (2ULL << 61ULL); 

        /*
        The table in ptx tells you 
        for .kind f16 , no .ws, dense multiplication with a and b type of f16 the k is going to be 16
        M and N can be 64. 
        So that's why weneed to divide our (64*128)*(64*128) into mmas of (64*64*16)
        */
        for (int i = 0; i < K_dim / 64; i++)
          for (int j = 0; j < 64 / 16; j++) {
            /*
            a and b are same. hence same descriptor. 
            At this point kdesc_base already tells LBO, SBO (how to read 8 x 16B slices) and swizzle
            i * BT * 128 selects one 64 feature half of k 
            j * 32 selects a k = 16 (32 bytes) portion within 
            >>4 is required because the descriptor expects the offset in 16-byte units.
            Reminder that boxdim is {64, BT, dim / 64, 1};
            Note that unlike no-swizze the ask for contiguous layout is not for 8x16B but 8 × 128B which is what we are giving
            if we needed no-swizze our smem would have to store something like {8, BT, ...} so that we have 8x16B contiguous
       
            */
            const uint64_t k_desc = kdesc_base | ((K_smem + i * BT * 128 + j * 32) >> 4);
            const int enable_input = (i > 0) || (j > 0); // should start accumulation or not
            /*
            k=16 in mma is inferred based on .kind::f16 + dense + BF16 inputs + FP32 accumulator

            Descritpor fields used: 
            bits 0–13   : start address, in 16B units
            bits 32–45  : SBO, in 16B units
            bits 46–48  : required fixed value 0b001
            bits 61–63  : swizzle mode = 128B

            I descriptor fields used: 

            (1U << 4U)                    // bits 4–5: D type = FP32
            | (1U << 7U)                    // bits 7–9: A type = BF16
            | (1U << 10U)                   // bits 10–12: B type = BF16
            | ((MMA_N >> 3U) << 17U)        // bits 17–22: N / 8
            | ((MMA_M >> 4U) << 24U);       // bits 24–28: M / 16
            tells  what MMA to perform and operands.

            This is layout F : M64 + non-.ws mode . that is how we will store output in tensor memory

            */
            tcgen05_mma(this_kkt_tmem, k_desc, k_desc, kkt_idesc, enable_input);
          }
        /*
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
    :: "r"(mbar_addr) : "memory");
          Track all prior async TCGEN operations issued by this thread. When all of them have completed, perform one mbarrier.arrive on kkt_mbar.
        */
        tcgen05_commit(kkt_mbar + stage_id * 8);
      }

      // --- MMA #2: U = Ab @ V, W = Abg @ K ---
      // Wait inv_mbar: inv has finished reading KKT AND produced Ab/Abg.
      mbarrier_wait(inv_mbar + stage_id * 8, parity);
      tcgen05_fence_after_thread_sync();

      if (mma_warp_elected) {
        // idesc: dtype, a type, b type, M, N
        constexpr uint32_t u_idesc = make_tcgen05_idesc(BT, V_dim) | (1U << 16U);
        constexpr uint32_t w_idesc = make_tcgen05_idesc(BT, K_dim) | (1U << 16U);

        constexpr uint64_t sdesc_base = (desc_encode(BT * 128) << 16ULL) // By default B is interpreted as K major. Here it is MN major 
                                      | (desc_encode(8 * 128) << 32ULL) // SBO for swizzle
                                      | (1ULL << 46ULL)  // descriptor version
                                      | (2ULL << 61ULL); // swizzle mode; 128B

        for (int i = 0; i < BT / 16; i++) {
          const uint64_t v_desc = sdesc_base | ((V_smem + i * 16 * 128) >> 4U);
          const uint64_t k_desc = sdesc_base | ((K_smem + i * 16 * 128) >> 4U);
          tcgen05_mma_tmem(this_U_tmem, this_Ab_tmem + i * 8, v_desc, u_idesc, i > 0);
          tcgen05_mma_tmem(this_W_tmem, this_Abg_tmem + i * 8, k_desc, w_idesc, i > 0);
        }
        tcgen05_commit(uw_mbar + stage_id * 8);
      }

      stage_id = (stage_id + 1) % NUM_STAGES;
      if (stage_id == 0)
        parity ^= 1;
    }
  }
  else if (warp_id >= 4) {
    // inv warps (CUDA compute)
    int tid_ = tid % 128;
    int warp_id_ = warp_id % 4;

    int stage_id = 0;
    int parity = 0;

    float *beta_smem_ptr  = reinterpret_cast<float *>(smem_ptr + (beta_smem  - smem));
    float *g_cu_smem_ptr  = reinterpret_cast<float *>(smem_ptr + (g_cu_smem  - smem));
    float *g_raw_smem_ptr = reinterpret_cast<float *>(smem_ptr + (g_raw_smem - smem));

    const float A_log_val   = -__expf(A_log_ptr[head_id]);
    const float dt_bias_val = dt_bias_ptr[head_id];

    /*
    initializes the parts of Ai_smem that must remain zero because Ai = (I + A)⁻¹ is lower triangular.
    loop of 4 
    each warp doing 4 rows. 32 threads across 4 rows. 
    8 threads on one row 
    A row is 64 bf16 elements = 128B. 

    Ai_smem: 64 rows × 64 columns

    rows  0..15  → zero all 64 columns
    rows 16..31  → zero all 64 columns
    rows 32..47  → zero all 64 columns
    rows 48..63  → not pre-zeroed

    equivalent to Ai_smem[0:48, 0:64] = 0
    */
    for (int i = 0; i < 3; i++) {
      uint32_t zeros[4] = {};
      const uint32_t row = i * 16 + warp_id_ * 4 + (lane_id / 8);
      const uint32_t col = lane_id % 8; // each is 16 byte chunk. so *8 is 128B = 64 bf16 elements. Covering all 64 cols
      // sts_b32x4_fuse is a 16-byte vector store into shared memory:
      sts_b32x4_fuse(Ai_smem + row * 128 + col * 16, zeros);
    }

    for (int global_chunk_id = bid; global_chunk_id < total_chunks; global_chunk_id += gridDim.y) {
      const int2 tmp = reinterpret_cast<const int2 *>(chunk_indices_ptr)[global_chunk_id];
      const int seq_id = tmp.x;
      const int chunk_id = tmp.y;
      const int bos = cu_seqlens_ptr[seq_id];
      const int eos = cu_seqlens_ptr[seq_id + 1];

      /*
      Stores written in phase 1
      beta_smem_ptr[tid_]  = sigmoid(b)          // shared memory
      g_cu_ptr[t, head_id] = prefix_sum(g)       // global memory
      g_raw_smem_ptr[tid_] = prefix_sum(g)       // shared memory
      g_cu_smem_ptr[tid_]  = exp(prefix_sum(g))  // shared memory
      
      */

      // -------- Phase 1: beta, g_cu --------
      {
        const int t = bos + chunk_id * BT + tid_;
        if (tid_ < BT) {
          float beta_val = 0.0f, g_val = 0.0f;

          if (t < eos) {
            // beta_val = 1.0f / (1.0f + expf(-b_val));
            // g_val = A_log_val * softplus(a_val + dt_bias_val);
            float b_val = __bfloat162float(b_ptr[t * H + head_id]);
            float a_val = __bfloat162float(a_ptr[t * H + head_id]);

            g = __frcp_rn(1.0f + __expf(-b_val));
            g_val    = A_log_val * __logf(1.0f + __expf(a_val + dt_bias_val));
          }
          

          // parallel scan g within warp
          /*
          
          
          */
          for (int i = 1; i < WARP_SIZE; i *= 2) {
            // go i positions below and read g_val
            float lower = __shfl_up_sync(0xFFFF'FFFF, g_val, i);
            if (lane_id >= i)
              g_val += lower;
          }
          // store warp sum
          if (lane_id == 31)
            g_raw_smem_ptr[warp_id_] = g_val;
          bar_sync<3>(BT);

          // add warp sum from lower warps
          for (int i = 1; i < BT / WARP_SIZE; i++)
            if (warp_id_ >= i) g_val += g_raw_smem_ptr[i-1];
          bar_sync<3>(BT);  // prevent lower warps overwrite smem before read

          // store to gmem for H and O kernels
          if (t < eos)
            g_cu_ptr[t * H + head_id] = g_val;

          g_raw_smem_ptr[tid_] = g_val;
          g_cu_smem_ptr[tid_]  = t < eos ? __expf(g_val) : 0.0f;
        }
        // bar_sync<1>(128);  // bar.sync after kkt MMA later
      } 

      // -------- Phase 2: wait KKT, mask, write A to A_smem --------
      //Todo: read in detail the waiting logic. But the idea is to wait for KKT 
      if (warp_id_ == 0)
        mbarrier_wait(kkt_mbar + stage_id * 8, parity);
      bar_sync<1>(128);
      tcgen05_fence_after_thread_sync();

      {
        const int row0 = warp_id_ * 16 + (lane_id / 4);
        const int row1 = row0 + 8;
        const float beta0 = beta_smem_ptr[row0];  // top 8 rows (low address)
        const float beta1 = beta_smem_ptr[row1];  // bottom 8 rows (high address)
        const float g0 = g_raw_smem_ptr[row0];
        const float g1 = g_raw_smem_ptr[row1];

        for (int i = 0; i < BT / 16; i++) {
          float kkt[8];
          const uint32_t kkt_tmem_addr = U_tmem + V_dim * stage_id + i * 16;
          '''
          dissolves to tcgen05.ld.sync.aligned.16x256b.x2.b32
          .16x256b reads 16 physical TMEM lanes, with 256 bits (8 32-bit elements) per lane.
          .x2 reads two such groups, giving 16 FP32 values per TMEM lane.
          - The 32 CUDA threads collectively receive 256 FP32 values: 16 logical rows × 16 logical columns.

          Each CUDA thread gets eight FP32 values in registers.
          For i = 0, warp 4 reads logical KKT rows 0–15 and columns 0–15. Warp 5 reads rows 16–31 and those same columns, and so on.
          within that warp 
          each thread gets 2 rows and 4 columns (8 values) according to the above math. 
          thread 0 gets row 0, 8 cols 0,1,8,9

          '''
          tcgen05_ld<SHAPE::_16x256b, 2>(kkt, 0, kkt_tmem_addr);

          // strict lower and T mask
          // first 8 columns
          '''
          row > col -> keep only strickly lower triangular entries 
          bos + chunk_id * BT + col < eos discards columns beyond the sequence end.
          '''
          const int col0 = i * 16 + (lane_id % 4) * 2;
          kkt[0] = row0 > col0 + 0 && bos + chunk_id * BT + col0 + 0 < eos ? kkt[0] * beta0 * __expf(g0 - g_raw_smem_ptr[col0 + 0]) : 0.0f;
          kkt[1] = row0 > col0 + 1 && bos + chunk_id * BT + col0 + 1 < eos ? kkt[1] * beta0 * __expf(g0 - g_raw_smem_ptr[col0 + 1]) : 0.0f;
          kkt[2] = row1 > col0 + 0 && bos + chunk_id * BT + col0 + 0 < eos ? kkt[2] * beta1 * __expf(g1 - g_raw_smem_ptr[col0 + 0]) : 0.0f;
          kkt[3] = row1 > col0 + 1 && bos + chunk_id * BT + col0 + 1 < eos ? kkt[3] * beta1 * __expf(g1 - g_raw_smem_ptr[col0 + 1]) : 0.0f;

          // next 8 columns
          const int col1 = col0 + 8;
          kkt[4] = row0 > col1 + 0 && bos + chunk_id * BT + col1 + 0 < eos ? kkt[4] * beta0 * __expf(g0 - g_raw_smem_ptr[col1 + 0]) : 0.0f;
          kkt[5] = row0 > col1 + 1 && bos + chunk_id * BT + col1 + 1 < eos ? kkt[5] * beta0 * __expf(g0 - g_raw_smem_ptr[col1 + 1]) : 0.0f;
          kkt[6] = row1 > col1 + 0 && bos + chunk_id * BT + col1 + 0 < eos ? kkt[6] * beta1 * __expf(g1 - g_raw_smem_ptr[col1 + 0]) : 0.0f;
          kkt[7] = row1 > col1 + 1 && bos + chunk_id * BT + col1 + 1 < eos ? kkt[7] * beta1 * __expf(g1 - g_raw_smem_ptr[col1 + 1]) : 0.0f;

          // pack to BF16 and store to smem
          uint32_t tmp[4];
          for (int j = 0; j < 4; j++)
            tmp[j] = fp32x2_to_bf16x2_fuse(kkt[j * 2], kkt[j * 2 + 1]);

          /* 
          A_smem = smem + NUM_STAGES * STAGE_SIZE; (96 KB for V and K )
          A_smem is BT * BT 
          Each row of A contains 64 BF16 values: therefore s_row*128
          The s_col calculation selects a 16-byte chunk within that row, applying an XOR swizzle.
          
          the store command expands to stmatrix.sync.aligned.m8n8.x4.shared.b16
          this is warp collective. 
          The .x4 means four 8×8 matrices
          each warp writes the 16x16 block it calculated
          */
          // A smem layout: [BT/64, BT, 64] = [BT, 64]
          const uint32_t s_row = warp_id_ * 16 + (lane_id % 16);
          /*
          ^(lane_id % 8 does the swizzling)
          I have 16 bytes in a thread. that will be written at the below calculated column with the swizzle.
          */
          const uint32_t s_col = (i * 2 + (lane_id / 16)) ^ (lane_id % 8);
          stmatrix<4>(A_smem + s_row * 128 + s_col * 16, tmp);
        }
      }
      bar_sync<1>(128); // sync all threads

      // -------- Phase 3: Newton-Schulz inverse --------
      /*
      Both row16 and col16 can be 0, 1, 2, 3 for this kernel.
      These are the 16x16 tiles within the 64x64 matrix.
      lane 0 and 16 will cover the same row two halves. 

      */
      auto compute_offset = [&](uint32_t row16, uint32_t col16) {
        const uint32_t row = row16 * 16 + (lane_id % 16);  // valid values 0 to 63
        const uint32_t col = (col16 * 2 + (lane_id / 16)) ^ (lane_id % 8); // valid values 0 to 7
        //128 bytes because 64 bf16 values per row 
        // 16 because swizzle atomicity here is 16 byte. 8 slots
        return row * 128 + col * 16;
      };

      /*
      */
      auto set_diagonal_bf16 = [&](uint32_t *A) {
        /*
        Why only A[0] and A[3]? - work with chatgpt visualization



        */
        if (lane_id % 9 == 0) {
          /*
          & 0xFFFF0000U keeps the high BF16 and clears the low BF16.
           0x3F80U writes 1.0 into the low BF16.
          */
          A[0] = (A[0] & 0xFFFF0000U) | 0x3F80U;
          A[3] = (A[3] & 0xFFFF0000U) | 0x3F80U;
        }
        else if (lane_id % 9 == 4) {
          // preserves the low BF16 and writes 1.0 into the high BF16.
          A[0] = (A[0] & 0xFFFFU) | 0x3F800000U;
          A[3] = (A[3] & 0xFFFFU) | 0x3F800000U;
        }
      };

      uint32_t Ai[4], mma_B[4], M[4];
      float acc[8], zeros[4] = {}, Ai_f32[8];

      constexpr int NUM_NEWTON = 3;

      /*
      we have four warp_id_ : 0 to 3 . 
      we are calling the function with all diagonal blocks first.
      
      */
      const uint32_t diag_addr = A_smem + compute_offset(warp_id_, warp_id_);
      /*
      warp-level operation that loads four 8×8 BF16 matrices into registers.
      Each thread receives 8 BF16 elements, packed into four uint32_t registers (Ai[4]).
      warp 0 -> D00, warp 1 -> D11, warp 2 -> D22, warp 3 -> D33
      */
      ldmatrix<4>(Ai, diag_addr);

      /*
      Remember that each thread has four uint32_t registers, with two BF16 values packed into each register.
      0x80008000U has the sign bit set for both BF16 values.
      so we flip that sign. Making Ai = -A 
      */
      for (int i = 0; i < 4; i++) Ai[i] ^= 0x80008000U;
      /*
      Ai = I - A (just set diagonals to 1 as A is strictly lower triangular)
      */
      set_diagonal_bf16(Ai);
      /*
      conversion to float 
      Each Ai[i] contains two BF16 values.
      The helper converts them into two FP32 values:
      Ai[0] ──→ Ai_f32[0], Ai_f32[1]

      */
      for (int i = 0; i < 4; i++)
        bf16x2_to_fp32x2_fuse(Ai_f32 + i * 2, Ai[i]);

      /*
      Ai -> We loaded without transpose. M -> we are loading with transpose.
      M[4] each contains 2 registers. we are loading 4 8x8 bf16 matrices. 64 elements , 32 threads. 
      you can refer to the comments in cuda_utils.h for the behavior of ldmatrix and ldmatrix_trans.
      The idea here is to do -(I+A)
      why load again with .trans?the next mma is 
      mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32

      Operand A expects a row-major register fragment., 
      Operand B expects a column-major register fragment.
      */
      ldmatrix_trans<4>(M, diag_addr);
      set_diagonal_bf16(M);
      for (int i = 0; i < 4; i++) M[i] ^= 0x80008000U;

      /*
      Before entering the loop we already have 
      R = I - A . stored in Ai 
      M = -(I + A) . stored in M
      Update we want: 
      We want to invert B = I + A 
      If R is the exact inverse. BR = I  . Residual error, E = I - BR 
      We try to correct the error by multiplying by (I + E)
      
      
      R = R(I + E) = R(I + (I - BR)) = R(2I - BR) = 2R - RBR

      R = 2R - R(I + A)R = 2R - R(-M)R = 2R + RMR

      Why is this residual helpful? 
      New E = I - BR(I+E) = I - (I-E)(I+E) = I - (I - E^2) = E^2
      
      */
      for (int i = 0; i < NUM_NEWTON; i++) {

        /*
         store Ai to shared mem, temporarily overwriting the original diagonal block of A.
         Why save it? we are about to overwrite Ai 
        */
        stmatrix<4>(diag_addr, Ai);
        __syncwarp();

        // P = R([-(I + A)]) = Ai*M
        /*
        Why two calls? Each mma.sync.m16n8k16 produces a 16×8 result. Two calls cover the entire 16×16 result.
        The results land in acc[8], distributed across the warp, in FP32.
        */
        mma_bf16_fuse(acc + 0, Ai, M + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, M + 2, zeros);
        // Ai = P = R * (-(I + A))
        for (int j = 0; j < 4; j++)
          Ai[j] = fp32x2_to_bf16x2_fuse(acc[j * 2], acc[j * 2 + 1]);
        // Double the original R . Ai_f32 = 2*R
        for (int j = 0; j < 8; j++) Ai_f32[j] *= 2.0f;

        /*
        Reload the original Ai 
        so at this point 
        // mma_B contains the original R, Ai_f32 contains 2*R, and Ai contains -R(I+A)
        */
        ldmatrix_trans<4>(mma_B, diag_addr);

        //         // 2*R + P*R
        mma_bf16_fuse(Ai_f32 + 0, Ai, mma_B + 0, Ai_f32 + 0);
        mma_bf16_fuse(Ai_f32 + 4, Ai, mma_B + 2, Ai_f32 + 4);

        // get ready for next iteration
        for (int j = 0; j < 4; j++)
          Ai[j] = fp32x2_to_bf16x2_fuse(Ai_f32[j * 2], Ai_f32[j * 2 + 1]);
      }

      stmatrix<4>(Ai_smem + compute_offset(warp_id_, warp_id_), Ai);
      bar_sync<1>(128);

      // off-diagonal by 1
      if (warp_id_ > 0) {
        for (int i = 0; i < 4; i++) Ai[i] ^= 0x80008000U;
        ldmatrix_trans<4>(mma_B, A_smem + compute_offset(warp_id_, warp_id_ - 1));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);
        for (int i = 0; i < 4; i++)
          Ai[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);

        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(warp_id_ - 1, warp_id_ - 1));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);
        for (int i = 0; i < 4; i++)
          Ai[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);

        stmatrix<4>(Ai_smem + compute_offset(warp_id_, warp_id_ - 1), Ai);
      }
      bar_sync<1>(128);

      // off-diagonal by 2
      if (warp_id_ < 2) {
        ldmatrix<4>(Ai, A_smem + compute_offset(warp_id_ + 2, warp_id_));
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(warp_id_, warp_id_));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);

        ldmatrix<4>(Ai, A_smem + compute_offset(warp_id_ + 2, warp_id_ + 1));
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(warp_id_ + 1, warp_id_));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, acc + 0);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, acc + 4);

        for (int i = 0; i < 4; i++)
          mma_B[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);
        stmatrix<4>(Ai_smem + compute_offset(warp_id_ + 2, warp_id_), mma_B);
        __syncwarp();

        ldmatrix<4>(Ai, Ai_smem + compute_offset(warp_id_ + 2, warp_id_ + 2));
        for (int i = 0; i < 4; i++) Ai[i] ^= 0x80008000U;
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(warp_id_ + 2, warp_id_));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);
        for (int i = 0; i < 4; i++)
          mma_B[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);
        stmatrix<4>(Ai_smem + compute_offset(warp_id_ + 2, warp_id_), mma_B);
      }
      bar_sync<1>(128);

      // off-diagonal by 3
      if (warp_id_ == 0) {
        ldmatrix<4>(Ai, A_smem + compute_offset(3, 0));
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(0, 0));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);

        ldmatrix<4>(Ai, A_smem + compute_offset(3, 1));
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(1, 0));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, acc + 0);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, acc + 4);

        ldmatrix<4>(Ai, A_smem + compute_offset(3, 2));
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(2, 0));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, acc + 0);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, acc + 4);

        for (int i = 0; i < 4; i++)
          mma_B[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);
        stmatrix<4>(Ai_smem + compute_offset(3, 0), mma_B);
        __syncwarp();

        ldmatrix<4>(Ai, Ai_smem + compute_offset(3, 3));
        for (int i = 0; i < 4; i++) Ai[i] ^= 0x80008000U;
        ldmatrix_trans<4>(mma_B, Ai_smem + compute_offset(3, 0));
        mma_bf16_fuse(acc + 0, Ai, mma_B + 0, zeros);
        mma_bf16_fuse(acc + 4, Ai, mma_B + 2, zeros);
        for (int i = 0; i < 4; i++)
          mma_B[i] = fp32x2_to_bf16x2_fuse(acc[i * 2], acc[i * 2 + 1]);
        stmatrix<4>(Ai_smem + compute_offset(3, 0), mma_B);
      }

      // -------- Phase 4: Compute Ab, Abg → tmem --------
      if (warp_id_ == 3)
        mbarrier_wait(uw_mbar + stage_id * 8, parity ^ 1);
      bar_sync<1>(128);

      /*
      
      Warp 4 loads rows 0–15., 5 : 16-31, 6 : 32-47, 7 : 48-63
      The loop i = 0,1,2,3 selects columns 0–15, 16–31, 32–47 and 48–63.
      the ldmatrix we already understand and how it does 4 8x8 matrix loading
      */
      for (int i = 0; i < 64 / 16; i++) {
        uint32_t Ai2[4], Ab[4], Abg[4];
        float beta[4], g_cu[4];
        // Each thread receives eight BF16 values in Ai2[4].
        ldmatrix<4>(Ai2, Ai_smem + compute_offset(warp_id_, i));

        // load beta and g_cu values for those columns
        /*
        For example, in warp 4, lane 0, iteration 0, the thread owns:
        Ai[0,0], Ai[8,0] -> will use beta_0, g_0
        Ai[0,1], Ai[8,1] -> will use beta_1, g_1
        Ai[0,8], Ai[8,8] -> will use beta_8, g_8
        Ai[0,9], Ai[8,9] -> will use beta_9, g_9
        */
        const int col = i * 16 + (lane_id % 4) * 2;
        lds_f32x2_fuse(beta + 0, beta_smem + (col + 0) * 4); // Each lds_f32x2_fuse loads two consecutive FP32 values.
        lds_f32x2_fuse(beta + 2, beta_smem + (col + 8) * 4);
        lds_f32x2_fuse(g_cu + 0, g_cu_smem + (col + 0) * 4);
        lds_f32x2_fuse(g_cu + 2, g_cu_smem + (col + 8) * 4);

        /*
        Ab[4]: eight packed BF16 values.
        Abg[4]: another eight packed BF16 values.
        All we have done is scale them. so they continue to occupy same position as original
        */
        float tmp[8];
        for (int j = 0; j < 4; j++) {
          bf16x2_to_fp32x2_fuse(tmp + j * 2, Ai2[j]);
          tmp[j * 2 + 0] *= beta[j / 2 * 2 + 0];
          tmp[j * 2 + 1] *= beta[j / 2 * 2 + 1];
          Ab[j] = fp32x2_to_bf16x2_fuse(tmp[j * 2], tmp[j * 2 + 1]);

          tmp[j * 2 + 0] *= g_cu[j / 2 * 2 + 0];
          tmp[j * 2 + 1] *= g_cu[j / 2 * 2 + 1];
          Abg[j] = fp32x2_to_bf16x2_fuse(tmp[j * 2], tmp[j * 2 + 1]);
        }

        /*
        Each thread supplies four 32-bit registers, and the warp collectively stores 512 bytes.
        i = 0 , 1, 2, 3
        logical k cols: 0 - 15, 16 - 31, 32 - 47, 48 - 63
        tmem cols: 0 - 7, 8 - 15, 16 - 23, 24 - 31
        One 64-element BF16 row occupies 32 TMEM columns.
        Lanes are interleaved
        Lane 0-15: Ab 0-15, 16-31 : Abg 0-15
        Lane 32-47: Ab 16-31, 48-63 : Abg 16-31
        Lane 64-79: Ab 32-47, 80-95 : Abg 32-47
        Lane 80-95: Ab 48-63, 96-111 : Abg 48-63
        Lane 96-111: Ab 64-79, 112-127 : Abg 64-79
        128 lanes  fit in 64 Ab and Abg rows. 
        64 cols fit in 32 columns

        stage 0 : tmem cols 384–415
        stage 1: 416–447
        stage 2: 448–479

        Ab and Abg are 8 bf16 values across 4 registers.
        */

        const uint32_t this_Ab_tmem = Ab_tmem + (BT / 2) * stage_id + i * 8;

        /*
        equivalent instruction: tcgen05.st.sync.aligned.16x128b.x2.b32
        .16x128b: Access 16 physical TMEM lanes, 128 bits per lane
        .x2: Double the data per lane to 256 bits
        .b32: Each register supplies one 32-bit value

        From ld semantics we know 
        Ab[0]: Ab[0,0], Ab[0,1], Ab[1] = 	Ab[8,0], Ab[8,1], Ab[2] = Ab[0,8], Ab[0,9], Ab[3] = Ab[8,8], Ab[8,9]
        say for warp 4 (warp_id_ = 0)
        First instruction: stores Ab into TMEM physical lanes 0–15.
        Second instruction: stores Abg into TMEM physical lanes 16–31.
        or INV warp 5, those become physical lanes 32–47 and 48–63, and so on.


        */
        tcgen05_st<SHAPE::_16x128b, 2>(warp_id_ * 32, this_Ab_tmem, Ab);
        tcgen05_st<SHAPE::_16x128b, 2>(warp_id_ *
  }
  else {
    // epilogue warps
    int stage_id = 0;
    int parity = 0;

    for (int global_chunk_id = bid; global_chunk_id < total_chunks; global_chunk_id += gridDim.y) {
      const uint32_t this_U_tmem = U_tmem + V_dim * stage_id;

      /*
      wait for mma to finish computing current stage's u and w.
      */
      if (warp_id == 0)
        mbarrier_wait(uw_mbar + stage_id * 8, parity);
      else if (warp_id == 1) {
        if (elect_sync())
        // elected thread waits for previous TMA stores to finish reading smem.
          cp_async_bulk_wait_group_read<0>();
      }
      /*
      The 128-thread barrier makes all four epilogue warps wait for both conditions before proceeding. The fence orders their subsequent TMEM read
      */
      bar_sync<2>(128);
      tcgen05_fence_after_thread_sync();

      float u_tmp[V_dim / 2]; // 64 fp32 rgisters per lane. Across 4 warps -> 64*128 U. load from tmem.
      tcgen05_ld<SHAPE::_16x256b, V_dim / 8>(u_tmp, warp_id * 32, this_U_tmem);
      for (int i = 0; i < V_dim / 64; i++)
        for (int j = 0; j < 64 / 16; j++) {
          uint32_t tmp[4];
          for (int k = 0; k < 4; k++)
            tmp[k] = fp32x2_to_bf16x2_fuse(u_tmp[i * 32 + j * 8 + k * 2],
                                      u_tmp[i * 32 + j * 8 + k * 2 + 1]);

          const int row = warp_id * 16 + (lane_id % 16);
          const int col = (j * 2 + (lane_id / 16)) ^ (lane_id % 8);
          stmatrix<4>(U_smem + i * BT * 128 + row * 128 + col * 16, tmp);
        }

      float w_tmp[K_dim / 2];// 64 fp32 rgisters per lane
      tcgen05_ld<SHAPE::_16x256b, K_dim / 8>(w_tmp, warp_id * 32, this_U_tmem | (16U << 16U));
      tcgen05_fence_before_thread_sync();
      mbarrier_arrive(epi_mbar + stage_id * 8);
      for (int i = 0; i < K_dim / 64; i++)
        for (int j = 0; j < 64 / 16; j++) {
          uint32_t tmp[4];
          for (int k = 0; k < 4; k++)
            tmp[k] = fp32x2_to_bf16x2_fuse(w_tmp[i * 32 + j * 8 + k * 2],
                                      w_tmp[i * 32 + j * 8 + k * 2 + 1]);

          const int row = warp_id * 16 + (lane_id % 16);
          const int col = (j * 2 + (lane_id / 16)) ^ (lane_id % 8);
          stmatrix<4>(W_smem + i * BT * 128 + row * 128 + col * 16, tmp);
        }

      // send U and W from smem to gllobal memory using TMA
      bar_sync<2>(128);
      asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;");
      if (warp_id == 1 && elect_sync()) {
        tma_store_4d(&U_tmap, U_smem, 0, global_chunk_id * BT, 0, head_id);
        tma_store_4d(&W_tmap, W_smem, 0, global_chunk_id * BT, 0, head_id);
        cp_async_bulk_commit_group();
      }

      stage_id = (stage_id + 1) % NUM_STAGES;
      if (stage_id == 0)
        parity ^= 1;
    }
  }

  __syncthreads();
  if (warp_id == 0)
    tcgen05_dealloc(0, 512);
}

static
CUtensorMap encode_tma_kkt_fuse(void *ptr, uint64_t T, uint64_t H_, uint64_t dim) {
  CUtensorMap tmap;

  constexpr uint32_t rank = 4;
  uint64_t globalDim[rank] = {64, T, dim / 64, H_};
  /*
  These tensors are stored as (T, H, D), hence the strides.
  */
  uint64_t globalStrides[rank - 1] = {H_ * dim * sizeof(nv_bfloat16),
                                                                128, // 64 * 2 bytes
                                          dim * sizeof(nv_bfloat16)}; 
  uint32_t boxDim[rank] = {64, BT, dim / 64, 1};
  uint32_t elementStrides[rank] = {1, 1, 1, 1};

  cuTensorMapEncodeTiled(
    &tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, ptr,
    globalDim, globalStrides, boxDim, elementStrides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    /*
    CU_TENSOR_MAP_SWIZZLE_128B* require the bounding box inner dimension to be <= 128. (from https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TENSOR__MEMORY.html)
    uint32_t boxDim[rank] = {64, BT, dim / 64, 1};
    the last dimension is swizzled.
    */
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return tmap;
}

void kkt_inv_uw_v1(
  TensorView K,
  TensorView V, 
  TensorView U,
  TensorView W,
  TensorView A_log,
  TensorView a,
  TensorView dt_bias,
  TensorView b,
  TensorView g_cu,
  TensorView cu_seqlens,
  TensorView chunk_indices,
  TensorView total_chunks
) {
  const int T = K.size(0);

  auto K_tmap = encode_tma_kkt_fuse(K.data_ptr(), T, Hg, K_dim);
  auto V_tmap = encode_tma_kkt_fuse(V.data_ptr(), T, H, V_dim);
  auto U_tmap = encode_tma_kkt_fuse(U.data_ptr(), U.size(0), H, V_dim);
  auto W_tmap = encode_tma_kkt_fuse(W.data_ptr(), W.size(0), H, K_dim);

  auto *A_log_ptr   = reinterpret_cast<const float *>(A_log.data_ptr());
  auto *a_ptr       = reinterpret_cast<const nv_bfloat16 *>(a.data_ptr());
  auto *dt_bias_ptr = reinterpret_cast<const float *>(dt_bias.data_ptr());
  auto *b_ptr       = reinterpret_cast<const nv_bfloat16 *>(b.data_ptr());
  auto *g_cu_ptr    = reinterpret_cast<float *>(g_cu.data_ptr());
  auto *cu_seqlens_ptr    = reinterpret_cast<int64_t *>(cu_seqlens.data_ptr());
  auto *chunk_indices_ptr = reinterpret_cast<int32_t *>(chunk_indices.data_ptr());
  auto *total_chunks_ptr  = reinterpret_cast<int32_t *>(total_chunks.data_ptr());

  constexpr int NUM_STAGES = 3;
  constexpr int smem_size = NUM_STAGES * STAGE_SIZE
                          + A_size * 2 + V_size + K_size  // A, Ai, U, W
                          + 3 * BT * sizeof(float)
                          + 5 * NUM_STAGES * 8
                          + 4;

  auto kernel = kkt_inv_uw_v1_kernel_cutlass<NUM_STAGES>;
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

  const dim3 grid(H, 148 / H);
  kernel<<<grid, TB_SIZE, smem_size>>>(
    K_tmap, V_tmap, U_tmap, W_tmap,
    A_log_ptr, a_ptr, dt_bias_ptr, b_ptr,
    g_cu_ptr,
    cu_seqlens_ptr, chunk_indices_ptr, total_chunks_ptr);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kkt_inv_uw_v1, kkt_inv_uw_v1);
