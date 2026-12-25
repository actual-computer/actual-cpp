    // shared activation quantization hazards (CUDA MMQ): in-place write between
    // two MUL_MATs on the same input, and the same input consumed with mixed
    // quantized weight types. Campaign geometry (K=5120, T=512) so the CUDA
    // backend takes the plain MMQ path (ne11 >= 128, K a multiple of QK8_1_MMQ).
    test_cases.emplace_back(new test_mul_mat_shared_input_inplace(GGML_TYPE_Q8_0, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_inplace(GGML_TYPE_Q4_K, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input(1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_replay(GGML_TYPE_Q8_0, 1024, 5120, 512));
    test_cases.emplace_back(new test_mul_mat_shared_input_replay(GGML_TYPE_Q4_K, 1024, 5120, 512));
    // MMVQ (decode-path) shared activation quantization
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_input(1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_input(1024, 6144));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_exact(1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_exact(1024, 17408));
    for (int n : {6, 7, 8}) {
        test_cases.emplace_back(new test_mul_mat_id_mmvq_shared_fallback(GGML_TYPE_Q3_K, 4, 1, 512, n, 256));
    }
    test_cases.emplace_back(new test_mul_mat_id_mmvq_shared_fallback(GGML_TYPE_IQ1_M, 8, 2, 512, 16, 256));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_inplace(GGML_TYPE_Q4_K, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_inplace(GGML_TYPE_Q8_0, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_replay(GGML_TYPE_Q4_K, 1024, 5120));
    test_cases.emplace_back(new test_mul_mat_mmvq_shared_replay(GGML_TYPE_Q8_0, 1024, 5120));

    // CUDA few-row MMQ: 1 to 4 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units
    // (one unit per ring stage, which the 2-unit stages decline)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000,  8, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 6170, 13, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, 21, k));
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, 30, k));
        }
    }
    // model-sized rows, weights in a weights buffer (Q8_0: the SoA reader where the layout is on) and src1 of +1 / -1,
    // compared with the kernel-off path to fp32 rounding; every column count class and the partial groups
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL}) {
        for (int64_t n : {2, 5, 8, 9, 13, 16, 17, 21, 24, 25, 29, 32}) {
            test_cases.emplace_back(new test_mul_mat_few(type_a, 1000, n, 5120, true, true));
        }
        test_cases.emplace_back(new test_mul_mat_few(type_a, 6170, 12, 5120, true, true));
        test_cases.emplace_back(new test_mul_mat_few(type_a, 520, 6, 17408, true, true));
    }
    // Q8_0 in the GGUF layout (a compute-buffer weight is never repacked), broadcast and batched src0 / src1
    for (int64_t n : {5, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, n, 5120, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 64, 13, 4608, false, true, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K, 63,  5, 2304, false, true, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 63,  5, 4608, false, true, {3, 2}, {2, 2}));
    // the kernel's SoA Q8_0 reader against its GGUF reader, bit for bit, for 1, 2 and 3 column groups
    for (int64_t t : {2, 8, 9, 16, 17, 24, 25, 32}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, 5120, t, true));
    }
    // declined: a row length under 2048 (no route starts below it), a row that is not a whole number of ring stages,
    // more than 32 columns, one column, and the cells GB10 leaves to MMVQ / MMQ (a weight of under 256 rows, Q6_K rows
    // of 8192 values or more up to 8 columns, such Q8_0 rows from 17 columns and Q4_K rows from 25). These keep MMVQ /
    // MMQ, bit for bit.
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K,  520, 29, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K,   48,  4,  5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K,  520,  4, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0,  520, 21, 17408, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q6_K, 1000,  4, 1792, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000,  4, 1792, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000,  4, 2304, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, 12, 2304, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000, 33, 5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q8_0, 1000, 48, 5120, true));
    test_cases.emplace_back(new test_mul_mat_few(GGML_TYPE_Q4_K, 1000,  1, 5120, true));
    // the route table against its written-out list, and the two shapes the kernel declines before any shape check: an
    // F16 src1 (inside the routes case) and a weight view that is not 16-byte aligned
    test_cases.emplace_back(new test_mul_mat_few_routes());
    test_cases.emplace_back(new test_mul_mat_few_unaligned_view(1000,  4, 5120));
    test_cases.emplace_back(new test_mul_mat_few_unaligned_view(1000, 13, 5120));
    // MUL_MAT_ID gate and up with the GLU in the few-row kernel: per-token and broadcast input, 12 and 32 tokens
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU,     12, 128, 2048, 16, 4, false));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU,     12, 128, 2048, 16, 4, true));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q8_0, GGML_GLU_OP_GEGLU,      32, 128, 2048, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q6_K, GGML_GLU_OP_SWIGLU_OAI, 12, 128, 2048, 16, 4, true));
    // the src1 image of a few-row batch is shared by the mat-muls of one input with the same layout, and is neither kept
    // across an in-graph write into the input nor across graph evaluations
    for (int64_t t : {4, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 1000, 5120, t));
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, 1000, 5120, t));
        test_cases.emplace_back(new test_mul_mat_few_shared(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 1000, 5120, t));
        for (ggml_type type_w : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat_shared_input_inplace(type_w, 1024, 5120, t));
            test_cases.emplace_back(new test_mul_mat_shared_input_replay(type_w, 1024, 5120, t));
        }
    }

    // Q8_0 SoA layout (CUDA sm_120 and GB10 by default; not supported elsewhere): bitwise
    // A/B of the SoA readers against the GGUF readers (t 1..8 MMVQ, 9/512 MMQ; K 256 is the
    // smallest eligible K, 5120 a production shape).
    for (int64_t t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 512}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, 256, t));
        // 4864 = 19 units of 256: a row length few-row MMQ declines up to 16 rows, so MMVQ and MMQ keep these cases
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_bitwise(1024, t > 1 && t <= 9 ? 4864 : 5120, t));
    }
    // SoA GEMM at the Qwen3.8 Q8_0 shapes, the split-K shape n = 1024 and sliced batches
    // (3072 = 2048 + a 1024 tail); t = 2049 pads its 1-token tail on GB10 and reads through SoA MMQ on sm_120.
    // A planted-bug build (-DGGML_CUDA_SOA_GEMM_PLANT=1) must fail every GEMM case.
    for (int64_t t : {2048, 4096}) {
        for (int64_t nk : {5120, 17408}) {
            test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(nk, 5120, t));
        }
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 6144, t));
    }
    for (int64_t t : {2048, 3072}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, 3072));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, 2049));
    // ragged and short batches: GEMM on GB10 at or above its minimum (padded to whole token tiles), SoA MMQ elsewhere
    for (int64_t t : {64, 255, 256, 300, 1000, 2044, 3000}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(5120, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, 700));
    // actual-server's 2044-token chunk on the Qwen3.8 ffn_up/gate shape (GEMM on GB10) and on a 1024-row K/V projection
    // (SoA MMQ on GB10, below its 2048-token minimum for narrow weights)
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(17408, 5120, 2044));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(1024, 5120, 2044));
    // the shared X cache at ragged batches (t = 3000 is sliced and bypasses it)
    for (int64_t t : {300, 1000, 2044, 3000}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_shared_x(5120, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(1024, 5120));
    // a 2044-token batch (actual-server's last prompt chunk) against the same rows of a 2048-token batch
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(5120, 5120, 2048, 4));
    // a 4044-token batch: a 2048 slice and a ragged 1996-token tail, split-K (n = 1024) through the padded fold
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_batch_invariance(1024, 5120, 4096, 52));
    for (int64_t t : {1, 4, 2044, 2048, 3072, 4096}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 4096, t));
    }
    for (int64_t t : {2048, 3072, 4096}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 4096, t, true));
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn_exact(2048, 4096, t));
    }
    // fused-gate MMQ on 188 SMs (RTX PRO 6000) and plain MMQ on 70 (RTX PRO 4000), then the other way round (the
    // t = 2044 case above takes it on 70 and 188 but not on 170, see mmq_fusion_fills_waves)
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 12032, 64));
    test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(2048, 8960, 64));
    // ring routing (GB10, sm_120): 2049 and 2100 are a 2048 slice plus a 128-token padded tail slice that keeps the barrier
    // loop on both; 3072 is two ring slices; 900 pads to 1024 (Q8_0 GB10); 300 pads to 384 (Q4_K: below GB10's 512);
    // 2304 has a 256-token tail (a ring slice on sm_120 only); n = 1024 runs split-K. On sm_120 the SoA GEMM takes only
    // whole-tile batches of >= 2048 tokens and the int8 Q4_K GEMM only whole 2048-token slices (-1 = not taken there).
    for (auto [n, t, rings, rings_sm120] : std::vector<std::array<int64_t, 4>>{
             { 5120, 2048, 1, 1 }, { 5120, 2049, 1, -1 }, { 5120, 3072, 2, 2 }, { 5120, 900, 1, -1 }, { 5120, 768, 0, -1 },
             { 1024, 3072, 2, 2 }, { 5120, 2176, 1, 1 }, { 5120, 2304, 1, 2 } }) {
        test_cases.emplace_back(new test_mul_mat_gemm_ring(GGML_TYPE_Q8_0, n, 5120, t, rings, rings_sm120));
    }
    for (auto [n, t, rings, rings_sm120] : std::vector<std::array<int64_t, 4>>{
             { 2048, 2048, 1, 1 }, { 2048, 2100, 1, -1 }, { 2048, 512, 1, -1 }, { 2048, 300, 0, -1 }, { 5120, 3072, 2, -1 },
             { 2048, 256, 0, -1 }, { 2048, 4096, 2, 2 } }) {
        test_cases.emplace_back(new test_mul_mat_gemm_ring(GGML_TYPE_Q4_K, n, 5120, t, rings, rings_sm120));
    }
    // int8 Q4_K GEMM (GB10 and sm_120 default): plain, ragged (2044, 2100, 3000: padded tail slice), 2 and 3 slices,
    // split-K (k = 17408 at n = 2048), and the FFN arm with Q4_K and Q6_K ffn_down. On sm_120 only the multiples of
    // 2048 take it; every other batch must stay off it (a 3000-token batch's 952-token tail keeps master's route).
    for (int64_t t : {256, 300, 1000, 2044, 2048, 2100, 3000, 4096, 6144}) {
        test_cases.emplace_back(new test_mul_mat_q4k_gemm(2048, 5120, t));
    }
    test_cases.emplace_back(new test_mul_mat_q4k_gemm(2048, 17408, 2048));
    test_cases.emplace_back(new test_mul_mat_q4k_gemm(5120, 6144, 2048));
    for (ggml_type dt : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int64_t t : {512, 700, 2044, 2048, 3072, 4096}) {
            test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, t, dt));
        }
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, 2048, dt, true));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 4096, 3000, dt, true));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn_exact(2048, 4096, 3072, dt));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn_exact(2048, 4096, 4096, dt));
    }
    // gate/up narrower than 2048 rows still take the dual tile (no row floor there; faster than master's route)
    for (int64_t t : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, 1536, t, GGML_TYPE_Q4_K));
    }
    for (int64_t t : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat_q4k_view(2048, 5120, t));
    }
    test_cases.emplace_back(new test_get_rows_q8_0_soa());
    test_cases.emplace_back(new test_q8_0_soa_tensor_io());
    // CUDA-graph interactions of the SoA layout: replay across a weight layout change
    // (partial and full rewrite) and a repack refused during capture. Both need
    // GGML_CUDA_GRAPHS=ON builds; on the GPU host they run with the SoA subset.
    test_cases.emplace_back(new test_q8_0_soa_graph_replay());
    test_cases.emplace_back(new test_q8_0_soa_capture_refusal());

    // decode-stack mmvq regressions (Q4_K/Q6_K/Q8_0 mul_mat_vector_q, n <= 8):
    // - odd weight-row counts m in {33, 129} so the last CUDA block has
    //   inactive rows whose weight reads must be bounded (96987e458)
    // - k with a tail vs the 512-element MATRIX_ROW_PADDING of the quantized
    //   activation row: Q4_K/Q6_K need k % 256 == 0 (256 and 768), Q8_0 allows
    //   any k % 32 == 0 (256+32 and 512+32)
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        const std::vector<int64_t> ks = type_w == GGML_TYPE_Q8_0
            ? std::vector<int64_t>({256 + 32, 2*256 + 32})
            : std::vector<int64_t>({1*256, 3*256});
        for (int64_t n : {1, 3, 8}) {
            for (int64_t m : {33, 129}) {
                for (int64_t k : ks) {
                    test_cases.emplace_back(new test_mul_mat(type_w, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
                }
            }
        }
    }

    // adjacent Q4_K matvec pair on one src1 (activation reuse), and the
    // in-place src1 overwrite variant that must not reuse the stale activation
    test_cases.emplace_back(new test_mul_mat_vec_pair(1*256, 129, 0));
    test_cases.emplace_back(new test_mul_mat_vec_pair(1*256, 129, 1));
    test_cases.emplace_back(new test_mul_mat_vec_pair(5120, 129, 0));
    test_cases.emplace_back(new test_mul_mat_vec_pair(5120, 129, 1));
