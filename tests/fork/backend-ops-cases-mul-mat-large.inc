    // sm_120 ne11 >= 2048 K-quant route (the fused kernel by default, dequant + f16 cuBLAS with
    // GGML_CUDA_Q4K_F16_FUSED=0) and the GB10 one (the fused kernel by default, MMQ with GGML_CUDA_Q4K_F16_FUSED=0).
    // The fused kernel tiles 256 tokens x 128 weight rows and uses stream-K when the T tiles leave a last wave under
    // half full: T > n_sm and 0 < T % n_sm < n_sm / 2. Comments give the mode on 188 SMs (RTX PRO 6000) and on 70.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        // T = 32: plain
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 512, 2048, 1024, {1, 1}, {1, 1}));
        // ragged token count, T = 54: plain for Q4_K; Q6_K is declined (k / 256 % 4 != 0): dequant + cuBLAS on
        // sm_120, MMQ on GB10
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 768, 2085, 512, {1, 1}, {1, 1}));
        // m % 128 != 0: declined (dequant + cuBLAS on sm_120, MMQ on GB10)
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 320, 2048, 512, {1, 1}, {1, 1}));
        // ragged token count, T = 288: plain on 188 SMs (288 % 188 = 100), stream-K on 70
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, 2085, 1024, {1, 1}, {1, 1}));
        // T = 224 and T = 384: stream-K on both 188 and 70 SMs
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3584, 2048, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6144, 2048, 2048, {1, 1}, {1, 1}));
        // exact decode check (test_mul_mat_kq_exact): plain (T = 36), and stream-K on 188 and 70 SMs (T = 224)
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 512, 2085, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 3584, 2048, 1024));
        // GB10 and sm_120 route (test_mul_mat_kq_route): taken by the fused kernel, then declined by precision, weight rows,
        // activation batches and activation layout
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, false, false, true));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, true,  false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 320, 2048, 1024, 1, false, false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 256, 2048, 1024, 2, false, false, false));
        test_cases.emplace_back(new test_mul_mat_kq_route(type_a, 512, 2048, 1024, 1, false, true,  false));
    }
    // Q6_K with K % 1024 != 0 (Qwen2.5-7B attn_v, K = 3584): declined; Q4_K takes the same shape
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 512, 2048, 3584, 1, false, false, false));
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q4_K, 512, 2048, 3584, 1, false, false, true));
    // GB10 Q6_K below 2048 tokens (kqf16_gb10_min_ne11): 2048+ weight rows take the fused GEMM from 256 tokens (one
    // tile column at 256, ragged tails, stream-K at 10240 x 512: T = 160 on GB10's 48 SMs), 1024-row weights from 1536;
    // sm_120 keeps MMQ there. Exact decode checks at 1024 and a ragged 1100 tokens.
    for (int64_t n : {255, 256, 300, 512, 700, 1100, 2044}) {
        test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 2048, n, 1024, n >= 256, false));
    }
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 10240, 512, 1024, true, false));
    for (int64_t n : {512, 1535, 1536, 2044}) {
        test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q6_K, 1024, n, 1024, n >= 1536, false));
    }
    // Q4_K keeps its 2048-token minimum (1024 rows: not the int8 Q4_K GEMM's either)
    test_cases.emplace_back(new test_mul_mat_kq_route(GGML_TYPE_Q4_K, 1024, 512, 1024, false, false));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q6_K, 2048, 1100, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q6_K, 2048, 1024, 1024));
    for (int m : {16, 32, 48, 64, 65}) {
        for (int n : {127, 128, 129, 512}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, n, 256, {1, 1}, {1, 1}));
        }
    }
    for (int n : {512, 2048}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 48, n, 5120, {1, 1}, {1, 1}));
    }
    // Metal int8 Q8_0 GEMM: fused gate/up + swiglu + ffn_down quantization (token tails, both node orders, exactness)
    for (int t : {64, 200, 2048}) {
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, t, 0));
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, t, 2));
    }
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, 200, 1));
    // n_ff = n_embd/4 (a 2048 -> 512 shared expert): the int8 image of x and its scales exceed the swiglu tensor
    for (int t : {128, 2048}) {
        test_cases.emplace_back(new test_q8_0_ffn_swiglu(2048, 512, t, 3));
    }
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(1024, 2048, 200, 4));
    test_cases.emplace_back(new test_q8_0_ffn_swiglu(5120, 17408, 128, 2));
    // Metal int8 Q8_0 GEMM (GGML_METAL_Q8_0_INT8): token tails, long K, the 64-row granularity
    for (int n : {64, 67, 200}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 192, n, 17408, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 320, 2048, 1024, {1, 1}, {1, 1}));
    // zero / outlier / tiny activation blocks in a row-padded src1, two mul_mats sharing inputs (concurrent
    // encoding, scratch reuse), and a strided src1
    for (int mode : {0, 1}) {
        test_cases.emplace_back(new test_mul_mat_q8_0_blocks(128, 200, 1024, 256, mode));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 2));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280, 1));
    // Metal Q4_K/Q6_K tensor GEMM (GGML_METAL_Q4K_TENSOR): token tails (64, 67, 200), long K, 64-row granularity,
    // a row-padded src1 (k_v), and its exactness against kernel_mul_mm (decode: one-hot b; activations: general b)
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int n : {64, 67, 200}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 192, n, 17408, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 320, 2048, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 128, 256, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280, 1));
        test_cases.emplace_back(new test_mul_mat_kq_exact(type_a, 192, 512, 512));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 192, 200, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 512, 2085, 1024));
        // 17-64 tokens: the 32- and 64-token tiles (GGML_METAL_Q4KT_MIN_NE11)
        for (int64_t n : {17, 32, 33, 48, 64}) {
            test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 192, n, 1024));
        }
        // weight rows not a multiple of 64 (the GDN alpha/beta projections: 48), below 64 tokens only
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 48, 32, 1024));
        test_cases.emplace_back(new test_mul_mat_kq_paths(type_a, 80, 48, 1024));
    }
    // Metal Q8_0 tensor GEMM (GGML_METAL_Q8_0_TENSOR): the Q8_0 shapes above (token tails at K = 17408, 320 rows,
    // the row-padded src1) plus its exactness against kernel_mul_mm, with K = 96 and 160 (not a multiple of 64:
    // never the int8 path) and a 2085-token tail
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 192, 512, 512));
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 128, 200, 96));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 192, 200, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 512, 2085, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 128, 200, 160));
    for (int64_t n : {17, 32, 33, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 192, n, 1024));
    }
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 48, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_kq_paths(GGML_TYPE_Q8_0, 80, 48, 1024));
    // K = 32: master never runs kernel_mul_mm below K = 64, so the tensor GEMM must not take it either
    test_cases.emplace_back(new test_mul_mat_kq_exact(GGML_TYPE_Q8_0, 128, 64, 32));
    // f32 output larger than 2 GiB (262144 x 2176): Q8_0 tensor GEMM tile stores past 2 GiB must not wrap
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 262144, 2176, 256, {1, 1}, {1, 1}));


    // K not a multiple of 32
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));
