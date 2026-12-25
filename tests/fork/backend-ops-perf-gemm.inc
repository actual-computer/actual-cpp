    // Qwen3.8-27B Q4_K_M projections at a 2048-token ubatch: ffn gate/up, ffn_down (Q4_K and Q6_K), qkv
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 17408, 2048,  5120, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,  5120, 2048, 17408, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32,  5120, 2048, 17408, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 10240, 2048,  5120, {1, 1}, {1, 1}));

    for (int bs : {6, 7}) {
        for (ggml_type type_a : all_types) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, bs, 14336, {1, 1}, {1, 1}));
        }
    }

    // Qwen3.8-27B Q8_0 prefill projections (gate/up, down, qkv, o)
    for (int bs : {32, 64, 128, 256, 512, 2048}) {
        for (auto [m, k] : std::vector<std::pair<int, int>>{{17408, 5120}, {5120, 17408}, {10240, 5120}, {5120, 6144}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, m, bs, k, {1, 1}, {1, 1}));
        }
    }

    // Qwen3.8-27B Q8_0 projections on the SoA layout (CUDA GB10 by default) across prompt-chunk sizes: attn_gate,
    // attn_k/v, attn_output/ssm_out, attn_q, attn_qkv and the FFN block. GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11 picks
    // the SoA GEMM or the SoA MMQ reader, which is how the GB10 minimum batch was measured.
    for (int64_t t : {256, 512, 768, 1024, 1536, 2044, 2048, 3072, 4096}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{6144, 5120}, {1024, 5120}, {5120, 6144}, {12288, 5120}, {10240, 5120}}) {
            test_cases.emplace_back(new test_mul_mat_q8_0_soa_gemm(nk.first, nk.second, t));
        }
        test_cases.emplace_back(new test_mul_mat_q8_0_soa_ffn(5120, 17408, t));
    }
    // Qwen3.8-27B Q4_K_M projections and FFN blocks for the int8 Q4_K GEMM crossover: the GB10 default with
    // GGML_CUDA_Q4K_SOA_MIN_NE11=128 against GGML_CUDA_Q4K_SOA=0 (MMQ below 2048 tokens, kqf16 from 2048).
    for (int64_t t : {256, 512, 768, 1024, 1536, 2044, 2048}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{6144, 5120}, {5120, 6144}, {12288, 5120}, {10240, 5120}, {5120, 17408}}) {
            test_cases.emplace_back(new test_mul_mat_q4k_gemm(nk.first, nk.second, t));
        }
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(5120, 17408, t, GGML_TYPE_Q4_K));
        test_cases.emplace_back(new test_mul_mat_q4k_ffn(5120, 17408, t, GGML_TYPE_Q6_K));
    }
    // Qwen3.8-27B Q4_K_M Q6_K weights (ffn_down, attn_qkv, attn_v) across prompt-chunk sizes
    for (int64_t t : {256, 300, 512, 768, 1024, 1536, 2044, 2048}) {
        for (auto nk : std::vector<std::pair<int64_t, int64_t>>{{5120, 17408}, {10240, 5120}, {1024, 5120}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, nk.first, t, nk.second, {1, 1}, {1, 1}));
        }
    }
    // FFN blocks narrower than 2048 rows: the dual tile against GGML_CUDA_Q4K_SOA=0
    for (int64_t t : {512, 2048}) {
        for (int64_t n_ff : {1024, 1536}) {
            test_cases.emplace_back(new test_mul_mat_q4k_ffn(2048, n_ff, t, GGML_TYPE_Q4_K));
        }
    }
