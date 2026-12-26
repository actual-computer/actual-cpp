    // MUL_MAT_ID gate and up with the GLU in the few-row kernel: per-token and broadcast input, 12 and 32 tokens
    // short rows first: the kernel's shared memory limit, set by its first launch, must also hold for the longer rows
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_few_glu(type, GGML_GLU_OP_SWIGLU, 12, 128, 256, 16, 4, false));
    }
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU,     12, 128, 2048, 16, 4, false));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU,     12, 128, 2048, 16, 4, true));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q8_0, GGML_GLU_OP_GEGLU,      32, 128, 2048, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_Q6_K, GGML_GLU_OP_SWIGLU_OAI, 12, 128, 2048, 16, 4, true));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_MXFP4, GGML_GLU_OP_SWIGLU_OAI, 12, 128, 2048, 16, 4, true));
    test_cases.emplace_back(new test_mul_mat_id_few_glu(GGML_TYPE_MXFP4, GGML_GLU_OP_SWIGLU_OAI, 32, 128, 2048, 16, 8, false));

    for (int64_t cols : {64, 128, 256}) {
        for (int64_t tokens : {31, 32, 128}) {
            test_cases.emplace_back(new test_rms_silu_projection(cols, tokens, 0));
        }
    }
    for (int mode = 1; mode <= 12; ++mode) {
        test_cases.emplace_back(new test_rms_silu_projection(128, 128, mode));
    }
    for (int64_t cols : {512, 1023, 1024, 5120}) {
        for (int64_t rows : {127, 128, 512}) {
            test_cases.emplace_back(new test_residual_rms_mul(cols, rows, 0));
        }
    }
    for (int mode : {1, 2, 3, 4, 5, 6}) {
        test_cases.emplace_back(new test_residual_rms_mul(5120, 128, mode));
    }
    for (int mode : {0, 1, 2, 3, 4}) {
        test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 256, mode));
    }
    for (int64_t n : {1, 127, 129, 512}) {
        test_cases.emplace_back(new test_q8_swiglu_mmq(129, n, 288, 0));
    }
    for (int mode = 0; mode < 4; ++mode) {
        test_cases.emplace_back(new test_q8_mmq_pair(129, 128, 288, mode));
    }
    for (int64_t n : {1, 127, 129, 512}) {
        test_cases.emplace_back(new test_q8_mmq_pair(128, n, 256, 0));
    }
    test_cases.emplace_back(new test_q8_mmq_pair(128, 128, 5120, 0));
    for (int64_t m : {48, 64, 65}) {
        test_cases.emplace_back(new test_q8_mmq_pair(m, 128, 256, 0));
        test_cases.emplace_back(new test_q8_swiglu_mmq(m, 128, 256, 0));
    }
    for (int64_t n : {127, 129}) {
        test_cases.emplace_back(new test_q8_mmq_pair(48, n, 288, 0));
        test_cases.emplace_back(new test_q8_swiglu_mmq(48, n, 288, 0));
    }
    test_cases.emplace_back(new test_q8_mmq_pair(48, 512, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(48, 512, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 5120, 0));
    test_cases.emplace_back(new test_q8_swiglu_mmq(128, 128, 256, 0, GGML_TYPE_Q4_0));
    // GB10 prefill activation-format fusions, exact against the unfused chain
    test_cases.emplace_back(new test_pf_shared_f16(512, 1024, 2048));
    test_cases.emplace_back(new test_pf_shared_f16(512, 1024, 2085));
    test_cases.emplace_back(new test_pf_norm_f16(512, 1024, 2048));
    test_cases.emplace_back(new test_pf_norm_f16(512, 1024, 2085));
    test_cases.emplace_back(new test_pf_norm_f16(512, 5120, 2048));
    for (int64_t t : {512, 2044, 2048}) {
        test_cases.emplace_back(new test_pf_norm_soa(2048, 2048, t, false));
        test_cases.emplace_back(new test_pf_norm_soa(2048, 2048, t, true));
        test_cases.emplace_back(new test_pf_norm_q4k(2048, 2048, t, false));
        test_cases.emplace_back(new test_pf_norm_q4k(2048, 2048, t, true));
        test_cases.emplace_back(new test_pf_soa_foreign_entry(2048, 2048, t));
        test_cases.emplace_back(new test_pf_norm_f16_q4k(2048, 2048, t));
        for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
            for (int64_t ns : {48, 1024}) {
                if (ns == 1024 && t == 2048) {
                    continue; // 1024-row weights leave MMQ at 2048 tokens
                }
                test_cases.emplace_back(new test_pf_mmq_ximage(type, 2048, ns, 2048, t));
            }
        }
    }
    for (ggml_type type_down : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        // T = 128 and 144 tiles (plain on 48 SMs), a token tail, a reader outside the chain, and n_ff = 1024 at
        // T = 64 (stream-K unfused on 48 SMs: no fusion)
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2048, false, 1));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2085, false, 1));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 2048, 2048, true, 0));
        test_cases.emplace_back(new test_kqf16_ffn_exact(type_down, 1024, 1024, 2048, false, 0));
    }
    // Qwen3.8-27B FFN shape
    test_cases.emplace_back(new test_kqf16_ffn_exact(GGML_TYPE_Q6_K, 5120, 17408, 2048, false, 1));
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        test_cases.emplace_back(new test_rms_silu_projection_exact(type_w, 2048));
    }
    for (int64_t cols : {128, 1024, 1025}) {
        test_cases.emplace_back(new test_rms_sigmoid_gate_exact(cols, 31));
        test_cases.emplace_back(new test_rms_sigmoid_gate_exact(cols, 31, true));
    }
    for (int64_t t : {2048, 2085}) {
        test_cases.emplace_back(new test_pf_silu_emit(GGML_TYPE_Q4_K, t));
    }
    test_cases.emplace_back(new test_pf_silu_emit(GGML_TYPE_Q8_0, 2048));
    // sm_120 K-quant ne11 >= 2048: swiglu written in f16 into the cuBLAS src1 (mode 3 has two consumers, 2047 stays on MMQ)
    for (ggml_type type_w : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int mode : {0, 1, 2, 3, 4}) {
            test_cases.emplace_back(new test_q8_swiglu_mmq(128, 2048, 256, mode, type_w));
        }
        test_cases.emplace_back(new test_q8_swiglu_mmq(128, 2047, 256, 0, type_w));
    }
