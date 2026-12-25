    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 128, 1, 1, false, false, false, false, false, false, -20.0f, GGML_TYPE_F32, /*misaligned_state=*/true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 200, 2, 2, false, false, false, false, false, false, -20.0f, GGML_TYPE_F32, /*misaligned_state=*/true));
    // the 128-token chunk boundary (127/128/129) and decode sizes (1/5), single- and multi-sequence
    for (int64_t n_tokens : {1, 5, 127, 128, 129}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 2));
    }

    // decode-stack whole-graph cases: reproduce the Qwen3.8 model op chains (GET_ROWS state
    // gather + cache write-back, conv-state CONCAT + snapshot CPYs, decay-gate
    // ADD->SOFTPLUS->MUL) so the PR's CUDA fusion matchers fire in CI. The written-back
    // state/cache tensors are compared as outputs. Multi-sequence conv-state variants exercise
    // that matcher's refusal (the conv-state fusion is single-sequence only).
    // conv-state: snapshot window starts (n_t=1) and full window (n_t=4 == d_conv)
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 4, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 2048, 1, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 1, 2));    // refusal: n_seqs=2
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 1, 1, /*n_snap=*/2)); // rollback snapshots
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 1, 1, 1, /*fuse_bias=*/true));
    // prefill shapes: the Metal backend reads the concat sources directly (token tails, 2 seqs, odd channel tiles)
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024,   64, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1028,   77, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024,  100, 2));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024,   64, 1, /*n_snap=*/3));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024,   33, 1, 1, /*fuse_bias=*/true));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 10240, 512, 1));
    // prefill conv-state kernel: one partial token tile, many tiles with a ragged tail and rollback snapshots
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024,   31, 1));
    test_cases.emplace_back(new test_ssm_conv_state_chain(4, 10240, 2050, 1, /*n_snap=*/3));
    // output on x's memory, and the twins without the alias
    for (bool fuse_bias : { false, true }) {
        test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 100, 1, 1, fuse_bias, /*alias_out=*/false));
        test_cases.emplace_back(new test_ssm_conv_state_chain(4, 1024, 100, 1, 1, fuse_bias, /*alias_out=*/true));
    }
    // the same chain compared bitwise against the backend's own unfused path (prefill, token tails, odd channel
    // tiles, multiple sequences, snapshots), with qkv rewritten after the concat, and per-node graphs
    for (int64_t n_seqs : { 1, 3 }) {
        test_cases.emplace_back(new test_conv_chain_exact(1024,    64, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(1028,    77, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(10240,  130, n_seqs, 3));
        test_cases.emplace_back(new test_conv_chain_exact(1024,    31, n_seqs));
        test_cases.emplace_back(new test_conv_chain_exact(1024,   512, n_seqs, 1, /*clobber=*/true));
        test_cases.emplace_back(new test_conv_chain_exact(1024,    64, n_seqs, 1, false, /*per_node=*/true));
    }
    test_cases.emplace_back(new test_conv_chain_exact(10240, 2048, 1));
    // conv followed by a bias ADD (Mamba-1/2, Jamba, Falcon-H1, Granite-4-H, Nemotron-H) or a reshape (Kimi-Linear)
    // before the SILU: the conv runs without the fused SILU. Mamba-1 d_inner, Mamba-2 d_inner + 2*n_group*d_state.
    for (int64_t n_seqs : { 1, 3 }) {
        test_cases.emplace_back(new test_conv_chain_exact(1536,    64, n_seqs, 1, false, false, /*post=*/1));
        test_cases.emplace_back(new test_conv_chain_exact(3328,    77, n_seqs, 3, false, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(5120,   130, n_seqs, 1, false, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(1028,   512, n_seqs, 1, /*clobber=*/true, false, 1));
        test_cases.emplace_back(new test_conv_chain_exact(1536,    64, n_seqs, 1, false, /*per_node=*/true, 1));
        test_cases.emplace_back(new test_conv_chain_exact(4096,    77, n_seqs, 3, false, false, /*post=*/2));
    }
    test_cases.emplace_back(new test_conv_chain_exact(10240, 2048, 1, 1, false, false, 1));
    // snapshot views with the sequences folded into dim 1
    test_cases.emplace_back(new test_conv_chain_exact(1024,    64, 3, 1, false, false, 0, /*fold=*/true));
    // decay gate: Qwen3.8 shape (48 v-heads) and refusal (softplus with a second consumer)
    test_cases.emplace_back(new test_add_softplus_mul(48, 1, 1));
    test_cases.emplace_back(new test_add_softplus_mul(48, 4, 2));
    test_cases.emplace_back(new test_add_softplus_mul(48, 1, 1, /*refusal=*/true));
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32}) {
        for (int64_t lead : {1, 3, 31, 32, 33}) {
            test_cases.emplace_back(new test_concat(type, {lead, 37, 2, 3}, 35, 0, 16));
        }
    }
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 2, 256, 256}, 5, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 5120, 1, 1}, 512, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 513, 2, 1}, 65, 0, 17));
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
    for (int tokens : {127, 128, 129, 200, 513}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, tokens, 1));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 300, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128, 300, 1, 1, false, false));
    test_cases.emplace_back(new test_gdn_extreme_gate(false));
    test_cases.emplace_back(new test_gdn_extreme_gate(true));
    test_cases.emplace_back(new test_gdn_extreme_gate(false, 300, 2));
    test_cases.emplace_back(new test_gdn_extreme_gate(true, 129, 2));
