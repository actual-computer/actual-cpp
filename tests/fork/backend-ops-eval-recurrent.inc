    // rows that do not fill the 32-channel threadgroups of the Metal kernel
    for (int64_t d_conv : {2, 3, 4, 7, 9}) {
        for (int64_t d_inner: {1, 31, 32, 33}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }
    // decode-stack: conv-state snapshot (register-resident, ssm_conv_state_f32) boundary
    // positions with two sequences (commit 37b894dc0): first token of the conv window
    // (n_tokens=1) and a full snapshot window (n_tokens=4 == d_conv)
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4, 1024, 2, 1}, {4, 1024, 1, 1})); // snapshot window start, 2 seqs
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {7, 1024, 2, 1}, {4, 1024, 1, 1})); // full snapshot window (n_t=4), 2 seqs

    for (int64_t n_tokens : { 1, 63, 64, 65, 512 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 2, 2, true));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 65, 2, 2, true, false));
    // head size 128 runs the Metal row-blocked kernel (4 rows per simdgroup, 4-token load blocks): token counts
    // off the 4-token block, odd head counts, v_repeat, and the KDA vector gate
    for (int64_t n_tokens : { 1, 3, 5, 67 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 1));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 2, 3, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 1, 128, n_tokens, 1, 1, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, n_tokens, 2, 3, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, true, true));
    }

    // fork: more shapes for the tensor-core prefill kernel; misaligned v and state rows keep the shared-state twin
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 48, 128, 2048, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 48, 128, 2047, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   77, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4100, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net_misaligned(16, 128, 130, 1, 3, false, true));
    test_cases.emplace_back(new test_gated_delta_net_misaligned(16, 128, 130, 2, 3, true, true));

    test_cases.emplace_back(new test_gated_delta_net_misaligned(4, 128, 128, 1, 1, true, false));
    test_cases.emplace_back(new test_gated_delta_net_misaligned(4, 128, 200, 2, 2, true, false));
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
