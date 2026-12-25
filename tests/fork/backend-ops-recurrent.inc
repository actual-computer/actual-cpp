// the v or state rows start 4 bytes past a 16-byte boundary (no 16-byte row copies)
struct test_gated_delta_net_misaligned : public test_gated_delta_net {
    const bool misaligned_state;
    const bool misaligned_v;

    test_gated_delta_net_misaligned(int64_t head_count, int64_t head_size, int64_t n_seq_tokens, int64_t n_seqs, int v_repeat,
            bool misaligned_state, bool misaligned_v)
        : test_gated_delta_net(GGML_TYPE_F32, head_count, head_size, n_seq_tokens, n_seqs, v_repeat),
          misaligned_state(misaligned_state), misaligned_v(misaligned_v) {}

    std::string vars() override {
        return test_gated_delta_net::vars() + "," + VARS_TO_STR2(misaligned_state, misaligned_v);
    }

    ggml_tensor * new_tensor(ggml_context * ctx, bool misaligned, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        if (!misaligned) {
            return ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        }
        const size_t  row_bytes = ne0 * ggml_type_size(type);
        ggml_tensor * storage   = ggml_new_tensor_1d(ctx, type, ne0 * ne1 * ne2 * ne3 + 1);
        return ggml_view_4d(ctx, storage, ne0, ne1, ne2, ne3, row_bytes, row_bytes * ne1, row_bytes * ne1 * ne2, ggml_type_size(type));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t v_heads = head_count * v_repeat;
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
        ggml_tensor * v     = new_tensor(ctx, misaligned_v, head_size, v_heads, n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, 1, v_heads, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, v_heads, n_seq_tokens, n_seqs);
        ggml_tensor * state = new_tensor(ctx, misaligned_state, head_size, head_size, v_heads, n_seqs);
        ggml_set_name(q,     "q");
        ggml_set_name(k,     "k");
        ggml_set_name(v,     "v");
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    }
};

struct test_gdn_extreme_gate : public test_gated_delta_net {
    const bool mixed;
    explicit test_gdn_extreme_gate(bool mixed, int64_t tokens = 128, int64_t sequences = 1)
        : test_gated_delta_net(GGML_TYPE_F32, 4, 128, tokens, sequences), mixed(mixed) {}
    std::string vars() override { return "gdn_extreme," + VARS_TO_STR3(mixed, n_seq_tokens, n_seqs); }
    void initialize_tensors(ggml_context * ctx) override {
        test_gated_delta_net::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "g") == 0) {
                std::vector<float> gates(ggml_nelements(t), -1e38f);
                if (mixed) {
                    for (size_t i = 0; i < gates.size(); ++i) {
                        gates[i] = (i / head_count) % 2 == 0 ? -1e10f : -1.0f;
                    }
                }
                ggml_backend_tensor_set(t, gates.data(), 0, gates.size()*sizeof(float));
            }
        }
    }
};

// SSM_CONV_STATE: whole-graph reproduction of the Qwen3.8 conv-state op chain, as
// llm_build_delta_net_base::build_conv_state (src/models/delta-net-base.cpp:449-525) builds it:
//
//   GET_ROWS(conv_cache) -> reshape_3d {d_conv-1, channels, n_seqs}          (elided)
//   transpose(qkv_mixed) -> CONCAT(state, x, dim 0)                          (elided)
//   SSM_CONV(concat, conv1d_weight) [+ ADD bias] + SILU                      (fused)
//   CPY(view(concat, last d_conv-1 cols from start s) -> view(conv_cache))   (elided snapshot)
//
// The written-back conv_cache contents are compared as a test output in addition to the conv
// output. Qwen3.8 applies SSM_CONV -> SILU without a bias (qwen35.cpp:395-398); Mamba-style
// models insert the ADD — both forms are covered.
struct test_ssm_conv_state_chain : public fork_test_case<TEST_GROUP_RECURRENT> {
    const int64_t d_conv;    // conv kernel size (Qwen3.8: 4)
    const int64_t channels; // conv channels (Qwen3.8: 10240; must be % 128 == 0 for the fusion)
    const int64_t n_tokens;
    const int64_t n_seqs;
    const int64_t n_snap;    // rollback snapshot copies (n_rs_seq + 1)
    const bool    fuse_bias; // ADD(bias) between conv and silu (Mamba-style)
    // the conv output is placed on qkv_mixed's memory, as an allocator that reuses x's buffer would place it; the
    // fused kernel reads x while it writes, so the CUDA fusion must refuse and the unfused chain run
    const bool    alias_out;

    std::string vars() override {
        return VARS_TO_STR6(d_conv, channels, n_tokens, n_seqs, n_snap, fuse_bias) +
               (alias_out ? ",alias_out=1" : "");
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    bool run_whole_graph() override { return true; }

    test_ssm_conv_state_chain(int64_t d_conv = 4, int64_t channels = 1024, int64_t n_tokens = 1,
            int64_t n_seqs = 1, int64_t n_snap = 1, bool fuse_bias = false, bool alias_out = false)
        : d_conv(d_conv), channels(channels), n_tokens(n_tokens), n_seqs(n_seqs),
          n_snap(n_snap), fuse_bias(fuse_bias), alias_out(alias_out) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t d_state   = d_conv - 1;
        const int64_t nr        = channels;
        const int64_t n_t       = n_tokens;
        const int64_t row_count = d_state * nr;

        // the conv-state cache: row s is rollback slot s, the last row stays untouched so a
        // fused kernel writing outside its slot is caught (the model's r_l layout:
        // (s_slot * mem_size + kv_head) * row_size with mem_size=1, kv_head=0)
        const int64_t n_rs = n_snap + 1;
        conv_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_count, n_rs);
        ggml_set_name(conv_cache, "conv_cache");

        // build_rs + reshape (delta-net-base.cpp:463-466)
        ggml_tensor * states = ggml_reshape_2d(ctx, conv_cache, row_count, n_rs);
        ggml_tensor * s_copy = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(s_copy, "s_copy");
        ggml_tensor * conv_states = ggml_reshape_3d(ctx,
            ggml_get_rows(ctx, states, s_copy), d_state, nr, n_seqs);

        // qkv_mixed [channels, n_t, n_seqs] transposed to {n_t, nr, n_seqs} (delta-net-base.cpp:469)
        ggml_tensor * qkv_mixed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, n_seqs);
        ggml_set_name(qkv_mixed, "qkv_mixed");
        ggml_tensor * x_t = ggml_transpose(ctx, qkv_mixed);

        // the concat input (delta-net-base.cpp:472)
        ggml_tensor * conv_input = ggml_concat(ctx, conv_states, x_t, 0);
        ggml_set_name(conv_input, "conv_input");

        // the snapshot copies (delta-net-base.cpp:479-522): the last d_state columns
        // starting at s_idx, written into rollback slot s_slot of the cache
        const size_t row_size = conv_cache->nb[1];
        for (int64_t t = 1; t <= n_snap; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - d_state - n_snap + t);
            const int64_t s_slot = n_snap - t;

            ggml_tensor * conv_state_last = ggml_view_3d(ctx, conv_input,
                    d_state, nr, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
            ggml_tensor * conv_state_update = ggml_view_2d(ctx, conv_cache,
                    row_count, n_seqs, row_size, s_slot * row_size);
            if (gf != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, conv_state_last, conv_state_update));
            }
        }

        // the consumer (qwen35.cpp:395-399): SSM_CONV -> SILU; the bias ADD is the
        // Mamba-style variant also matched by the fusion
        ggml_tensor * conv1d_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, nr);
        ggml_set_name(conv1d_w, "conv1d_w");
        out_conv = ggml_ssm_conv(ctx, conv_input, conv1d_w);
        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nr);
            ggml_set_name(bias, "bias");
            out_conv = ggml_add(ctx, out_conv, bias);
        }
        out_conv = ggml_silu(ctx, out_conv);
        ggml_set_name(out_conv, "conv_out");
        if (alias_out) {
            GGML_ASSERT(ggml_nbytes(out_conv) == ggml_nbytes(qkv_mixed));
            out_conv->view_src  = qkv_mixed;
            out_conv->view_offs = 0;
        }
        // expand the conv chain before the cache check so the snapshot CPYs sit between the
        // CONCAT and the SSM_CONV in node order, exactly as the model builds it
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, out_conv);
        }

        // the whole cache is compared as an output: the snapshot rows and the untouched row
        cache_check = ggml_view_2d(ctx, conv_cache, row_count, n_rs, row_size, 0);
        ggml_set_name(cache_check, "conv_state");
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, cache_check);
        }

        return out_conv;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return { out_conv, cache_check };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s_copy") == 0) {
                // the live conv state sits in rollback slot 0's row
                std::vector<int32_t> data(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "conv1d_w") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

  private:
    ggml_tensor * out_conv     = nullptr;
    ggml_tensor * cache_check  = nullptr;
    ggml_tensor * conv_cache   = nullptr;
};

// CONV_CHAIN_EXACT: the GDN conv chain of test_ssm_conv_state_chain (concat(state, qkv^T) -> SSM_CONV -> SILU plus the
// conv-state snapshot CPYs) built twice on identical inputs. Chain R marks its concat as a graph output, which no
// backend may lay out privately or fuse through, so it is the backend's own reference path. The compared nodes are
// fused - reference differences: the CPU computes exact zeros, and any nonzero (or NaN) value on the backend fails,
// so the check is bitwise, not NMSE (an NMSE gate cannot see a 1e-4 relative error on one channel).
//   clobber:  after the concat has run, an in-place ADD rewrites qkv, as the graph allocator does when it reuses
//             qkv's memory; the conv is ordered after it. A kernel that reads qkv instead of the concat fails.
//   per_node: every node runs in its own graph (ggml_graph_view), as ggml_backend_sched computes a split when an
//             eval callback is set (imatrix, eval-callback); compared against the CPU with NMSE.
//   post:     what follows the conv: 0 = SILU (GDN, PLaMo-2), 1 = bias ADD then SILU (Mamba-1/2 and their hybrids),
//             2 = 2-D reshape then SILU (Kimi-Linear). 1 and 2 leave the conv unfused from the SILU.
//   fold:     the snapshot views are 2-D, [3, channels*n_seqs] with the sequences folded into dim 1, which is valid
//             in the reference layout only.
struct test_conv_chain_exact : public fork_test_case<TEST_GROUP_RECURRENT> {
    const int64_t channels;
    const int64_t n_tokens;
    const int64_t n_seqs;
    const int64_t n_snap;
    const bool    clobber;
    const bool    per_node;
    const int     post;
    const bool    fold;

    std::string vars() override {
        return VARS_TO_STR8(channels, n_tokens, n_seqs, n_snap, clobber, per_node, post, fold);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_CHAIN_EXACT";
    }

    bool run_whole_graph() override { return !per_node; }

    double max_nmse_err() override { return per_node ? 1e-7 : 0.0; }

    double err(const float * a, const float * b, size_t n) override {
        if (per_node) {
            return nmse(a, b, n);
        }
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                return INFINITY;
            }
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }

    test_conv_chain_exact(int64_t channels = 1024, int64_t n_tokens = 64, int64_t n_seqs = 1, int64_t n_snap = 1,
            bool clobber = false, bool per_node = false, int post = 0, bool fold = false)
        : channels(channels), n_tokens(n_tokens), n_seqs(n_seqs), n_snap(n_snap), clobber(clobber),
          per_node(per_node), post(post), fold(fold) {}

    void expand(ggml_tensor * t) {
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, t);
        }
    }

    ggml_tensor * chain(ggml_context * ctx, ggml_tensor * cache, ggml_tensor * s_copy, ggml_tensor * qkv,
            ggml_tensor * w, ggml_tensor * b, ggml_tensor * dst, bool reference, std::vector<ggml_tensor *> & cpys) {
        const int64_t d_state = 3;

        ggml_tensor * states = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cache, s_copy), d_state, channels, n_seqs);
        ggml_tensor * cat    = ggml_concat(ctx, states, ggml_transpose(ctx, qkv), 0);
        if (reference) {
            ggml_set_output(cat);
        }

        for (int64_t t = 1; t <= n_snap; ++t) {
            const int64_t s_idx = cat->ne[0] - d_state - n_snap + t;
            ggml_tensor * last  = fold ?
                ggml_view_2d(ctx, cat, d_state, channels*n_seqs, cat->nb[1], ggml_row_size(cat->type, s_idx)) :
                ggml_view_3d(ctx, cat, d_state, channels, n_seqs, cat->nb[1], cat->nb[2],
                    ggml_row_size(cat->type, s_idx));
            ggml_tensor * slot  = ggml_view_2d(ctx, dst, d_state*channels, n_seqs, dst->nb[1], (t - 1)*dst->nb[2]);
            cpys.push_back(ggml_cpy(ctx, last, slot));
            expand(cpys.back());
        }

        if (clobber && !reference) {
            // qkv += cpy[0][0:channels]: runs after the concat (through the CPY); w + 0*qkv[0] == w orders the
            // conv after it
            ggml_tensor * qkv2 = ggml_add_inplace(ctx, qkv, ggml_view_1d(ctx, cpys[0], channels, 0));
            expand(qkv2);
            w = ggml_add(ctx, w, ggml_scale(ctx, ggml_view_1d(ctx, qkv2, 1, 0), 0.0f));
        }

        ggml_tensor * y = ggml_ssm_conv(ctx, cat, w);
        if (post == 1) {
            y = ggml_add(ctx, y, b);
        } else if (post == 2) {
            y = ggml_reshape_2d(ctx, y, channels, n_tokens*n_seqs);
        }
        return ggml_silu(ctx, y);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cache  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*channels, n_seqs);
        ggml_tensor * s_copy = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_tensor * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
        ggml_tensor * b      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        ggml_tensor * qkv_f  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, n_tokens, n_seqs);
        ggml_tensor * qkv_r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, n_tokens, n_seqs);
        ggml_tensor * dst_f  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3*channels, n_seqs, n_snap);
        ggml_tensor * dst_r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3*channels, n_seqs, n_snap);
        ggml_set_name(s_copy, "s_copy");
        ggml_set_name(w,      "conv1d_w");
        ggml_set_name(qkv_f,  "qkv_f");
        ggml_set_name(qkv_r,  "qkv_r");

        std::vector<ggml_tensor *> cpys_f;
        std::vector<ggml_tensor *> cpys_r;
        ggml_tensor * y_r = chain(ctx, cache, s_copy, qkv_r, w, b, dst_r, true,  cpys_r);
        ggml_tensor * y_f = chain(ctx, cache, s_copy, qkv_f, w, b, dst_f, false, cpys_f);

        check_nodes.clear();
        for (int64_t t = 0; t < n_snap; ++t) {
            check_nodes.push_back(ggml_sub(ctx, cpys_f[t], cpys_r[t]));
            expand(check_nodes.back());
        }
        ggml_tensor * dy = ggml_sub(ctx, y_f, y_r);
        check_nodes.push_back(dy);

        return dy;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        return per_node ? std::vector<ggml_tensor *>() : check_nodes;
    }

    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * qkv_f = nullptr;
        ggml_tensor * qkv_r = nullptr;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s_copy") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = (int32_t) (data.size() - 1 - i);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
                continue;
            }
            if (strcmp(t->name, "qkv_f") == 0) {
                qkv_f = t;
            } else if (strcmp(t->name, "qkv_r") == 0) {
                qkv_r = t;
            }
            init_tensor_uniform(t);
        }
        GGML_ASSERT(qkv_f && qkv_r);
        std::vector<uint8_t> buf(ggml_nbytes(qkv_f));
        ggml_backend_tensor_get(qkv_f, buf.data(), 0, buf.size());
        ggml_backend_tensor_set(qkv_r, buf.data(), 0, buf.size());
    }

  private:
    std::vector<ggml_tensor *> check_nodes;
};

// ADD_SOFTPLUS_MUL: the Qwen3.8 GDN decay gate (src/models/qwen35.cpp:373-377):
//   alpha [num_v_heads, n_tokens, n_seqs] + ssm_dt [num_v_heads] -> SOFTPLUS -> * ssm_a [num_v_heads]
// with ssm_dt/ssm_a broadcast along dim 0, as the model's 1-D [ssm_dt_rank] tensors are.
struct test_add_softplus_mul : public fork_test_case<TEST_GROUP_RECURRENT> {
    const int64_t dt_rank;    // num_v_heads
    const int64_t n_tokens;
    const int64_t n_seqs;
    const bool    refusal;    // multi-use softplus: matcher must refuse (ggml_node_has_n_uses)

    std::string vars() override {
        return VARS_TO_STR4(dt_rank, n_tokens, n_seqs, refusal);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_SOFTPLUS_MUL";
    }

    bool run_whole_graph() override { return true; }

    test_add_softplus_mul(int64_t dt_rank = 48, int64_t n_tokens = 1, int64_t n_seqs = 1,
            bool refusal = false)
        : dt_rank(dt_rank), n_tokens(n_tokens), n_seqs(n_seqs), refusal(refusal) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // alpha: [num_v_heads, n_tokens, n_seqs] (qwen35.cpp:369-370)
        ggml_tensor * alpha = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dt_rank, n_tokens, n_seqs);
        ggml_set_name(alpha, "alpha");
        // ssm_dt / ssm_a: 1-D [ssm_dt_rank] (qwen35.cpp:84-85)
        ggml_tensor * ssm_dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dt_rank);
        ggml_tensor * ssm_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dt_rank);
        ggml_set_name(ssm_dt, "ssm_dt");
        ggml_set_name(ssm_a,  "ssm_a");

        ggml_tensor * alpha_biased   = ggml_add(ctx, alpha, ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx, alpha_biased);
        ggml_tensor * gate           = ggml_mul(ctx, alpha_softplus, ssm_a);

        if (refusal) {
            // give the softplus a second consumer: the matcher's ggml_can_fuse use-count
            // check (ggml_node_has_n_uses) must refuse the fusion
            return ggml_add(ctx, gate, alpha_softplus);
        }
        return gate;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "ssm_a") == 0) {
                // -A_log.exp(): small negative decay gates
                init_tensor_uniform(t, -8.0f, -0.001f);
            } else if (strcmp(t->name, "ssm_dt") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};
