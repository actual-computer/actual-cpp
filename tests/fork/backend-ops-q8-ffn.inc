// Q8_0 FFN gate/up -> swiglu -> down: the Metal int8 path (GGML_METAL_Q8_0_INT8) fuses the four nodes.
// mode 0: against the CPU.
// mode 1: gate computed after up, fused minus unfused (below).
// mode 2: the fused FFN minus the same FFN with the swiglu result kept as a graph output (not fusable), which must
//         be exactly zero; the fused path must have run.
// mode 3: as 2 with a sentinel right after the swiglu tensor, for an n_ff/n_embd at which x's int8 image and its
//         scales do not fit the swiglu allocation: the fusion must be refused and nothing written past it.
// mode 4: as 2, then the same FFN through ggml_gallocr in a graph where the allocator places the swiglu tensor on
//         x (x is freed after up): the fusion must be refused and the result equal the unfused one exactly.
struct test_q8_0_ffn_swiglu : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n_embd, n_ff, t;
    const int mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return "q8_ffn," + VARS_TO_STR4(n_embd, n_ff, t, mode);
    }

    bool run_whole_graph() override { return true; }

    std::vector<std::string> metal_q8i_paths() override {
        switch (mode) {
            case 0:  return {};
            case 3:  return { "glu_size" };
            default: return { "glu" };
        }
    }

    double max_nmse_err() override { return mode == 0 ? 5e-4 : 0.0; }

    double err(const float * a, const float * b, size_t n) override {
        if (mode == 0) {
            return nmse(a, b, n);
        }
        double max_abs = 0.0;
        for (size_t i = 0; i < n; i++) {
            max_abs = std::max(max_abs, fabs((double) a[i] - (double) b[i]));
        }
        return max_abs;
    }

    test_q8_0_ffn_swiglu(int64_t n_embd, int64_t n_ff, int64_t t, int mode)
        : n_embd(n_embd), n_ff(n_ff), t(t), mode(mode) {}

    ggml_tensor * ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w_gate, ggml_tensor * w_up, ggml_tensor * w_down, bool fusable) {
        ggml_tensor * gate;
        ggml_tensor * up;
        if (mode == 1) {
            up   = ggml_mul_mat(ctx, w_up, x);
            gate = ggml_mul_mat(ctx, w_gate, x);
        } else {
            gate = ggml_mul_mat(ctx, w_gate, x);
            up   = ggml_mul_mat(ctx, w_up, x);
        }
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        if (mode == 3 && fusable) {
            // whole-graph cases compare only the output node, so this guard is checked in post_compute_check
            ggml_tensor * guard = ::ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_set_name(guard, "h_guard");
        }
        if (!fusable) {
            ggml_set_output(h);
        }
        return ggml_mul_mat(ctx, w_down, h);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_ff, n_embd);

        ggml_tensor * out = ffn(ctx, x, w_gate, w_up, w_down, true);
        if (mode != 0) {
            out = ggml_sub(ctx, out, ffn(ctx, x, w_gate, w_up, w_down, false));
        }
        ggml_set_name(out, "out");
        return out;
    }

    static constexpr float guard_value = 1234.5f;

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * tt = ggml_get_first_tensor(ctx); tt != nullptr; tt = ggml_get_next_tensor(ctx, tt)) {
            if (strcmp(tt->name, "h_guard") == 0) {
                std::vector<float> v(ggml_nelements(tt), guard_value);
                ggml_backend_tensor_set(tt, v.data(), 0, ggml_nbytes(tt));
            } else {
                init_tensor_uniform(tt);
            }
        }
    }

    // x = cont(in), P = cont(big), sum(P), gate, up, swiglu, down, with in and big kept live: P is freed before gate, x
    // after up, so swiglu is best-fit at x's address. gate and up live in a buffer of their own: the allocator would
    // otherwise compute the swiglu in place, on gate. Returns false when the graph could not be allocated.
    bool run_aliased(ggml_backend_t backend, ggml_tensor * const w[3], bool fusable, std::vector<float> & out, bool & aliased) {
        ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        const int64_t np = (t*n_ff*4 - t*n_embd*4 + 4096)/4;
        ggml_tensor * in  = ::ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, t);
        ggml_tensor * big = ::ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, np);
        ggml_set_input(in);
        ggml_set_input(big);
        ggml_tensor * x = ggml_cont(ctx.get(), in);
        ggml_tensor * p = ggml_cont(ctx.get(), big);
        ggml_tensor * s = ggml_sum(ctx.get(), p);
        ggml_tensor * gate = ggml_mul_mat(ctx.get(), w[0], x);
        ggml_tensor * up   = ggml_mul_mat(ctx.get(), w[1], x);
        ggml_tensor * h    = ggml_swiglu_split(ctx.get(), gate, up);
        if (!fusable) {
            ggml_set_output(h);
        }
        ggml_tensor * d = ggml_mul_mat(ctx.get(), w[2], h);
        ggml_set_output(d);
        ggml_set_output(s);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, x);
        ggml_build_forward_expand(gf, s);
        ggml_build_forward_expand(gf, d);
        ggml_build_forward_expand(gf, ggml_sum(ctx.get(), in));
        ggml_build_forward_expand(gf, ggml_sum(ctx.get(), big));

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        const size_t align     = ggml_backend_buft_get_alignment(buft);
        const size_t size_gate = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, gate), align);
        const size_t size_up   = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, up),   align);
        ggml_backend_buffer_ptr buf_mm(ggml_backend_buft_alloc_buffer(buft, size_gate + size_up));
        if (!buf_mm) {
            return false;
        }
        char * base = (char *) ggml_backend_buffer_get_base(buf_mm.get());
        if (ggml_backend_tensor_alloc(buf_mm.get(), gate, base) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(buf_mm.get(), up, base + size_gate) != GGML_STATUS_SUCCESS) {
            return false;
        }

        ggml_gallocr_ptr galloc(ggml_gallocr_new(buft));
        if (!ggml_gallocr_alloc_graph(galloc.get(), gf)) {
            return false;
        }
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> vin(ggml_nelements(in));
        for (float & v : vin) {
            v = dist(rng);
        }
        std::vector<float> vbig(np, 0.5f);
        ggml_backend_tensor_set(in, vin.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(big, vbig.data(), 0, ggml_nbytes(big));

        const char * xb = (const char *) x->data;
        const char * hb = (const char *) h->data;
        aliased = x->buffer == h->buffer && xb < hb + ggml_nbytes(h) && hb < xb + ggml_nbytes(x);

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        out.resize(ggml_nelements(d));
        ggml_backend_tensor_get(d, out.data(), 0, ggml_nbytes(d));
        return true;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (mode == 3) {
            ggml_tensor * guard = ggml_get_tensor(ctx, "h_guard");
            std::vector<float> v(ggml_nelements(guard));
            ggml_backend_tensor_get(guard, v.data(), 0, ggml_nbytes(guard));
            for (float f : v) {
                if (f != guard_value) {
                    printf("[write past the swiglu tensor] ");
                    return false;
                }
            }
            return true;
        }
        if (mode != 4) {
            return true;
        }
        ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr wctx(ggml_init(params));
        ggml_tensor * w[3] = {
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_embd, n_ff),
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_embd, n_ff),
            ::ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, n_ff, n_embd),
        };
        ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend));
        for (ggml_tensor * wt : w) {
            init_tensor_uniform(wt);
        }

        const int64_t refused = metal_q8i_counter(backend, "glu_overlap");
        std::vector<float> y_fused;
        std::vector<float> y_ref;
        bool aliased = false;
        bool aliased_ref = false;
        if (!run_aliased(backend, w, true, y_fused, aliased) || !run_aliased(backend, w, false, y_ref, aliased_ref)) {
            printf("[aliased FFN graph failed] ");
            return false;
        }
        bool ok = true;
        if (!aliased) {
            printf("[allocator did not place swiglu on x: the case tests nothing] ");
            ok = false;
        }
        if (metal_q8i_counter(backend, "glu_overlap") <= refused) {
            printf("[aliased fusion was not refused] ");
            ok = false;
        }
        if (y_fused.size() != y_ref.size() || memcmp(y_fused.data(), y_ref.data(), y_ref.size()*sizeof(float)) != 0) {
            printf("[aliased FFN differs from the unfused FFN] ");
            ok = false;
        }
        return ok;
    }
};

// GGML_OP_MUL_MAT with src0 q8_0 and src1 a row view of a wider f32 tensor (the row padding of the k_v cases of
// test_mul_mat); mode 1 plants an all-zero block, a 1000.0 outlier in every third row and a tiny-magnitude block,
// the edge cases of a per-32-block activation quantization (Metal int8 Q8_0 GEMM)
struct test_mul_mat_q8_0_blocks : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t pad;
    const int     mode;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR5(m, n, k, pad, mode);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_blocks(int64_t m, int64_t n, int64_t k, int64_t pad, int mode)
        : m(m), n(n), k(k), pad(pad), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k + pad, n);
        ggml_set_name(b, "b");

        ggml_tensor * bv = ggml_view_2d(ctx, b, k, n, b->nb[1], 0);
        ggml_set_name(bv, "bv");

        ggml_tensor * out = ggml_mul_mat(ctx, a, bv);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (mode == 1 && strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
                for (int64_t r = 0; r < t->ne[1]; r++) {
                    float * row = v.data() + r*t->ne[0];
                    for (int i = 0; i < 32; i++) {
                        row[i] = 0.0f;
                    }
                    if (r % 3 == 0) {
                        row[40] = 1000.0f;
                    }
                    for (int i = 64; i < 96; i++) {
                        row[i] = 1e-30f*(i - 80);
                    }
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            }
        }
    }
};
