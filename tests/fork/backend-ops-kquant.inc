// MUL_MAT(a, b) - MUL_MAT(view(a), b) for a K-quant weight a and one-hot activations b (token t selects column
// t % k, n >= k), so every output of either product is one dequantized weight value, exact in any accumulation order.
// On CUDA a view of the weight never takes the fused Q4_K/Q6_K kernel. With the fused kernel on (default) on sm_120 the
// view takes the dequant kernel (ggml_get_to_fp16_cuda) + cuBLAS route, so this compares every value the fused kernel
// decodes with it. Each product must give the same bits on any backend, so the result must be exactly zero.
// On GB10 with the fused kernel on (n >= kqf16_gb10_min_ne11), the view stays on MMQ (q8_1 activations, not exact): the difference
// is only bounded there, and post_compute_check compares every fused output bit for bit with GET_ROWS of the weight
// on the same backend rounded to half (the dequantize_q4_K/q6_K device functions of ggml_get_to_fp16_cuda).
struct test_mul_mat_kq_exact : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR4(type_a, m, n, k) + ",b=one_hot,out=fused-view";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 0.0; }

    bool gb10_fused(ggml_backend_t backend) const {
        return (type_a == GGML_TYPE_Q4_K || type_a == GGML_TYPE_Q6_K) && n >= kqf16_gb10_min_ne11(type_a, m) &&
            cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1;
    }

    // The int8 Q4_K GEMM (GB10 default) takes a but not a_view: q8 activations on both sides, so like the
    // GB10 fused-vs-MMQ case the difference is only bounded; its exactness proof is the lab fixture's CPU twin.
    bool q4k_shape(ggml_backend_t backend) const { return type_a == GGML_TYPE_Q4_K && m >= 2048 && q4k_takes_batch(backend, n); }
    bool q4k_takes(ggml_backend_t backend) const { return q4k_shape(backend) && q4k_path_counter(backend, "gemm") >= 0; }

    // exactly one GEMM run per graph: a takes it, the view of a must not
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        return q4k_shape(backend) ? std::vector<std::pair<std::string, int64_t>>{ { "gemm", 1 } }
                                  : std::vector<std::pair<std::string, int64_t>>{};
    }

    // fused - MMQ on GB10: |diff| of one-hot products stays well under 1e-2 (q8_1 rounding of 1.0)
    double max_nmse_err(ggml_backend_t backend) override { return gb10_fused(backend) || q4k_takes(backend) ? 1e-2 : 0.0; }

    // max |a - b|: any nonzero output fails
    double err(const float * a, const float * b, size_t n) override {
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (!gb10_fused(backend) || q4k_takes(backend)) {
            return true;
        }
        ggml_tensor * a  = ggml_get_tensor(ctx, "a");
        ggml_tensor * ab = ggml_get_tensor(ctx, "ab");
        std::vector<uint8_t> qa(ggml_nbytes(a));
        ggml_backend_tensor_get(a, qa.data(), 0, qa.size());
        std::vector<float> w(m * k);
        {
            ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr rctx(ggml_init(params));
            ggml_tensor * wq   = ggml_new_tensor_2d(rctx.get(), type_a, k, m);
            ggml_tensor * ids  = ggml_new_tensor_1d(rctx.get(), GGML_TYPE_I32, m);
            ggml_tensor * rows = ggml_get_rows(rctx.get(), wq, ids);
            ggml_cgraph * gr = ggml_new_graph(rctx.get());
            ggml_build_forward_expand(gr, rows);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(rctx.get(), backend));
            std::vector<int32_t> idv(m);
            for (int64_t r = 0; r < m; r++) {
                idv[r] = (int32_t) r;
            }
            ggml_backend_tensor_set(wq, qa.data(), 0, qa.size());
            ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
            if (ggml_backend_graph_compute(backend, gr) != GGML_STATUS_SUCCESS) {
                printf("[GET_ROWS reference failed] ");
                return false;
            }
            ggml_backend_tensor_get(rows, w.data(), 0, w.size() * sizeof(float));
        }
        std::vector<float> got(m * n);
        ggml_backend_tensor_get(ab, got.data(), 0, got.size() * sizeof(float));
        int64_t bad = 0;
        for (int64_t t = 0; t < n; t++) {
            for (int64_t r = 0; r < m; r++) {
                const float want = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w[r * k + t % k]));
                // value compare: a -0.0 weight accumulates to +0.0 in any GEMM
                bad += !(got[t * m + r] == want);
            }
        }
        if (bad != 0) {
            printf("[fused decode: %lld of %lld outputs differ from GET_ROWS] ", (long long) bad,
                   (long long) (m * n));
        }
        return bad == 0;
    }

    // the Metal tensor GEMM must take a and leave a_view; K < 64 stays on master's (non-kernel_mul_mm) route
    std::pair<ggml_type, bool> metal_tensor_gemm() override { return { type_a, k >= 64 }; }

    test_mul_mat_kq_exact(ggml_type type_a, int64_t m, int64_t n, int64_t k) : type_a(type_a), m(m), n(n), k(k) {
        GGML_ASSERT(n >= k);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * a_view = ggml_view_2d(ctx, a, k, m, a->nb[1], 0);
        ggml_set_name(a_view, "a_view");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * ab = ggml_mul_mat(ctx, a, b);
        ggml_set_name(ab, "ab");
        ggml_tensor * out = ggml_sub(ctx, ab, ggml_mul_mat(ctx, a_view, b));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                std::vector<float> one_hot(ggml_nelements(t), 0.0f);
                for (int64_t i = 0; i < n; i++) {
                    one_hot[i * k + i % k] = 1.0f;
                }
                ggml_backend_tensor_set(t, one_hot.data(), 0, ggml_nbytes(t));
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};

// K-quant prefill routing: a Q4_K/Q6_K MUL_MAT at >= 2048 tokens takes the fused f16 GEMM only when that kernel
// takes the op. On GB10 every op it declines (Q6_K K % 1024 != 0, N % 128 != 0, GGML_PREC_F32, batched or
// non-contiguous activations) must stay on MMQ, never dequantize + cuBLAS; on sm_120 only the fused kernel's
// counter is checked (taken, or not taken when declined). Checked with the route counters (cuda_kq_route),
// compared with the CPU like any MUL_MAT.
struct test_mul_mat_kq_route : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t nb;      // activation batches (src1 ne[2]), a broadcast over them
    const bool prec_f32;   // ggml_prec_set_acc(GGML_PREC_F32)
    const bool b_view;     // activations as a row-strided (non-contiguous) view
    const bool fused;      // the fused kernel takes the op
    const bool fused_sm120; // the same on workstation sm_120 (differs for Q6_K below 2048 tokens, which only GB10 fuses)
    const int  prefer_fp32_ov; // -1 device default, 0 force GeForce (MMQ), 1 force workstation (kqf16)

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR7(type_a, m, n, k, nb, prec_f32, b_view) + std::string(",route=") + (fused ? "kqf16" : "mmq") +
            (fused_sm120 != fused ? std::string(",sm120=") + (fused_sm120 ? "kqf16" : "mmq") : std::string()) +
            (prefer_fp32_ov >= 0 ? std::string(",fp32acc=") + (prefer_fp32_ov ? "1" : "0") : std::string());
    }

    double max_nmse_err() override { return 5e-4; }

    int cuda_prefer_fp32_acc_override() override { return prefer_fp32_ov; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        if (prefer_fp32_ov >= 0 && cuda_kq_route_counter(backend, "sm120") != 1) {
            return "sm_120 prefer_fp32_acc override: needs CUDA on sm_120";
        }
        return nullptr;
    }

    const char * cuda_kq_route() override { return fused ? "kqf16" : "mmq"; }
    const char * cuda_kq_route(ggml_backend_t backend) override {
        const bool sm120_kqf16 = cuda_kq_route_counter(backend, "prefer_fp32_acc") == 1 && fused_sm120;
        return (cuda_kq_route_counter(backend, "sm120") == 1 ? sm120_kqf16 : fused) ? "kqf16" : "mmq";
    }

    test_mul_mat_kq_route(ggml_type type_a, int64_t m, int64_t n, int64_t k, int64_t nb, bool prec_f32, bool b_view,
                          bool fused, int prefer_fp32_ov = -1)
        : type_a(type_a), m(m), n(n), k(k), nb(nb), prec_f32(prec_f32), b_view(b_view),
          fused(fused), fused_sm120(fused), prefer_fp32_ov(prefer_fp32_ov) {}

    test_mul_mat_kq_route(ggml_type type_a, int64_t m, int64_t n, int64_t k, bool fused, bool fused_sm120, int prefer_fp32_ov = -1)
        : type_a(type_a), m(m), n(n), k(k), nb(1), prec_f32(false), b_view(false),
          fused(fused), fused_sm120(fused_sm120), prefer_fp32_ov(prefer_fp32_ov) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, b_view ? k + 64 : k, n, nb);
        ggml_set_name(b, "b");
        if (b_view) {
            b = ggml_view_3d(ctx, b, k, n, nb, b->nb[1], b->nb[2], 0);
            ggml_set_name(b, "b_view");
        }
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        if (prec_f32) {
            ggml_prec_set_acc(out, GGML_PREC_F32);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL_MAT(a, b) - MUL_MAT(view(a), b) for a K-quant or Q8_0 weight a and general f32 activations b. On Metal the
// GGML_METAL_Q4K_TENSOR / GGML_METAL_Q8_0_TENSOR GEMM never takes a view of the weight, so with the flag set this
// compares it with kernel_mul_mm on every output; the two are specified to be bitwise equal (same decoded halves,
// activations truncated to half as kernel_mul_mm's tensor op does, same op and K order), so the result must be
// exactly zero. b mixes rows the Metal path must hand to its f32 fallback with rows of very different scales; every
// value stays finite in half, so the case also holds where kernel_mul_mm stages b as half (devices without the
// tensor API). post_compute_check adds rows of |x| >= 2^40 on Metal, compared bit for bit between the two paths.
// Other backends have no such guarantee between their weight paths and are not checked by this case.
struct test_mul_mat_kq_paths : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    std::string vars() override {
        return VARS_TO_STR4(type_a, m, n, k) + ",out=path-view";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 0.0; }

    static bool is_metal(ggml_backend_t backend) {
        return strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend))), "MTL") == 0;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_metal(backend) ? 0.0 : INFINITY;
    }

    // MUL_MAT(a, b) and MUL_MAT(view(a), b) on rows the Metal path must refuse for their magnitude, compared bit for
    // bit (NaN and Inf included: kernel_mul_mm's own results are not finite on them, so they stay out of the CPU
    // comparison). huge: |x| ~ 2^114 next to weights ~ 3e4 (the products overflow f32); far: 2^70 next to values of
    // ~2^-100 that a 2^-55 scale would flush to zero, with the 2^70 column weighted 0. Tokens 128.. are ordinary rows.
    // sub (ops under 64 tokens, which must take the exact conversion): this case's n tokens, each 60000 in the column
    // weighted 0 next to values of ~2^-16, which a half holds only as rounded subnormals; the default conversion
    // would keep the half operand and change every output.
    enum rows_kind { ROWS_HUGE, ROWS_FAR, ROWS_SUB };

    bool large_rows_bitwise(ggml_backend_t backend, rows_kind kind) {
        const bool huge = kind == ROWS_HUGE;
        const int64_t nt = kind == ROWS_SUB ? n : 256;
        std::mt19937 rng(huge ? 5 : kind == ROWS_FAR ? 6 : 7);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        auto pow2 = [&](int e) { const float v = std::ldexp(1.0f + 0.5f*(u(rng) + 1.0f)*0.999f, e); return rng() & 1 ? -v : v; };

        std::vector<float> wf(k*m), x(k*nt);
        for (int64_t r = 0; r < m; r++) {
            for (int64_t i = 0; i < k; i++) {
                wf[r*k + i] = huge ? 3e4f*u(rng) : i == 0 ? 0.0f : 0.5f*(u(rng) + 1.0f);
            }
        }
        for (int64_t t = 0; t < nt; t++) {
            for (int64_t i = 0; i < k; i++) {
                x[t*k + i] = kind == ROWS_SUB ? (i == 0 ? 60000.0f : pow2(-16)) :
                             t >= 128 ? u(rng) : huge ? pow2(114) : i == 0 ? std::ldexp(1.0f, 70) : pow2(-100);
            }
        }

        ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * a  = ggml_new_tensor_2d(c, type_a, k, m);
        ggml_tensor * av = ggml_view_2d(c, a, k, m, a->nb[1], 0);
        ggml_tensor * b  = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, nt);
        ggml_tensor * y1 = ggml_mul_mat(c, a, b);
        ggml_tensor * y2 = ggml_mul_mat(c, av, b);
        ggml_cgraph * g  = ggml_new_graph(c);
        ggml_build_forward_expand(g, y1);
        ggml_build_forward_expand(g, y2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, backend);

        std::vector<uint8_t> q(ggml_row_size(type_a, k)*m);
        ggml_quantize_chunk(type_a, wf.data(), q.data(), 0, m, k, nullptr);
        ggml_backend_tensor_set(a, q.data(), 0, q.size());
        ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));

        bool ok = ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS;
        std::vector<float> o1(m*nt), o2(m*nt);
        ggml_backend_tensor_get(y1, o1.data(), 0, o1.size()*sizeof(float));
        ggml_backend_tensor_get(y2, o2.data(), 0, o2.size()*sizeof(float));
        size_t n_diff = 0;
        for (size_t i = 0; i < o1.size(); i++) {
            if (memcmp(&o1[i], &o2[i], sizeof(float)) != 0) {
                if (n_diff == 0) {
                    printf("[%s rows: token %d row %d: %g vs kernel_mul_mm %g] ", huge ? "2^114" : kind == ROWS_FAR ? "2^70" : "subnormal-half", (int) (i/m), (int) (i%m), (double) o1[i], (double) o2[i]);
                }
                n_diff++;
            }
        }
        if (n_diff > 0) {
            printf("[%zu/%zu outputs differ in bits] ", n_diff, o1.size());
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        return ok && n_diff == 0;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        if (!is_metal(backend)) {
            return true;
        }
        const bool ok_huge = large_rows_bitwise(backend, ROWS_HUGE);
        const bool ok_far  = large_rows_bitwise(backend, ROWS_FAR);
        const bool ok_sub  = n >= 64 || large_rows_bitwise(backend, ROWS_SUB);
        return ok_huge && ok_far && ok_sub;
    }

    // max |a - b|: any nonzero output fails on Metal. An op under 64 tokens (this->n, not err's element count) always
    // takes the exact conversion and gets no tolerance. From 64 tokens, unless GGML_METAL_Q4KT_EXACT=1, tokens < 64 (whose small
    // values the half operand rounds to f16 subnormals, each by at most 2^-25 next to a row maximum in [2^15, 2^16))
    // run the half operand; there the two paths may differ by the f32 accumulators' rounding, at most one ulp of
    // 2^18 (|output| < 2^18) per 32-wide K step, k*2^-10 in all, and only the excess over that counts.
    double err(const float * a, const float * b, size_t n) override {
        static const bool exact = getenv("GGML_METAL_Q4KT_EXACT") != nullptr && atoi(getenv("GGML_METAL_Q4KT_EXACT")) != 0;
        const double tol_soft = exact || this->n < 64 ? 0.0 : std::ldexp((double) k, -10);
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = std::fabs(a[i] - b[i]);
            e = std::max(e, (int64_t) i/m < 64 ? (d > tol_soft || std::isnan(d) ? d : 0.0) : d);
        }
        return e;
    }

    // the fewest tokens the tensor GEMM takes, as the backend reads GGML_METAL_Q4KT_MIN_NE11 (decimal 9..64, else 17);
    // below it the op must stay on kernel_mul_mm
    static int64_t metal_min_tokens() {
        const char * e = getenv("GGML_METAL_Q4KT_MIN_NE11");
        if (e == nullptr || e[0] == '\0') {
            return 17;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        return *end != '\0' || v < 9 || v > 64 ? 17 : v;
    }

    std::pair<ggml_type, bool> metal_tensor_gemm() override { return { type_a, n >= metal_min_tokens() }; }

    test_mul_mat_kq_paths(ggml_type type_a, int64_t m, int64_t n, int64_t k) : type_a(type_a), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_set_name(a, "a");
        ggml_tensor * a_view = ggml_view_2d(ctx, a, k, m, a->nb[1], 0);
        ggml_set_name(a_view, "a_view");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_sub(ctx, ggml_mul_mat(ctx, a, b), ggml_mul_mat(ctx, a_view, b));
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                std::mt19937 rng(1234);
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (auto & x : v) {
                    x = u(rng);
                }
                // tokens < 64: the half maximum next to f16-subnormal and smaller values (a 2^-30 row window cannot
                // hold them: with GGML_METAL_Q4KT_EXACT=1 the Metal path falls back to the f32 operand for their
                // tile, by default it rounds them to f16 subnormals, see err); the other tokens: rows of
                // very different scales, all-zero rows and values far below the row maximum that still fit
                const float special[] = { 60000.0f, -65504.0f, 65519.0f, 1e-6f, -3e-7f, 1e-9f, -0.0f, 6.1e-5f };
                for (int64_t t = 0; t < n; t++) {
                    float * row = v.data() + t*k;
                    if (t < 64) {
                        for (int64_t i = t % 13; i < k; i += 97) {
                            row[i] = special[(i/97) % (sizeof(special)/sizeof(special[0]))];
                        }
                        continue;
                    }
                    const float scale = t % 5 == 1 ? 1e3f : t % 5 == 2 ? 1e-5f : t % 5 == 3 ? 3e-20f : 1.0f;
                    for (int64_t i = 0; i < k; i++) {
                        row[i] = t % 7 == 4 ? 0.0f : row[i]*scale;
                    }
                    row[t % k] *= 1e-7f;
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};
