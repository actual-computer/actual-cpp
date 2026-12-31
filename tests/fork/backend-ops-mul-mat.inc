// GGML_OP_MUL_MAT — shared activation quantization hazards (CUDA MMQ).
//
// The CUDA backend may quantize a contiguous f32 MUL_MAT input to q8_1 once and
// reuse the bytes for every later MUL_MAT on the same input tensor within a
// single graph evaluation (see ggml_cuda_mul_mat_q_impl in mmq.cu). Two failure
// modes need regression coverage:
//   1. an in-graph write into the input's byte range between two MUL_MATs
//      (a later consumer would read STALE pre-overwrite q8_1 bytes),
//   2. same-input consumers with different quantized weight types (the q8_1
//      layout is a pure function of the weight type; bytes must never be
//      reused across types).
// Both graphs must match the CPU reference: serving stale or wrongly-laid-out
// q8_1 bytes makes the output depend on the wrong INPUT, an O(1) relative
// error — orders of magnitude above the 5e-4 NMSE tolerance used for
// quantized MUL_MAT, which only covers rounding of the correct bytes.
// run_whole_graph() is required: the per-node compare mode evaluates each node
// in its own graph, which fences cross-node reuse by design.

// shared input + in-place write (CPY into a VIEW of the input) between two MUL_MATs
struct test_mul_mat_shared_input_inplace : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_w; // weight type of both consumers
    const int64_t n;        // output columns per weight
    const int64_t k;        // reduction dim
    const int64_t t;        // input rows (src1 rows)

    std::string vars() override {
        return VARS_TO_STR4(type_w, n, k, t);
    }

    double max_nmse_err() override {
        // same tolerance as test_mul_mat with quantized weights: covers backend
        // rounding of the CORRECT bytes only. Stale q8_1 bytes come from a
        // different input (NMSE ~ O(1)), so any reuse bug fails by a wide margin.
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t; // two MUL_MATs
    }

    test_mul_mat_shared_input_inplace(ggml_type type_w = GGML_TYPE_Q8_0,
            int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : type_w(type_w), n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MUL_MAT input (fresh contiguous tensor, written once)
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x); // publisher: quantizes x
        ggml_set_name(y1, "y1");
        // in-graph write INTO x's byte range, between the two MUL_MATs: z is copied
        // into a strided VIEW covering the first n columns of every row of x, so
        // the view's bytes overlap [x->data, +ggml_nbytes(x)) and the copy must
        // invalidate any shared quantization of x.
        ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, t);
        ggml_set_name(z, "z");
        ggml_tensor * v = ggml_view_2d(ctx, x, n, t, x->nb[1], 0);
        ggml_set_name(v, "v");
        ggml_tensor * c = ggml_cpy(ctx, z, v);
        ggml_set_name(c, "c");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x); // must NOT reuse stale q8_1
        ggml_set_name(y2, "y2");
        // y1 (n x t), c (n x t) and y2 (n x t) combine into one output so the CPY
        // stays between the two MUL_MATs in cgraph order (post-order DFS visits
        // src[0] before src[1]). The intervening CPY also breaks any MUL_MAT-pair
        // fusion, forcing y2 through the cross-node shared-quant path.
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, c), y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// shared input reused across graph evaluations: both consumers share the weight type, so the
// shared-quantization entry left by one evaluation matches the first consumer of the next one.
// graph_replay_reps re-randomizes x between evaluations (and the CUDA backend captures and replays
// a graph), so an entry that survives an evaluation boundary produces stale outputs.
struct test_mul_mat_shared_input_replay : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;
    const int64_t t;

    std::string vars() override {
        return VARS_TO_STR4(type_w, n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_shared_input_replay(ggml_type type_w = GGML_TYPE_Q8_0, int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : type_w(type_w), n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// CUDA few-row MMQ (ggml-cuda/mmq-few.cu): an int8 tensor-core kernel for MUL_MAT with 2 to 32 src1 columns, routed
// per device, weight type, row length and column count; GGML_CUDA_MMQ_FEW=0 turns it off, =all takes every mat-mul
// the kernel supports.

// The kernel's shape contract: 1 to 32 columns, rows of whole 256-value units, and a whole number of ring stages per row
// (2 units per stage, 1 for Q6_K, three or four column groups and the 32-row tiles of two column groups on tall matrices).
static bool cuda_mmq_few_shape_supported(ggml_backend_t backend, ggml_type type, int64_t m, int64_t n, int64_t k) {
    const bool tall_type = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
        type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_MXFP4;
    if (!tall_type && type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (n < 1 || n > 32 || k % 256 != 0) {
        return false;
    }
    const int64_t ncg  = (n + 7) / 8;
    const int64_t nsm  = cuda_kq_route_counter(backend, "nsm");
    const bool    tall = tall_type && ncg == 2 && m >= nsm * 32;
    const int64_t units_per_stage = type == GGML_TYPE_Q6_K || ncg > 2 || tall ? 1 : 2;
    return (k / 256) % units_per_stage == 0;
}

// One MUL_MAT with n src1 columns. The kernel must run exactly when the backend routes the shape to it and the shape is
// inside its contract (launch counter), and never otherwise. post_compute_check repeats the product with the kernel
// off: a mat-mul the kernel did not take must not change by a bit, and with `signs` (src1 of +1 and -1 in equal parts,
// which every activation quantizer represents exactly) a mat-mul it took must agree with MMVQ / MMQ to the rounding of
// the src1 scales, which a wrong row, scale or min in the kernel does not.
struct test_mul_mat_few : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;
    const std::array<int64_t, 2> nr;
    const bool weights; // src0 in a weights buffer (the Q8_0 SoA layout on sm_120 and GB10)
    const bool signs;
    int64_t expected = 0;
    bool on_cuda = false;

    std::string vars() override {
        return "mmq_few," + VARS_TO_STR8(type_a, m, n, k, bs, nr, weights, signs);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    // where the kernel does not run, Blackwell's MMQ quantizes src1 of MXFP4 to 4 bits (the tolerance of test_mul_mat);
    // the kernel itself reads 8-bit src1 and keeps the strict one
    double max_nmse_err(ggml_backend_t backend) override {
        if (type_a == GGML_TYPE_MXFP4 && expected == 0 && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat_few(ggml_type type_a, int64_t m, int64_t n, int64_t k, bool weights = false, bool signs = false,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1})
        : type_a(type_a), m(m), n(n), k(k), bs(bs), nr(nr), weights(weights), signs(signs) {}

    bool use_weight_context() override { return weights; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        const int64_t routed = cuda_mmq_few_routed(backend, type_a, k, m, n);
        on_cuda  = routed >= 0;
        expected = routed == 1 && cuda_mmq_few_shape_supported(backend, type_a, m, n, k) ? 1 : 0;
        return nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few", expected }; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (signs && strcmp(t->name, "b") == 0) {
                std::vector<float> v(ggml_nelements(t));
                std::default_random_engine gen(4321);
                std::uniform_int_distribution<int> pick(0, 1);
                for (float & x : v) {
                    x = pick(gen) == 0 ? -1.0f : 1.0f;
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { return build_graph(ctx, ctx); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_4d(weights ? ctx_weights : ctx, type_a, k, m, bs[0], bs[1]);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, bs[0]*nr[0], bs[1]*nr[1]);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (!on_cuda) {
            return true;
        }
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        std::vector<float> on(ggml_nelements(out));
        ggml_backend_tensor_get(out, on.data(), 0, ggml_nbytes(out));

        const int prev = cuda_mmq_few_set_mode(backend, 0);
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        cuda_mmq_few_set_mode(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[few-row MMQ off: compute failed] ");
            return false;
        }
        std::vector<float> off(on.size());
        ggml_backend_tensor_get(out, off.data(), 0, ggml_nbytes(out));

        if (expected == 0) {
            if (memcmp(on.data(), off.data(), on.size() * sizeof(float)) != 0) {
                printf("[a mat-mul few-row MMQ does not take differs from the kernel-off path] ");
                return false;
            }
            return true;
        }
        if (!signs) {
            return true;
        }
        double max_abs = 0.0;
        double max_diff = 0.0;
        for (size_t i = 0; i < on.size(); ++i) {
            max_abs  = std::max(max_abs, fabs((double) off[i]));
            max_diff = std::max(max_diff, fabs((double) on[i] - (double) off[i]));
        }
        // The paths keep the src1 scales in different precision: fp16 in MMVQ, fp32 in MMQ and in this kernel; for the
        // K-quants with mins both tensor-core kernels keep fp16 scales and block sums, which they round differently.
        const double tol = type_a == GGML_TYPE_Q4_K || type_a == GGML_TYPE_Q5_K ? 1e-3 : 2e-4;
        if (!(max_diff <= tol * max_abs)) {
            printf("[few-row MMQ differs from the kernel-off path by %g of %g] ", max_diff, max_abs);
            return false;
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// The route table for an explicit mode (0 off, 1 the device's measured routes, 2 all, 3 upstream's ranges) and compute
// capability, read without the environment or any device; -1 off CUDA.
static int64_t cuda_mmq_few_route_table(ggml_backend_t backend, int mode, int cc, ggml_type type, int64_t k, int64_t m, int64_t n) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using table_t = int64_t (*)(int, int, int, int64_t, int64_t, int64_t);
    auto fn = reg ? (table_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_route_table") : nullptr;
    return fn ? fn(mode, cc, (int) type, k, m, n) : -1;
}

// 1 when the kernel supports the MUL_MAT node on the backend's device, 0 when it declines it, -1 off CUDA.
static int64_t cuda_mmq_few_supported(ggml_backend_t backend, const ggml_tensor * mul_mat) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using supported_t = int64_t (*)(ggml_backend_t, const ggml_tensor *);
    auto fn = reg ? (supported_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_supported") : nullptr;
    return fn ? fn(backend, mul_mat) : -1;
}

// The route table, written out: which mat-muls each device class sends to the kernel by default and under
// GGML_CUDA_MMQ_FEW=upstream. A table edit has to change this list too. Only DGX Spark (compute capability 1210) has
// default routes; every other compute capability routes nothing, so its mat-muls keep MMVQ and MMQ. The case also checks
// that a quantized MUL_MAT with an F16 src1 never reaches the kernel: the backend does not take the op and the kernel's
// own check declines it.
struct test_mul_mat_few_routes : public fork_test_case<TEST_GROUP_GEMM> {
    std::string vars() override { return "mmq_few_routes"; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_mmq_few_route_table(backend, 1, 1210, GGML_TYPE_Q4_K, 5120, 5120, 4) < 0 ? "few-row MMQ: needs a CUDA build with the kernel" : nullptr;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        enum { OFF = 0, ROUTES = 1, ALL = 2, UPSTREAM = 3 };
        static const int gb10 = 1210;
        static const ggml_type kernel_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                                                  GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                                                  GGML_TYPE_MXFP4 };
        bool ok = true;
        const auto expect = [&](int mode, int cc, ggml_type type, int64_t k, int64_t m, int64_t n, int64_t want) {
            const int64_t got = cuda_mmq_few_route_table(backend, mode, cc, type, k, m, n);
            if (got != want) {
                printf("[few-row MMQ route mode=%d cc=%d %s k=%lld m=%lld n=%lld: %lld, expected %lld] ", mode, cc,
                       ggml_type_name(type), (long long) k, (long long) m, (long long) n, (long long) got, (long long) want);
                ok = false;
            }
        };

        // DGX Spark, default
        struct cell { ggml_type type; int64_t k, m, n, want; };
        static const cell gb10_cells[] = {
            { GGML_TYPE_Q6_K, 17408, 5120,  8, 0 }, { GGML_TYPE_Q6_K, 17408, 5120,  9, 1 },
            { GGML_TYPE_Q6_K, 17408, 5120, 32, 1 }, { GGML_TYPE_Q6_K, 17408, 5120, 33, 0 },
            { GGML_TYPE_Q6_K,  8192, 5120,  8, 0 }, { GGML_TYPE_Q6_K,  7936, 5120,  2, 1 },
            { GGML_TYPE_Q6_K,  5120, 5120, 32, 1 }, { GGML_TYPE_Q6_K,  5120, 5120,  1, 0 },
            { GGML_TYPE_Q8_0, 17408, 5120,  2, 1 }, { GGML_TYPE_Q8_0, 17408, 5120, 16, 1 },
            { GGML_TYPE_Q8_0, 17408, 5120, 17, 0 }, { GGML_TYPE_Q8_0,  8192, 5120, 17, 0 },
            { GGML_TYPE_Q8_0,  7936, 5120, 17, 1 }, { GGML_TYPE_Q8_0,  5120, 5120, 32, 1 },
            { GGML_TYPE_Q8_0,  5120, 5120, 33, 0 }, { GGML_TYPE_Q8_0,  5120, 5120,  1, 0 },
            { GGML_TYPE_Q4_K, 17408, 5120,  2, 1 }, { GGML_TYPE_Q4_K, 17408, 5120,  8, 1 },
            { GGML_TYPE_Q4_K, 17408, 5120,  9, 1 }, { GGML_TYPE_Q4_K, 17408, 5120, 24, 1 },
            { GGML_TYPE_Q4_K, 17408, 5120, 25, 0 }, { GGML_TYPE_Q4_K,  7936, 5120, 32, 1 },
            { GGML_TYPE_Q4_K,  8192, 5120, 32, 0 }, { GGML_TYPE_Q4_K,  5120, 5120,  2, 1 },
            { GGML_TYPE_Q4_K,  5120, 5120,  1, 0 }, { GGML_TYPE_Q4_K,  5120, 5120, 33, 0 },
            { GGML_TYPE_Q4_K,  5120,  255,  4, 0 }, { GGML_TYPE_Q4_K,  5120,  256,  4, 1 },
            { GGML_TYPE_Q8_0,  5120,  255,  4, 0 }, { GGML_TYPE_Q8_0,  5120,  256,  4, 1 },
            { GGML_TYPE_Q6_K,  5120,  255,  4, 0 }, { GGML_TYPE_Q6_K,  5120,  256,  4, 1 },
            { GGML_TYPE_Q4_K,  1792, 5120,  4, 0 }, { GGML_TYPE_Q4_K,  2048, 5120,  4, 1 },
            { GGML_TYPE_Q8_0,  1792, 5120,  4, 0 }, { GGML_TYPE_Q8_0,  2048, 5120,  4, 1 },
            { GGML_TYPE_Q6_K,  1792, 5120,  4, 0 }, { GGML_TYPE_Q6_K,  2048, 5120,  4, 1 },
        };
        for (const cell & c : gb10_cells) {
            expect(ROUTES, gb10, c.type, c.k, c.m, c.n, c.want);
        }
        for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4 }) {
            for (int64_t n = 1; n <= 33; ++n) {
                expect(ROUTES, gb10, type, 5120, 5120, n, 0);
            }
        }

        // sm_120 default table
        static const cell sm120_cells[] = {
            { GGML_TYPE_Q4_K,    5120, 5120,  5, 0 }, { GGML_TYPE_Q4_K,    5120, 5120,  6, 1 },
            { GGML_TYPE_Q4_K,    5120, 5120, 24, 1 }, { GGML_TYPE_Q4_K,    5120, 5120, 25, 0 },
            { GGML_TYPE_Q5_K,    5120, 5120,  5, 0 }, { GGML_TYPE_Q5_K,    5120, 5120,  6, 1 },
            { GGML_TYPE_Q5_K,    5120, 5120, 24, 1 }, { GGML_TYPE_Q5_K,    5120, 5120, 25, 0 },
            { GGML_TYPE_Q6_K,    5120, 5120,  7, 0 }, { GGML_TYPE_Q6_K,    5120, 5120,  8, 1 },
            { GGML_TYPE_Q6_K,    5120, 5120, 24, 1 }, { GGML_TYPE_Q6_K,    5120, 5120, 25, 0 },
            { GGML_TYPE_Q8_0,    5120, 5120,  6, 0 }, { GGML_TYPE_Q8_0,    5120, 5120,  7, 1 },
            { GGML_TYPE_Q8_0,    5120, 5120, 32, 1 }, { GGML_TYPE_Q8_0,    5120, 5120, 33, 0 },
            { GGML_TYPE_Q4_K,    5120,  255,  8, 0 }, { GGML_TYPE_Q4_K,    5120,  256,  8, 1 },
            { GGML_TYPE_Q4_K,    1792, 5120,  8, 0 }, { GGML_TYPE_Q4_K,    2048, 5120,  8, 1 },
            { GGML_TYPE_Q4_0,    5120, 5120,  8, 0 },
        };
        for (const cell & c : sm120_cells) {
            expect(ROUTES, 1200, c.type, c.k, c.m, c.n, c.want);
        }
        for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
            for (int64_t n = 1; n <= 33; ++n) {
                expect(ROUTES, 1200, type, 5120, 5120, n, 0);
            }
        }

        // every other compute capability, default: nothing is routed
        for (int cc : { 610, 700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1300 }) {
            for (ggml_type type : kernel_types) {
                for (int64_t k : { 2048, 5120, 17408 }) {
                    for (int64_t m : { 256, 5120 }) {
                        for (int64_t n = 1; n <= 33; ++n) {
                            expect(ROUTES, cc, type, k, m, n, 0);
                        }
                    }
                }
            }
        }

        // upstream's ranges, the same on every compute capability
        struct range { ggml_type type; int64_t n_min, n_max; };
        static const range upstream_ranges[] = {
            { GGML_TYPE_Q3_K, 3, 24 }, { GGML_TYPE_Q5_K, 3, 24 }, { GGML_TYPE_Q4_K,  4, 24 }, { GGML_TYPE_IQ4_NL, 4, 24 },
            { GGML_TYPE_Q6_K, 4, 24 }, { GGML_TYPE_Q8_0, 5, 24 }, { GGML_TYPE_IQ3_S, 5, 24 }, { GGML_TYPE_IQ4_XS, 6, 24 },
            { GGML_TYPE_MXFP4, 3, 16 },
        };
        for (int cc : { 800, 890, 1200, gb10 }) {
            for (const range & r : upstream_ranges) {
                for (int64_t n = 1; n <= 33; ++n) {
                    const int64_t want = n >= r.n_min && n <= r.n_max;
                    expect(UPSTREAM, cc, r.type, 5120, 5120, n, want);
                    expect(UPSTREAM, cc, r.type, 17408, 1, n, want);
                    expect(UPSTREAM, cc, r.type, 1792, 5120, n, 0);
                }
            }
            expect(UPSTREAM, cc, GGML_TYPE_Q4_0, 5120, 5120, 8, 0);
        }

        // off and all
        for (int cc : { 890, 1200, gb10 }) {
            for (ggml_type type : kernel_types) {
                for (int64_t n : { 1, 2, 8, 24, 32 }) {
                    expect(OFF, cc, type, 5120, 5120, n, 0);
                    expect(ALL, cc, type, 5120, 5120, n, n >= 2);
                }
            }
        }

        // GGML_CUDA_MMQ_FEW values: exact tokens only, anything else is not a mode (the backend warns and keeps the default)
        {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            using parse_t = int (*)(const char *);
            auto parse = reg ? (parse_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_parse_mode") : nullptr;
            struct value { const char * text; int want; };
            static const value values[] = {
                { nullptr, ROUTES }, { "", ROUTES }, { "0", OFF }, { "off", OFF }, { "OFF", OFF }, { "false", OFF },
                { "False", OFF }, { "all", ALL }, { "ALL", ALL }, { "upstream", UPSTREAM }, { "0 ", -1 }, { " 0", -1 },
                { "no", -1 }, { "disable", -1 }, { "none", -1 }, { "1", -1 }, { "on", -1 }, { "all ", -1 }, { "00", -1 },
            };
            for (const value & v : values) {
                const int got = parse ? parse(v.text) : -2;
                if (got != v.want) {
                    printf("[GGML_CUDA_MMQ_FEW='%s' parses as %d, expected %d] ", v.text ? v.text : "(unset)", got, v.want);
                    ok = false;
                }
            }
        }

        // the backend's own device follows the table of its class: off DGX Spark and sm_120 nothing is routed by default
        const int prev = cuda_mmq_few_set_mode(backend, ROUTES);
        const bool is_gb10 = cuda_kq_route_counter(backend, "gb10") == 1;
        const bool is_sm120 = cuda_kq_route_counter(backend, "sm120") == 1;
        for (ggml_type type : kernel_types) {
            for (int64_t k : { 2048, 5120, 17408 }) {
                for (int64_t n = 1; n <= 33; ++n) {
                    const int64_t got = cuda_mmq_few_routed(backend, type, k, 5120, n);
                    if (!is_gb10 && !is_sm120 && got != 0) {
                        printf("[few-row MMQ routes %s k=%lld n=%lld by default off DGX Spark / sm_120] ", ggml_type_name(type), (long long) k, (long long) n);
                        ok = false;
                    }
                    if (is_gb10 && got == 1 && cuda_mmq_few_route_table(backend, ROUTES, gb10, type, k, 5120, n) != 1) {
                        printf("[few-row MMQ routes %s k=%lld n=%lld outside the DGX Spark table] ", ggml_type_name(type), (long long) k, (long long) n);
                        ok = false;
                    }
                    if (is_sm120 && got != cuda_mmq_few_route_table(backend, ROUTES, 1200, type, k, 5120, n)) {
                        printf("[few-row MMQ routes %s k=%lld n=%lld outside the sm_120 table] ", ggml_type_name(type), (long long) k, (long long) n);
                        ok = false;
                    }
                }
            }
        }
        cuda_mmq_few_set_mode(backend, prev);

        // a quantized weight with an F16 src1: the backend does not take the op and the kernel declines it, while it
        // supports the same mat-mul with an F32 src1 wherever the device has the kernel
        ggml_init_params params = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context_ptr tmp(ggml_init(params));
        ggml_tensor * w   = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_Q4_K, 2048, 256);
        ggml_tensor * x32 = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F32, 2048, 4);
        ggml_tensor * x16 = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F16, 2048, 4);
        ggml_tensor * y32 = ggml_mul_mat(tmp.get(), w, x32);
        ggml_tensor * y16 = ggml_mul_mat(tmp.get(), w, x16);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(tmp.get(), backend));
        if (!buf) {
            printf("[few-row MMQ: no buffer for the src1 type check] ");
            return false;
        }
        if (ggml_backend_supports_op(backend, y16)) {
            printf("[the backend takes a quantized MUL_MAT with an F16 src1] ");
            ok = false;
        }
        if (cuda_mmq_few_supported(backend, y16) != 0) {
            printf("[few-row MMQ supports an F16 src1] ");
            ok = false;
        }
        // with every supported mat-mul routed, the device query is 1 exactly when the device has the kernel
        const int prev_all = cuda_mmq_few_set_mode(backend, ALL);
        const int64_t device_has_kernel = cuda_mmq_few_routed(backend, GGML_TYPE_Q4_K, 2048, 256, 4);
        cuda_mmq_few_set_mode(backend, prev_all);
        if (cuda_mmq_few_supported(backend, y32) != device_has_kernel) {
            printf("[few-row MMQ does not support the F32 twin of the F16 case] ");
            ok = false;
        }
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// A weight the kernel declines for its alignment: a view of a Q4_K weight that starts 8 bytes into its base (the kernel
// loads rows in 16-byte pieces). The case is routed to the kernel on DGX Spark and with GGML_CUDA_MMQ_FEW=all or
// upstream, and must keep MMVQ (4 columns) or MMQ (13) in every mode: no kernel launch, bitwise equal to the kernel-off
// path.
struct test_mul_mat_few_unaligned_view : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmq_few_unaligned_view," + VARS_TO_STR3(m, n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k;
    }

    test_mul_mat_few_unaligned_view(int64_t m, int64_t n, int64_t k) : m(m), n(n), k(k) {}

    bool use_weight_context() override { return true; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_mmq_few_route_table(backend, 1, 1210, GGML_TYPE_Q4_K, 5120, 5120, 4) < 0 ? "few-row MMQ: needs a CUDA build with the kernel" : nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few", 0 }; }

    void initialize_tensors(ggml_context * ctx) override {
        if (ggml_tensor * b = ggml_get_tensor(ctx, "b")) {
            init_tensor_uniform(b);
        }
        if (ggml_tensor * w_base = ggml_get_tensor(ctx, "w_base")) {
            std::vector<float> wf((size_t) m * k);
            std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
            std::default_random_engine gen(2718);
            for (float & v : wf) {
                v = distribution(gen);
            }
            std::vector<uint8_t> wq(ggml_nbytes(w_base), 0);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), wq.data() + 8, 0, m, k, nullptr);
            ggml_backend_tensor_set(w_base, wq.data(), 0, wq.size());
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w_base = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, m + 1);
        ggml_set_name(w_base, "w_base");
        ggml_tensor * a = ggml_view_2d(ctx, w_base, k, m, w_base->nb[1], 8);
        ggml_set_name(a, "a");
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(b, "b");
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        if (cuda_mmq_few_supported(backend, out) != 0) {
            printf("[few-row MMQ supports a weight view that is not 16-byte aligned] ");
            return false;
        }
        std::vector<float> on(ggml_nelements(out));
        ggml_backend_tensor_get(out, on.data(), 0, ggml_nbytes(out));
        const int prev = cuda_mmq_few_set_mode(backend, 0);
        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        cuda_mmq_few_set_mode(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[few-row MMQ off: compute failed] ");
            return false;
        }
        std::vector<float> off(on.size());
        ggml_backend_tensor_get(out, off.data(), 0, ggml_nbytes(out));
        if (memcmp(on.data(), off.data(), on.size() * sizeof(float)) != 0) {
            printf("[a mat-mul few-row MMQ does not take differs from the kernel-off path] ");
            return false;
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// Two few-row mat-muls of one input: when the kernel takes both and their weight types share a src1 layout (with or
// without block sums), the second reuses the first one's src1 image, and never otherwise (a Q4_K and a Q6_K reader
// each quantize). The stale-image and replay hazards are covered by the shared_input cases at few-row batch sizes.
struct test_mul_mat_few_shared : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_w1;
    const ggml_type type_w2;
    const int64_t n;
    const int64_t k;
    const int64_t t;
    int64_t expected = 0;

    std::string vars() override {
        return "mmq_few_shared," + VARS_TO_STR5(type_w1, type_w2, n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_few_shared(ggml_type type_w1, ggml_type type_w2, int64_t n, int64_t k, int64_t t)
        : type_w1(type_w1), type_w2(type_w2), n(n), k(k), t(t) {}

    const char * unsupported_reason(ggml_backend_t backend) override {
        const auto takes = [&](ggml_type type) {
            return cuda_mmq_few_routed(backend, type, k, n, t) == 1 && cuda_mmq_few_shape_supported(backend, type, n, t, k);
        };
        const auto sums = [](ggml_type type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K; };
        expected = takes(type_w1) && takes(type_w2) && sums(type_w1) == sums(type_w2) ? 1 : 0;
        return nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few_quant_hit", expected }; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w1, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w2, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * out = ggml_add(ctx, ggml_mul_mat(ctx, w1, x), ggml_mul_mat(ctx, w2, x));
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// Q8_0 SoA weight layout (CUDA: default on sm_120 and GB10, off with GGML_CUDA_Q8_0_SOA=0; ggml-cuda/soa.cuh).
//
// The CUDA backend repacks a contiguous Q8_0 weight in a USAGE_WEIGHTS buffer into a per-row
// SoA layout on the first MUL_MAT that reads it. Every case below names the SoA paths it
// must exercise (soa_paths): it fails when one of them did not run, and it is reported as
// not supported when the backend has no enabled SoA path, so it cannot pass vacuously.

// Fills w with the Q8_0 quantization of a fixed pseudo-random n x k matrix (seed picks it).
static std::vector<uint8_t> soa_test_q8_0_bytes(int64_t n, int64_t k, unsigned seed) {
    std::vector<float> wf((size_t) n * k);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::default_random_engine gen(seed);
    for (auto & v : wf) {
        v = distribution(gen);
    }
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, k) * n);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n, k, nullptr);
    return wq;
}

// Largest absolute difference: the bitwise cases compare an all-zero reference, whose
// NMSE would be 0/0.
static double soa_test_max_abs_diff(const float * a, const float * b, size_t n) {
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, fabs((double) a[i] - (double) b[i]));
    }
    return max_abs;
}

// Mat-vecs that share one input and that a backend may run as one group (upstream's MMVQ groups), on Q8_0 weights that an
// earlier batch in the same graph has repacked to the SoA layout. The group kernel reads the GGUF layout only, so where
// the layout is on these must keep the single mat-vec: a group would read the repacked bytes as GGUF blocks.
struct test_mul_mat_group_soa : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;
    const int64_t t; // columns of the shared input, 1 to 4 for a group

    std::string vars() override { return "group_soa," + VARS_TO_STR3(n, k, t); }

    double max_nmse_err() override { return 5e-4; }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * n * k * (2*64 + 5*t);
    }

    test_mul_mat_group_soa(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        return { "repack", "mmvq" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * batch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 64);
        ggml_set_name(batch, "batch");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(x, "x");
        ggml_tensor * w[5];
        for (int i = 0; i < 5; ++i) {
            w[i] = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
            ggml_format_name(w[i], "w%d", i);
        }
        // the batches repack w0 and w1, the others are first read by a mat-vec; then five consecutive mat-vecs on x. Five,
        // because a mat-vec stays out of a group when one of the two nodes after it is an ADD that reads it.
        ggml_tensor * nodes[7] = { ggml_mul_mat(ctx, w[0], batch), ggml_mul_mat(ctx, w[1], batch) };
        for (int i = 0; i < 5; ++i) {
            nodes[2 + i] = ggml_mul_mat(ctx, w[i], x);
        }
        if (gf != nullptr) {
            for (ggml_tensor * node : nodes) {
                ggml_build_forward_expand(gf, node);
            }
        }
        ggml_tensor * out = nodes[2];
        for (int i = 1; i < 5; ++i) {
            out = ggml_add(ctx, out, nodes[2 + i]);
        }
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// SoA readers (MMVQ for t <= 8, MMQ otherwise) against the GGUF readers, bit for bit: the
// same product through w_plain (repacked) and through a row view of a byte-identical
// GGUF base (views are never repacked), subtracted. With `few` the GGUF weight is a plain compute-buffer tensor (never
// repacked either), which the few-row MMQ kernel takes where a view is left to MMVQ / MMQ: where the kernel is routed
// the case compares its SoA reader with its GGUF reader, elsewhere the MMVQ / MMQ readers as before.
struct test_mul_mat_q8_0_soa_bitwise : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim (must be a multiple of 256 for the repack)
    const int64_t t; // input rows (1..8 -> MMVQ, >=9 -> MMQ on sm_120)
    const bool few;

    std::string vars() override {
        return (few ? "mmq_few_soa," : "") + VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * t;
    }

    test_mul_mat_q8_0_soa_bitwise(int64_t n = 1024, int64_t k = 5120, int64_t t = 1, bool few = false)
        : n(n), k(k), t(t), few(few) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        if (few && cuda_mmq_few_routed(backend, GGML_TYPE_Q8_0, k, n, t) == 1 &&
                cuda_mmq_few_shape_supported(backend, GGML_TYPE_Q8_0, n, t, k)) {
            return { "repack", "mmq_few" };
        }
        return { "repack", t <= 8 ? "mmvq" : "mmq" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 1234);
        if (ggml_tensor * a = ggml_get_tensor(ctx, "a")) {
            init_tensor_uniform(a);
        }
        if (ggml_tensor * w_plain = ggml_get_tensor(ctx, "w_plain")) {
            ggml_backend_tensor_set(w_plain, wq.data(), 0, wq.size());
        }
        // the view skips the last 32 rows of w_base, which never enter the product
        if (ggml_tensor * w_base = ggml_get_tensor(ctx, "w_base")) {
            std::vector<uint8_t> wbq(ggml_nbytes(w_base), 0);
            memcpy(wbq.data(), wq.data(), wq.size());
            ggml_backend_tensor_set(w_base, wbq.data(), 0, wbq.size());
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");

        ggml_tensor * w_plain = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w_plain, "w_plain");

        ggml_tensor * w_base = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, few ? n : n + 32);
        ggml_set_name(w_base, "w_base");
        ggml_tensor * w_view = few ? w_base : ggml_view_2d(ctx, w_base, k, n, w_base->nb[1], 0);
        if (!few) {
            ggml_set_name(w_view, "w_view");
        }

        ggml_tensor * y1 = ggml_mul_mat(ctx, w_plain, a);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w_view, a);
        ggml_set_name(y2, "y2");

        ggml_tensor * out = ggml_sub(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// SoA GEMM (mmq-soa-gemm.cu) against the CPU reference. t at or above the device's minimum (sm_120: 2048 with
// t % 128 == 0; GB10: 256 on weights of 2048+ rows and 2048 below, any t padded to whole token tiles) selects the GEMM
// (sliced in 2048-token pieces above 2048, split-K for narrow outputs such as n = 1024); any other t reads the
// repacked weight through the SoA MMQ loader (soa_gemm_expected). The GEMM
// computes MMQ's int32 per-32 dots and differs only in the fp32 accumulation order.
struct test_mul_mat_q8_0_soa_gemm : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n; // weight rows (output columns); multiple of 256 for the GEMM
    const int64_t k; // reduction dim; multiple of 512 for the GEMM
    const int64_t t; // tokens

    std::string vars() override {
        return VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * n * k * t;
    }

    test_mul_mat_q8_0_soa_gemm(int64_t n = 5120, int64_t k = 5120, int64_t t = 2048)
        : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        return { "repack", soa_gemm_expected(backend, n, k, t) == 1 ? "gemm" : "mmq" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// mbarrier-ring main loop of the Q8_0 SoA and int8 Q4_K GEMMs (bitwise to their CTA-barrier loop): every GEMM launch
// of a slice padded to at least the arch's minimum must take it, no smaller one may, and GGML_CUDA_GEMM_RING=0 turns
// it off. Minimums (ggml-cuda/gemm-ring-gate.h): GB10 1024 (Q8_0) / 512 (Q4_K), sm_120 256 for both. rings /
// rings_sm120 are the expected launch counts with the ring on (one per 2048-token slice at or above the minimum;
// split-K slices are one launch); rings_sm120 < 0 means the GEMM does not take the batch on sm_120 (the SoA GEMM needs
// whole tiles of >= 2048 tokens there, the int8 Q4_K GEMM whole 2048-token slices).
struct test_mul_mat_gemm_ring : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type;
    const int64_t n, k, t, rings, rings_sm120;
    bool on_sm120 = false;

    std::string vars() override { return "gemm_ring," + VARS_TO_STR5(type, n, k, t, rings); }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_gemm_ring(ggml_type type, int64_t n, int64_t k, int64_t t, int64_t rings, int64_t rings_sm120)
        : type(type), n(n), k(k), t(t), rings(rings), rings_sm120(rings_sm120) {}

    bool use_weight_context() override { return true; }

    const char * unsupported_reason(ggml_backend_t backend) override {
        on_sm120 = false;
        if (cuda_kq_route_counter(backend, "gb10") == 1) {
            return nullptr;
        }
        if (cuda_kq_route_counter(backend, "sm120") == 1 && rings_sm120 >= 0) {
            const bool takes = type == GGML_TYPE_Q8_0 ? soa_gemm_expected(backend, n, k, t) == 1 :
                q4k_path_counter(backend, "gemm") >= 0 && q4k_takes_batch(backend, t);
            if (takes) {
                on_sm120 = true;
                return nullptr;
            }
        }
        return "needs GB10, or sm_120 with the GEMM taking the batch";
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        std::string env = getenv("GGML_CUDA_GEMM_RING") ? getenv("GGML_CUDA_GEMM_RING") : "";
        for (char & c : env) {
            c = (char) std::tolower((unsigned char) c);
        }
        const bool off = env == "0" || env == "off" || env == "false";
        return { type == GGML_TYPE_Q8_0 ? "soa_ring" : "q4k_ring", off ? 0 : on_sm120 ? rings_sm120 : rings };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, type, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// SoA GEMM batch invariance: the last 3072 of 4096 tokens computed as a 3072-token batch
// (a 2048 slice and a 1024 tail) must equal, bit for bit, the same rows of the 4096-token
// batch (two 2048 slices). n = 1024, k = 5120 picks a split-K count that depends on the
// slice size, so the tail must use the full slice's count.
struct test_mul_mat_q8_0_soa_batch_invariance : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;
    const int64_t t;
    const int64_t skip;

    std::string vars() override {
        return VARS_TO_STR4(n, k, t, skip);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    test_mul_mat_q8_0_soa_batch_invariance(int64_t n = 1024, int64_t k = 5120, int64_t t = 4096, int64_t skip = 1024)
        : n(n), k(k), t(t), skip(skip) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        // a tail that does not take the GEMM here (e.g. ragged on sm_120) has nothing to compare
        return { soa_gemm_expected(backend, n, k, t - skip) == 1 ? "gemm" : "gemm_tail_not_taken" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");

        ggml_tensor * y_full = ggml_mul_mat(ctx, w, a);
        ggml_set_name(y_full, "y_full");
        ggml_tensor * a_tail = ggml_view_2d(ctx, a, k, t - skip, a->nb[1], skip*a->nb[1]);
        ggml_set_name(a_tail, "a_tail");
        ggml_tensor * y_tail = ggml_mul_mat(ctx, w, a_tail);
        ggml_set_name(y_tail, "y_tail");

        ggml_tensor * y_full_tail = ggml_view_2d(ctx, y_full, n, t - skip, y_full->nb[1], skip*y_full->nb[1]);
        ggml_set_name(y_full_tail, "y_full_tail");
        ggml_tensor * out = ggml_sub(ctx, y_full_tail, y_tail);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// Two plain SoA GEMMs on one computed input, not adjacent (no pair fusion), run as a whole graph: the second
// consumer reads the X image the first one published to the shared cache (soa_x_quant). At a ragged t the image is
// padded to whole token tiles, so publisher and consumer must agree on the padded layout.
struct test_mul_mat_q8_0_soa_shared_x : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;
    const int64_t t;

    std::string vars() override {
        return VARS_TO_STR3(n, k, t) + ",shared_x=1";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_soa_shared_x(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        return { "repack", soa_gemm_expected(backend, n, k, t) == 1 ? "gemm" : "mmq" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x = ggml_scale(ctx, a, 0.5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_tensor * s1 = ggml_scale(ctx, y1, 0.25f);
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_tensor * out = ggml_add(ctx, s1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// FFN block on Q8_0 SoA weights: gate/up on one input, swiglu, down. On CUDA the gate/up
// pair and the swiglu -> down pair fuse; t picks the readers: t == 1 the fused-gate MMVQ,
// 2..8 plain MMVQ, below the device's SoA GEMM minimum (GB10: 256 tokens, sm_120: 2048) the fused-gate MMQ (which
// needs a row count that fills the SMs, e.g. n_ff = 12032 on 188 SMs or 8960 on 70; plain MMQ otherwise), at or
// above it the SoA FFN arm (dual gate/up
// tile emitting the down projection's X), or with gate_out (gate also a graph output, so the four nodes cannot
// fuse) the SoA GEMM pair and swiglu arms.
struct test_mul_mat_q8_0_soa_ffn : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t t;
    const bool gate_out;

    std::string vars() override {
        return VARS_TO_STR4(n_embd, n_ff, t, gate_out);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_q8_0_soa_ffn(int64_t n_embd, int64_t n_ff, int64_t t, bool gate_out = false)
        : n_embd(n_embd), n_ff(n_ff), t(t), gate_out(gate_out) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t backend) override {
        if (t == 1) {
            return { "repack", "mmvq_gate", "mmvq" };
        }
        if (t > 1 && cuda_mmq_few_routed(backend, GGML_TYPE_Q8_0, n_embd, n_ff, t) == 1 &&
                cuda_mmq_few_shape_supported(backend, GGML_TYPE_Q8_0, n_ff, t, n_embd)) {
            return { "repack", "mmq_few" };
        }
        if (t <= 8) {
            return { "repack", "mmvq" };
        }
        if (soa_gemm_expected(backend, n_ff, n_embd, t) != 1) {
            const int64_t ntiles = cuda_mmq_fusion_tiles(backend, GGML_TYPE_Q8_0, n_ff, t);
            if (!mmq_fusion_fills_waves(ntiles, cuda_kq_route_counter(backend, "nsm"))) {
                return { "repack", "mmq" };
            }
            return { "repack", "mmq_gate", "mmq" };
        }
        if (gate_out) {
            return { "repack", "gemm_pair", "gemm_swiglu" };
        }
        return { "repack", "gemm_ffn" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");

        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        ggml_set_name(gate, "gate");
        if (gate_out) {
            ggml_set_output(gate);
        }
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
        ggml_set_name(up, "up");
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        ggml_set_name(h, "h");
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// int8 Q4_K GEMM (CUDA GB10 default; mmq-q4k-gemm.cu) against the CPU reference: a plain Q4_K MUL_MAT
// of n >= 2048 rows at t >= the minimum batch must take the GEMM (ragged t is padded to 128-token tiles, t > 2048
// runs as 2048-token slices). In perf mode it is also the crossover probe against MMQ / kqf16 (flag unset).
struct test_mul_mat_q4k_gemm : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n, k, t;

    std::string vars() override { return "q4k_gemm," + VARS_TO_STR3(n, k, t); }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return 2 * n * k * t; }

    test_mul_mat_q4k_gemm(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        return n >= 2048 && q4k_takes_batch(backend, t) ? std::vector<std::string>{ "gemm" } : std::vector<std::string>{};
    }

    // a batch the GEMM declines here (on sm_120: below 2048 tokens or with a ragged tail slice) must not reach it
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        return n >= 2048 && !q4k_takes_batch(backend, t) ? std::vector<std::pair<std::string, int64_t>>{ { "gemm", 0 } }
                                                         : std::vector<std::pair<std::string, int64_t>>{};
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * out = ggml_mul_mat(ctx, w, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// A view of a Q4_K weight that passes every other gate of the int8 Q4_K GEMM (rows 256..256+n of an (n+256)-row weight,
// 2048+ rows, 16-B aligned) must not take it: it keeps master's GB10 route, MMQ (views never take kqf16), with the
// GEMM on or off, against the CPU reference.
struct test_mul_mat_q4k_view : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n, k, t;

    std::string vars() override { return "q4k_view," + VARS_TO_STR3(n, k, t); }
    double max_nmse_err() override { return 5e-4; }

    test_mul_mat_q4k_view(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override { GGML_UNUSED(backend); return { { "gemm", 0 } }; }
    const char * cuda_kq_route() override { return "mmq"; }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n + 256);
        ggml_set_name(w, "w");
        ggml_tensor * w_view = ggml_view_2d(ctx, w, k, n, w->nb[1], 256 * w->nb[1]);
        ggml_set_name(w_view, "w_view");
        ggml_tensor * out = ggml_mul_mat(ctx, w_view, a);
        ggml_set_name(out, "out");
        return out;
    }

    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// int8 Q4_K FFN arm: Q4_K gate/up -> swiglu -> ffn_down (Q4_K: int8 X image, Q6_K: f16 rows for kqf16) against the
// CPU reference. gate_out marks gate as a graph output, which forces the plain GEMMs (and the swiglu arm for Q4_K).
struct test_mul_mat_q4k_ffn : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n_embd, n_ff, t;
    const ggml_type down_type;
    const bool gate_out;
    int64_t kqf16_min = 0;

    std::string vars() override { return "q4k_ffn," + VARS_TO_STR5(n_embd, n_ff, t, down_type, gate_out); }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return 6 * n_embd * n_ff * t; }

    test_mul_mat_q4k_ffn(int64_t n_embd, int64_t n_ff, int64_t t, ggml_type down_type, bool gate_out = false)
        : n_embd(n_embd), n_ff(n_ff), t(t), down_type(down_type), gate_out(gate_out) {}

    bool use_weight_context() override { return true; }

    // the Q6_K ffn_down's fused f16 GEMM minimum on this arch: kqf16_gb10_min_ne11 on GB10, 2048 on sm_120
    const char * unsupported_reason(ggml_backend_t backend) override {
        kqf16_min = cuda_kq_route_counter(backend, "sm120") == 1 ? 2048 : kqf16_gb10_min_ne11(down_type, n_embd);
        return nullptr;
    }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        if (!q4k_takes_batch(backend, t)) {
            return {};
        }
        if (gate_out) {
            return down_type == GGML_TYPE_Q4_K ? std::vector<std::string>{ "gemm", "swiglu" } : std::vector<std::string>{ "gemm" };
        }
        // a Q6_K ffn_down below kqf16's minimum batch stays on MMQ: the GLU arm writes the f32 GLU output for it
        return { down_type == GGML_TYPE_Q4_K ? "ffn" : t >= kqf16_min ? "ffn_f16" : "ffn_f32" };
    }

    // a batch the GEMM declines here (on sm_120: below 2048 tokens or with a ragged tail slice) runs none of its arms
    std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) override {
        if (t < q4k_min_ne11() || q4k_takes_batch(backend, t)) {
            return {};
        }
        return { { "gemm", 0 }, { "ffn", 0 }, { "ffn_f16", 0 }, { "ffn_f32", 0 }, { "swiglu", 0 } };
    }


    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, down_type, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");
        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        ggml_set_name(gate, "gate");
        if (gate_out) {
            ggml_set_output(gate);
        }
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
        ggml_set_name(up, "up");
        ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
        ggml_set_name(h, "h");
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// int8 Q4_K FFN arm against the unfused arms, bit for bit (Q4_K ffn_down): copy 1 fuses into the dual gate/up tile
// that emits down's int8 X image; copy 2 marks its gate as an output, which forces two plain GEMMs, the swiglu
// quantizer and a plain down GEMM. out = y1 - y2 must be exactly 0. t = 3072 is a 2048 slice plus a 1024 tail.
// The Q6_K variant compares the dual tile's f16 rows with the GLU kernel + f16 conversion feeding the same kqf16 GEMM.
// Metal decode fusions against their unfused form, bit for bit: two copies of the same chain on the same inputs,
// the second with an intermediate marked as a graph output (which refuses the fusion); out = y1 - y2 must be 0.
// mode "mm_add": MUL_MAT + residual ADD (the few-row MMA store adds the residual), rows = src1 rows.
// mode "add_rms" / "add_rms_mul" / "add_rms_mul_add": ADD + RMS_NORM (+ MUL by a row weight shared by every row and
// both copies, + a bias ADD), k = row length. type_x is the type of the ADD's first operand, inplace makes the ADD (and the norm) in place, and fused is
// how many times the Metal fusion must fire (copy 1 only, or 0 where the chain must not fuse; mm_add rows > 16 are
// checked in metal_fusion_runs).
struct test_fuse_exact : public fork_test_case<TEST_GROUP_GEMM> {
    const std::string mode;
    const ggml_type type_a;
    const int64_t k, n, rows;
    const ggml_type type_x;
    const bool inplace;
    const int64_t fused;

    std::string vars() override { return VARS_TO_STR7(mode, type_a, k, n, rows, type_x, inplace); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "FUSE_EXACT"; }
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t nel) override {
        double e = 0.0;
        for (size_t i = 0; i < nel; ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                return INFINITY;
            }
            e = std::max(e, (double) std::fabs(a[i] - b[i]));
        }
        return e;
    }
    bool run_whole_graph() override { return true; }
    std::pair<const char *, int64_t> metal_fusion_runs(ggml_backend_t backend) override {
        // more than 16 rows go to the tensor GEMM where it is on; elsewhere the MMA row limit is a tuning choice
        if (mode == "mm_add" && rows > 16) {
            return { "mm_add", metal_q4kt_counter(backend, type_a) >= 0 ? 0 : -1 };
        }
        return { mode == "add_rms_mul_add" ? "add_rms_mul" : mode.c_str(), fused };
    }

    test_fuse_exact(std::string mode, ggml_type type_a, int64_t k, int64_t n, int64_t rows, int64_t fused,
                    ggml_type type_x = GGML_TYPE_F32, bool inplace = false)
        : mode(std::move(mode)), type_a(type_a), k(k), n(n), rows(rows), type_x(type_x), inplace(inplace), fused(fused) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * y[2] = { nullptr, nullptr };
        if (mode == "mm_add") {
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, type_a, k, n);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            ggml_tensor * res = ggml_new_tensor_2d(ctx, type_x, n, rows);
            ggml_set_name(w, "w");
            for (int c = 0; c < 2; ++c) {
                // copy 2 reads x + 0*y1[0] (== x) so the graph reorder cannot move it between copy 1's nodes
                ggml_tensor * xc = c == 0 ? x : ggml_add(ctx, x, ggml_scale(ctx, ggml_view_1d(ctx, y[0], 1, 0), 0.0f));
                ggml_tensor * mm = ggml_mul_mat(ctx, w, xc);
                if (c == 1) {
                    ggml_set_output(mm);
                }
                if (inplace) {
                    y[c] = ggml_add_inplace(ctx, mm, res);
                } else {
                    y[c] = c == 0 ? ggml_add(ctx, mm, res) : ggml_add(ctx, res, mm);
                }
            }
        } else if (mode == "add_rms" || mode == "add_rms_mul" || mode == "add_rms_mul_add") {
            // s = a + b, y = rms_norm(s) (* w); out = (y1 - y2) + (s1 - s2)
            ggml_tensor * a = ggml_new_tensor_2d(ctx, type_x, k, rows);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
            ggml_tensor * sc[2] = { nullptr, nullptr };
            for (int c = 0; c < 2; ++c) {
                ggml_tensor * ac = c == 0 ? a : ggml_add(ctx, a, ggml_scale(ctx, ggml_view_1d(ctx, y[0], 1, 0), 0.0f));
                if (inplace && c == 0) {
                    // an in-place ADD must not overwrite the leaf copy 2 reads
                    ac = ggml_scale(ctx, a, 1.0f);
                }
                sc[c] = inplace ? ggml_add_inplace(ctx, ac, b) : ggml_add(ctx, ac, b);
                ggml_tensor * nrm = ggml_rms_norm(ctx, sc[c], 1e-6f);
                // master's RMS_NORM + MUL + ADD kernel is not bitwise its unfused form, so that chain is checked by the
                // fusion count alone with both copies left fusable
                if (c == 1 && mode != "add_rms_mul_add") {
                    ggml_set_output(nrm);
                }
                y[c] = mode == "add_rms" ? nrm : ggml_mul(ctx, nrm, w);
                if (mode == "add_rms_mul_add") {
                    y[c] = ggml_add(ctx, y[c], bias);
                }
            }
            ggml_tensor * out = ggml_add(ctx, ggml_sub(ctx, y[0], y[1]), ggml_sub(ctx, sc[0], sc[1]));
            ggml_set_name(out, "out");
            return out;
        } else {
            GGML_ABORT("unknown mode");
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_mul_mat_q4k_ffn_exact : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n_embd, n_ff, t;
    const ggml_type down_type;

    std::string vars() override { return "q4k_ffn_exact," + VARS_TO_STR4(n_embd, n_ff, t, down_type); }
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t n) override { return soa_test_max_abs_diff(a, b, n); }

    test_mul_mat_q4k_ffn_exact(int64_t n_embd, int64_t n_ff, int64_t t, ggml_type down_type)
        : n_embd(n_embd), n_ff(n_ff), t(t), down_type(down_type) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> q4k_paths(ggml_backend_t backend) override {
        if (!q4k_takes_batch(backend, t)) {
            return {};
        }
        return down_type == GGML_TYPE_Q4_K ? std::vector<std::string>{ "ffn", "gemm", "swiglu" }
                                           : std::vector<std::string>{ "ffn_f16", "gemm" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override { GGML_UNUSED(ctx); GGML_ABORT("needs the weight context"); }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, down_type, n_ff, n_embd);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
            if (c == 1) {
                ggml_set_output(gate);
            }
            ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
            ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
            y[c] = ggml_mul_mat(ctx, w_down, h);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override { GGML_UNUSED(tensor); return ggml_op_name(GGML_OP_MUL_MAT); }
};

// SoA FFN arm against the unfused arms, bit for bit: two copies of the FFN block on the same
// x and weights. Copy 1 (gate, up, swiglu, down) fuses into the dual gate/up tile that emits
// down's X; copy 2 marks its gate as a graph output, which forces the GEMM pair, the swiglu
// quantizer and a plain down GEMM. out = y1 - y2 must be exactly 0. t = 3072 is a 2048
// slice plus a 1024 tail. post_compute_check then puts an Inf into a few rows of x, which
// makes those rows of gate/up all NaN (Xd = inf, q = 0, 0 * inf), and requires the two
// copies to agree there too (the swiglu quantizer maps an all-NaN 32-block to d = 0).
struct test_mul_mat_q8_0_soa_ffn_exact : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t t;

    std::string vars() override {
        return "soa_ffn_exact," + VARS_TO_STR3(n_embd, n_ff, t);
    }

    double max_nmse_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        return soa_test_max_abs_diff(a, b, n);
    }

    test_mul_mat_q8_0_soa_ffn_exact(int64_t n_embd, int64_t n_ff, int64_t t)
        : n_embd(n_embd), n_ff(n_ff), t(t) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "gemm_ffn", "gemm_pair", "gemm_swiglu" };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_set_name(x, "x");
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_gate, "w_gate");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_embd, n_ff);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n_ff, n_embd);
        ggml_set_name(w_down, "w_down");

        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
            ggml_set_name(gate, c == 0 ? "gate1" : "gate2");
            if (c == 1) {
                ggml_set_output(gate);
            }
            ggml_tensor * up = ggml_mul_mat(ctx, w_up, x);
            ggml_tensor * h = ggml_swiglu_split(ctx, gate, up);
            y[c] = ggml_mul_mat(ctx, w_down, h);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        ggml_tensor * x     = ggml_get_tensor(ctx, "x");
        ggml_tensor * gate2 = ggml_get_tensor(ctx, "gate2");
        ggml_tensor * out   = ggml_get_tensor(ctx, "out");
        const std::vector<int64_t> rows = { 5, std::min<int64_t>(2047, t - 1), t - 1 };
        for (int64_t r : rows) {
            const float inf = INFINITY;
            ggml_backend_tensor_set(x, &inf, r * x->nb[1] + 37 * sizeof(float), sizeof(float));
        }
        const int64_t ffn_before = soa_path_counter(backend, "gemm_ffn");
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            printf("[Inf rows: compute failed] ");
            return false;
        }
        if (soa_path_counter(backend, "gemm_ffn") <= ffn_before) {
            printf("[Inf rows: gemm_ffn did not run] ");
            return false;
        }
        const std::vector<float> g = tensor_to_float(gate2);
        for (int64_t r : rows) {
            for (int64_t i = 0; i < n_ff; ++i) {
                if (!std::isnan(g[r * n_ff + i])) {
                    printf("[Inf rows: gate row %" PRId64 " is not all NaN] ", r);
                    return false;
                }
            }
        }
        const std::vector<float> o = tensor_to_float(out);
        for (size_t i = 0; i < o.size(); ++i) {
            if (!(o[i] == 0.0f)) {
                printf("[Inf rows: fused and unfused differ at %zu (%f)] ", i, o[i]);
                return false;
            }
        }
        return true;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GET_ROWS from a Q8_0 weight that a MUL_MAT earlier in the same graph repacked: the SoA
// get_rows kernel must return the same rows as the CPU reads from the GGUF bytes.
struct test_get_rows_q8_0_soa : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;
    const int64_t n_rows;

    std::string vars() override {
        return VARS_TO_STR3(n, k, n_rows);
    }

    test_get_rows_q8_0_soa(int64_t n = 512, int64_t k = 1024, int64_t n_rows = 7) : n(n), k(k), n_rows(n_rows) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "get_rows" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> ids(ggml_nelements(t));
                for (size_t i = 0; i < ids.size(); ++i) {
                    ids[i] = (int32_t) ((i * 37 + 5) % n);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        ggml_set_name(ids, "ids");

        // the MUL_MAT (which repacks w) runs before the GET_ROWS
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y, "y");
        if (gf) {
            ggml_build_forward_expand(gf, y);
        }

        ggml_tensor * rows = ggml_get_rows(ctx, w, ids);
        ggml_set_name(rows, "rows");
        ggml_tensor * out = ggml_add(ctx, rows, ggml_sum(ctx, y));
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_GET_ROWS);
    }
};

// Host byte paths on a repacked Q8_0 weight: after a MUL_MAT repacked it, get_tensor (full,
// partial, through a row view, 2-D) must return the original GGUF bytes, and partial and
// full set_tensor must leave a tensor that reads back as what was written.
struct test_q8_0_soa_tensor_io : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return VARS_TO_STR2(n, k);
    }

    test_q8_0_soa_tensor_io(int64_t n = 64, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack" };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 99);
                ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * w_rows = ggml_view_2d(ctx_weights, w, k, 4, w->nb[1], 7*w->nb[1]);
        ggml_set_name(w_rows, "w_rows");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        ggml_tensor * w      = ggml_get_tensor(ctx_weights, "w");
        ggml_tensor * w_rows = ggml_get_tensor(ctx_weights, "w_rows");
        const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 99);
        const size_t row = w->nb[1];
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };

        std::vector<uint8_t> got(wq.size());
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == wq, "full get_tensor differs from the GGUF bytes");

        const size_t off = 3*row + 5, size = 2*row + 11;
        std::vector<uint8_t> part(size);
        ggml_backend_tensor_get(w, part.data(), off, size);
        check(memcmp(part.data(), wq.data() + off, size) == 0, "partial get_tensor differs");

        std::vector<uint8_t> view_bytes(ggml_nbytes(w_rows));
        ggml_backend_tensor_get(w_rows, view_bytes.data(), 0, view_bytes.size());
        check(memcmp(view_bytes.data(), wq.data() + 7*row, view_bytes.size()) == 0, "row-view get_tensor differs");

        const size_t n_copies = 5, size_2d = 40, stride = 2*row + 3;
        std::vector<uint8_t> got_2d(n_copies * size_2d);
        ggml_backend_tensor_get_2d(w, got_2d.data(), 17, size_2d, n_copies, stride, size_2d);
        for (size_t i = 0; i < n_copies; ++i) {
            check(memcmp(got_2d.data() + i*size_2d, wq.data() + 17 + i*stride, size_2d) == 0, "get_tensor_2d differs");
        }

        // partial write: the rest of the tensor must keep its values
        std::vector<uint8_t> expect = wq;
        for (size_t i = 0; i < 100; ++i) {
            expect[row + i] = (uint8_t) (expect[row + i] ^ 0x5a);
        }
        ggml_backend_tensor_set(w, expect.data() + row, row, 100);
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == expect, "partial set_tensor + get_tensor differs");

        // full write of a repacked tensor: repack again, then overwrite everything
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        const int64_t repacks = soa_path_counter(backend, "repack");
        check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "recompute failed");
        check(soa_path_counter(backend, "repack") > repacks, "recompute did not repack");
        ggml_backend_tensor_set(w, expect.data(), 0, expect.size());
        ggml_backend_tensor_get(w, got.data(), 0, got.size());
        check(got == expect, "full set_tensor + get_tensor differs");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// Computes gf once on backend (a replay when a CUDA graph is active) and compares the
// output node against a fresh CPU graph whose tensors hold the backend's CURRENT bytes
// (a marked Q8_0 SoA weight is converted back to GGUF bytes by get_tensor). Returns
// false and prints when the outputs differ.
static bool soa_test_verify_vs_cpu(ggml_backend_t backend, ggml_cgraph * gf, ggml_context * ctx, const char * what) {
    ggml_tensor * out = ggml_get_tensor(ctx, "out");
    if (out == nullptr) {
        return false;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
    if (cpu == nullptr) {
        return false;
    }
    struct soa_verify_ud {
        double       max_nmse;
        bool         ok;
        const char * what;
    } ud = { 5e-4, true, what };
    auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
        GGML_UNUSED(index);
        soa_verify_ud * ud = (soa_verify_ud *) user_data;
        std::vector<float> f1 = tensor_to_float(t1);
        std::vector<float> f2 = tensor_to_float(t2);
        double err = nmse(f1.data(), f2.data(), f1.size());
        for (size_t i = 0; i < f1.size(); ++i) {
            if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                err = 1e100;
                break;
            }
        }
        if (err > ud->max_nmse) {
            printf("[%s: output differs from CPU, NMSE = %.3e > %.0e] ", ud->what, err, ud->max_nmse);
            ud->ok = false;
        }
        return true;
    };
    const bool cmp = ggml_backend_compare_graph_backend(backend, cpu.get(), gf, callback, &ud, &out, 1);
    return cmp && ud.ok;
}

// the layout-epoch term in ggml_cuda_graph_update_required is
// the only guard against replaying a CUDA graph that was captured before a Q8_0 weight
// changed layout. This case builds a decode-shape graph (ne11 = 1, the shape CUDA
// graphs capture) over a repacked weight, runs it until the backend captures and replays,
// then rewrites the weight with a partial and a full set_tensor. After each rewrite it
// recomputes until the backend captures and replays the NEW layout, and every verified
// compute is compared against a CPU reference built from the bytes written last, so a
// stale replay of the pre-rewrite graph fails. Requires CUDA graphs to be enabled.
struct test_q8_0_soa_graph_replay : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n; // weight rows (output features); > 5 so the partial write misses some
    const int64_t k; // reduction dim; multiple of 256

    std::string vars() override {
        return "soa_replay," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k;
    }

    test_q8_0_soa_graph_replay(int64_t n = 256, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "repack", "mmvq" };
    }

    // 6 computes: direct (repack), direct (stable), capture, then three replays
    int graph_replay_reps() override { return 6; }

    bool run_whole_graph() override { return true; }

    bool w_written = false;

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                // written once, before the first compute; later calls must not touch w,
                // because every write to the marked tensor bumps the layout epoch and
                // would itself force the rebuild this case is there to test
                if (!w_written) {
                    w_written = true;
                    const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 1234);
                    ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
                }
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx);
        ggml_tensor * w = ggml_get_tensor(ctx_weights, "w");
        const size_t row = w->nb[1];
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };
        auto run_graph = [&]() {
            return ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        };

        const int64_t repacks = soa_path_counter(backend, "repack");
        const int64_t refuses = soa_path_counter(backend, "refuse");

        // partial rewrite between replays: prepare_write restores GGUF bytes on the
        // device and bumps the epoch; the next compute must run directly and repack,
        // and the capture after it must bake in the new layout
        const std::vector<uint8_t> wq2 = soa_test_q8_0_bytes(n, k, 4242);
        ggml_backend_tensor_set(w, wq2.data() + 2*row, 2*row, 3*row);
        check(run_graph(), "compute after the partial write failed");
        check(soa_path_counter(backend, "repack") == repacks + 1, "the partial write was not repacked");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "partial-write replay"), "replay after the partial write differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "partial-write replay 2"), "replay after the partial write differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks + 1, "unexpected extra repack after the partial write");
        check(soa_path_counter(backend, "refuse") == refuses, "capture refused a repack of a marked weight");

        // full rewrite: clears the mark without unpacking, same re-sequence
        const std::vector<uint8_t> wq3 = soa_test_q8_0_bytes(n, k, 777);
        ggml_backend_tensor_set(w, wq3.data(), 0, wq3.size());
        check(run_graph(), "compute after the full write failed");
        check(soa_path_counter(backend, "repack") == repacks + 2, "the full write was not repacked");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(run_graph(), "compute failed");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "full-write replay"), "replay after the full write differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "full-write replay 2"), "replay after the full write differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks + 2, "unexpected extra repack after the full write");
        check(soa_path_counter(backend, "refuse") == refuses, "capture refused a repack of a marked weight (2)");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// a weight whose FIRST use happens while the stream is
// capturing must not be repacked (a repack recorded into the graph would rerun on every
// replay); the captured graph keeps the GGUF readers and the output must still match
// the CPU reference, on the capturing call and on every later replay. The weight buffer
// is held at USAGE_COMPUTE (ineligible) for the first compute and switched to
// USAGE_WEIGHTS right before the capturing call, so ensure() meets an eligible,
// unmarked weight exactly while capturing and refuses. Requires CUDA graphs enabled;
// with graphs disabled the 'refuse' path cannot run and the case fails loudly.
struct test_q8_0_soa_capture_refusal : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;
    int w_inits = 0;

    std::string vars() override {
        return "soa_refuse," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k;
    }

    test_q8_0_soa_capture_refusal(int64_t n = 512, int64_t k = 512) : n(n), k(k) {}

    bool use_weight_context() override { return true; }

    std::vector<std::string> soa_paths(ggml_backend_t) override {
        return { "refuse" };
    }

    // 4 computes: direct (GGUF readers, weight ineligible), capture (repack refused,
    // GGUF kernel captured), then two replays of the refused-repack graph
    int graph_replay_reps() override { return 4; }

    bool run_whole_graph() override { return true; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "w") == 0) {
                // the first compute runs with the weight ineligible; the second (the
                // capturing one, warmup needs two stable calls) meets it eligible and
                // unmarked. Later calls must not write w: that would change the path.
                if (++w_inits == 1) {
                    ggml_backend_buffer_set_usage(t->buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                    const std::vector<uint8_t> wq = soa_test_q8_0_bytes(n, k, 555);
                    ggml_backend_tensor_set(t, wq.data(), 0, wq.size());
                } else if (w_inits == 2) {
                    ggml_backend_buffer_set_usage(t->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                }
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        ggml_set_name(out, "out");
        return out;
    }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        bool ok = true;
        auto check = [&](bool cond, const char * what) {
            if (!cond) {
                printf("[%s] ", what);
                ok = false;
            }
        };
        const int64_t repacks = soa_path_counter(backend, "repack");
        const int64_t refuses = soa_path_counter(backend, "refuse");
        check(refuses > 0, "no repack was refused during capture");
        // later replays of the graph captured at the refused repack
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "capture-refusal replay"), "replay after the refused repack differs from the CPU reference");
        check(soa_test_verify_vs_cpu(backend, gf, ctx, "capture-refusal replay 2"), "replay after the refused repack differs from the CPU reference (2)");
        check(soa_path_counter(backend, "repack") == repacks, "the weight was repacked despite the capture refusal");
        check(soa_path_counter(backend, "refuse") == refuses, "the refusal count changed after capture");
        return ok;
    }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

struct test_mul_mat_shared_input : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim
    const int64_t t; // input rows (src1 rows)

    std::string vars() override {
        return VARS_TO_STR3(n, k, t);
    }

    double max_nmse_err() override {
        // see test_mul_mat_shared_input_inplace: only correct-byte rounding
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 4 * 2 * n * k * t; // four MUL_MATs
    }

    test_mul_mat_shared_input(int64_t n = 1024, int64_t k = 5120, int64_t t = 512)
        : n(n), k(k), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MUL_MAT input; four consumers in cgraph order:
        //   y1 = mul_mat(w8a, x)  — publishes the q8_1 bytes for Q8_0 layout
        //   y2 = mul_mat(w8b, x)  — same weight type: must reuse them
        //   y3 = mul_mat(w4k, x)  — Q4_K needs a different q8_1 layout: must
        //                           quantize again, never reuse the Q8_0 bytes
        //   y4 = mul_mat(w6k, x)  — Q6_K: yet another layout
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_set_name(a, "a");
        ggml_tensor * x   = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w8a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8a, "w8a");
        ggml_tensor * w8b = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8b, "w8b");
        ggml_tensor * w4k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w4k, "w4k");
        ggml_tensor * w6k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_set_name(w6k, "w6k");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w8a, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w8b, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * y3 = ggml_mul_mat(ctx, w4k, x);
        ggml_set_name(y3, "y3");
        ggml_tensor * y4 = ggml_mul_mat(ctx, w6k, x);
        ggml_set_name(y4, "y4");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, y1, y2), y3), y4);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// GGML_OP_MUL_MAT — MMVQ (decode-path) shared activation quantization.
//
// The CUDA backend may also quantize a contiguous f32 MUL_MAT input to q8_1
// once and reuse the bytes for every later MMVQ on the same input tensor
// within a single graph evaluation (see ggml_cuda_mul_mat_vec_q_shared in
// mmvq.cu) -- unlike the MMQ cache above, the MMVQ q8_1 layout does not depend
// on the weight type, so consumers of ANY quantized weight type share the same
// bytes. The same two failure modes need coverage (in-graph write into the
// input's byte range between two MMVQs; reuse of stale bytes across graph
// evaluations), plus an exactness case: a cache-hit matmul must be BITWISE
// identical to a fresh quantization of the same input bytes.

// shared input across consumers with different quantized weight types (decode shapes: t = 1)
struct test_mul_mat_mmvq_shared_input : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n; // output columns per weight
    const int64_t k; // reduction dim

    std::string vars() override {
        return "mmvq_shared," + VARS_TO_STR2(n, k);
    }

    double max_nmse_err() override {
        // see test_mul_mat_shared_input_inplace: only correct-byte rounding
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 3 * 2 * n * k; // three MUL_MATs
    }

    test_mul_mat_mmvq_shared_input(int64_t n = 1024, int64_t k = 5120)
        : n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // x: publishable f32 MMVQ input (fresh contiguous tensor, written once);
        // three consumers in cgraph order:
        //   y1 = mul_mat(w4k, x) — publishes the q8_1 bytes
        //   y2 = mul_mat(w8, x)  — different weight type, same layout: must reuse them
        //   y3 = mul_mat(w6k, x) — another weight type: must reuse them too
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x   = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w4k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w4k, "w4k");
        ggml_tensor * w8  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        ggml_set_name(w8, "w8");
        ggml_tensor * w6k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_set_name(w6k, "w6k");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w4k, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w8, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * y3 = ggml_mul_mat(ctx, w6k, x);
        ggml_set_name(y3, "y3");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, y2), y3);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MMVQ shared quantization exactness: the cache-hit matmul must be BITWISE
// identical to a fresh quantization of byte-identical input. y_hit consumes
// the cached q8_1 (second consumer of x); y_fresh consumes a fresh CPY of x
// (first consumer of xc, own quantization). Both backends compute
// 0*y_pub + (y_hit - y_fresh), which is exactly 0 iff the shared bytes equal
// a fresh quantization (CPU: identical f32 matmuls; CUDA: identical q8_1).
struct test_mul_mat_mmvq_shared_exact : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_exact," + VARS_TO_STR2(n, k);
    }

    // exact comparison, not NMSE: any byte difference in the shared q8_1 is O(1)
    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t) override {
        // compare against an exactly-zero reference on both backends
        double result = 0.0;
        for (int64_t i = 0; i < n_out; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 3 * 2 * n * k; // three MUL_MATs
    }

    test_mul_mat_mmvq_shared_exact(int64_t n = 1024, int64_t k = 5120)
        : n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w, "w");
        ggml_tensor * xc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(xc, "xc");
        // x and xc are byte-identical; a different tensor object and allocation.
        // Expanded explicitly: y_fresh alone would not pull the CPY into the graph.
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx, x, xc));
        }
        ggml_tensor * y_fresh = ggml_mul_mat(ctx, w, xc);
        ggml_set_name(y_fresh, "y_fresh");
        ggml_tensor * y_pub = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y_pub, "y_pub");
        // y_pub must precede y_hit in node order, otherwise y_hit publishes and
        // the compare never sees a cache hit
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, y_pub);
        }
        // hit: second consumer of x reuses the shared q8_1 bytes
        ggml_tensor * y_hit = ggml_mul_mat(ctx, w, x);
        ggml_set_name(y_hit, "y_hit");
        // keep the publisher in the graph without polluting the exact compare
        ggml_tensor * zero = ggml_scale(ctx, y_pub, 0.0f);
        ggml_set_name(zero, "zero");
        out = ggml_add(ctx, ggml_sub(ctx, y_hit, y_fresh), zero);
        ggml_set_name(out, "out");
        n_out = n;
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }

  private:
    ggml_tensor * out = nullptr;
    int64_t n_out = 0;
};

// MMVQ shared quantization must not key on the per-expert stack slices of the
// CUDA MUL_MAT_ID fallback loop (taken when MMQ declines the expert type, e.g.
// IQ1_M, or in GGML_CUDA_FORCE_CUBLAS builds). With every token routed to
// expert 0, two MUL_MAT_ID nodes present the same stack slice address, the same
// sorted-buffer address and the same ne11 to MMVQ, so a keyed hit in the second
// node would read the first node's q8_1 bytes. The stale-hit shape needs
// n_tokens above the direct MMVQ-with-ids limit for the type and at most
// MMVQ_MAX_BATCH_SIZE (Q3_K on Turing+: 6..8), so it only reaches the fallback
// in FORCE_CUBLAS builds; default builds run the same graph through MMQ.
struct test_mul_mat_id_mmvq_shared_fallback : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_a;
    const int n_mats;
    const int n_used;
    const int64_t m;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_id_fallback," + VARS_TO_STR6(type_a, n_mats, n_used, m, n, k);
    }

    // the output node is a CONCAT; report under MUL_MAT_ID so `-o MUL_MAT_ID` selects it
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_mul_mat_id_mmvq_shared_fallback(ggml_type type_a = GGML_TYPE_Q3_K, int n_mats = 4, int n_used = 1,
            int64_t m = 512, int64_t n = 6, int64_t k = 256)
        : type_a(type_a), n_mats(n_mats), n_used(n_used), m(m), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        ggml_set_name(ids, "view_of_ids");
        ggml_tensor * b0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        ggml_set_name(b0, "b0");
        ggml_tensor * b1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n);
        ggml_set_name(b1, "b1");
        ggml_tensor * y0 = ggml_mul_mat_id(ctx, as, b0, ids);
        ggml_set_name(y0, "y0");
        if (gf != nullptr) {
            ggml_build_forward_expand(gf, y0);
        }
        ggml_tensor * y1 = ggml_mul_mat_id(ctx, as, b1, ids);
        ggml_set_name(y1, "y1");
        ggml_tensor * out = ggml_concat(ctx, y0, y1, 1);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // route every token to expert 0 first, the rest in order
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i % n_mats;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool run_whole_graph() override { return true; }
};

// MMVQ shared quantization, in-graph write into the input's byte range between
// two consumers (decode twin of test_mul_mat_shared_input_inplace): a CPY into
// a strided VIEW of x between the two matvecs must invalidate the shared q8_1.
struct test_mul_mat_mmvq_shared_inplace : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_inplace," + VARS_TO_STR3(type_w, n, k);
    }

    double max_nmse_err() override {
        // stale q8_1 bytes come from a different input (NMSE ~ O(1))
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k; // two MUL_MATs
    }

    test_mul_mat_mmvq_shared_inplace(ggml_type type_w = GGML_TYPE_Q4_K,
            int64_t n = 1024, int64_t k = 5120)
        : type_w(type_w), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x); // publisher: quantizes x
        ggml_set_name(y1, "y1");
        // in-graph write INTO x's byte range, between the two MUL_MATs
        ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
        ggml_set_name(z, "z");
        ggml_tensor * v = ggml_view_2d(ctx, x, n, 1, x->nb[1], 0);
        ggml_set_name(v, "v");
        ggml_tensor * c = ggml_cpy(ctx, z, v);
        ggml_set_name(c, "c");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x); // must NOT reuse stale q8_1
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, y1, c), y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MMVQ shared quantization across graph evaluations (decode twin of
// test_mul_mat_shared_input_replay): graph_replay_reps re-randomizes x between
// evaluations, so an entry that survives an evaluation boundary produces stale
// outputs.
struct test_mul_mat_mmvq_shared_replay : public fork_test_case<TEST_GROUP_GEMM> {
    const ggml_type type_w;
    const int64_t n;
    const int64_t k;

    std::string vars() override {
        return "mmvq_shared_replay," + VARS_TO_STR3(type_w, n, k);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k; // two MUL_MATs
    }

    test_mul_mat_mmvq_shared_replay(ggml_type type_w = GGML_TYPE_Q4_K,
            int64_t n = 1024, int64_t k = 5120)
        : type_w(type_w), n(n), k(k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, type_w, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        ggml_tensor * out = ggml_add(ctx, y1, y2);
        ggml_set_name(out, "out");
        return out;
    }

    bool run_whole_graph() override { return true; }
    int graph_replay_reps() override { return 2; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};
// decode-stack adjacent Q4_K matvec pair: two MUL_MATs reading the same src1
// back to back (activation-reuse pair path), plus a variant where src1 is
// overwritten in place between the two matvecs, which must not reuse the
// stale activation. Geometry matches ggml_cuda_try_mul_mat_vec_q_pair:
// f32 contiguous src1 with 5 rows, Q4_K weights in a USAGE_WEIGHTS buffer.
struct test_mul_mat_vec_pair : public fork_test_case<TEST_GROUP_GEMM> {
    const int64_t k;  // reduction dim
    const int64_t n;  // weight rows (odd: matvec row tail)
    const int mode;   // 0: plain adjacent pair, 1: src1 overwritten in place between the matvecs

    std::string vars() override {
        return "mmvq_pair," + VARS_TO_STR3(k, n, mode);
    }

    double max_nmse_err() override {
        // quantized-weight matvec tolerance; a stale-activation reuse is O(1) NMSE
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 2 * n * k * 5; // two MUL_MATs over a 5-row input
    }

    bool run_whole_graph() override { return true; }

    bool use_weight_context() override { return true; }

    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return "MUL_MAT_VEC_PAIR";
    }

    test_mul_mat_vec_pair(int64_t k = 5120, int64_t n = 129, int mode = 0) : k(k), n(n), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(ctx_weights);
        // x: publishable f32 matvec input with 5 rows, produced by the graph
        // so it is written exactly once before the matvecs
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 5);
        ggml_set_name(a, "a");
        ggml_tensor * x  = ggml_rms_norm(ctx, a, 1e-5f);
        ggml_set_name(x, "x");
        // Q4_K weights in the weight context so the buffer is USAGE_WEIGHTS
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w1, "w1");
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q4_K, k, n);
        ggml_set_name(w2, "w2");
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, x);
        ggml_set_name(y1, "y1");
        if (mode == 1) {
            // overwrite x in place between the two matvecs: the second matvec
            // reads the updated bytes and must never see a stale quantized
            // activation of the pre-write values
            ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 5);
            ggml_set_name(z, "z");
            ggml_tensor * s = ggml_add_inplace(ctx, x, z);
            ggml_set_name(s, "s");
            ggml_tensor * y2 = ggml_mul_mat(ctx, w2, s);
            ggml_set_name(y2, "y2");
            return ggml_add(ctx, y1, y2);
        }
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, x);
        ggml_set_name(y2, "y2");
        return ggml_add(ctx, y1, y2);
    }
};
