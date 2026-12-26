struct test_rms_silu_projection : public fork_test_case<TEST_GROUP_FUSION> {
    const int64_t cols, tokens;
    const int mode;
    test_rms_silu_projection(int64_t cols, int64_t tokens, int mode) : cols(cols), tokens(tokens), mode(mode) {}
    std::string vars() override { return "rms_silu_projection," + VARS_TO_STR3(cols, tokens, mode); }
    bool run_whole_graph() override { return true; }
    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name != "norm_input" && name != "norm_weight" && name != "projection_input" && name != "projection_weight") {
                continue;
            }
            if ((name == "norm_input" || name == "norm_weight") && mode != 6 && mode != 12) {
                continue;
            }
            std::vector<float> data(ggml_nelements(t));
            for (size_t i = 0; i < data.size(); ++i) {
                // Unit Q8 scales keep this fusion oracle independent of matmul dequantization rounding.
                data[i] = name == "projection_weight" ? (i%32 == 0 ? 127.0f : float(int((i*17)%255) - 127)) :
                    ((i*13 + i/7)%3 == 0 ? -1.0f : 1.0f);
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                std::vector<uint8_t> packed(ggml_nbytes(t));
                ggml_quantize_chunk(t->type, data.data(), packed.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
                ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
            }
        }
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mode == 1 ? 2*cols : cols, 4, tokens);
        ggml_set_name(x, "norm_input");
        if (mode == 1) {
            x = ggml_view_3d(ctx, x, cols, 4, tokens, x->nb[1], x->nb[2], 0);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, x, mode == 6 || mode == 12 ? 0.0f : 1e-6f);
        if (mode == 7) {
            ggml_set_output(norm);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 3 ? 1 : cols, mode == 11 ? 4 : 1);
        ggml_set_name(weight, "norm_weight");
        ggml_tensor * weighted = ggml_mul(ctx, norm, weight);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, tokens);
        ggml_set_name(input, "projection_input");
        if (mode == 6 || mode == 12) {
            input = ggml_view_2d(ctx, weighted, 256, tokens, mode == 12 ? 256*sizeof(float) : weighted->nb[2], 0);
        }
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx, mode == 10 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0, 256, cols*4);
        ggml_set_name(matrix, "projection_weight");
        ggml_tensor * projection = ggml_mul_mat(ctx, matrix, input);
        if (mode == 10) {
            ggml_prec_set_acc(projection, GGML_PREC_F32);
        }
        if (mode == 8) {
            ggml_set_output(projection);
        }
        ggml_tensor * gate = ggml_reshape_3d(ctx, projection, cols, 4, tokens);
        ggml_tensor * activation = mode == 9 ? ggml_sigmoid(ctx, gate) : ggml_silu(ctx, gate);
        ggml_tensor * out = mode == 5 ? ggml_mul_inplace(ctx, weighted, activation) : ggml_mul(ctx, weighted, activation);
        if (mode == 2 || mode == 7) {
            out = ggml_add(ctx, out, norm);
        }
        if (mode == 4) {
            out = ggml_add(ctx, out, weighted);
        }
        if (mode == 8) {
            out = ggml_add(ctx, out, gate);
        }
        return out;
    }
};

// GB10 prefill activation-format fusions (ggml-cuda pf_fusion_counters), each checked as fused minus master's unfused
// chain on identical inputs with max |diff| = 0 and a required fusion count. The unfused twin reads its own `cont`
// copies of the activations and marks the intermediates that the fusions consume as outputs, so none of them applies.
// Not supported off GB10 or with the fused Q4_K/Q6_K GEMM disabled.
static const char * pf_fusion_unsupported(ggml_backend_t backend) {
    return cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1 ? nullptr :
        "needs the GB10 fused Q4_K/Q6_K GEMM";
}

struct test_pf_fusion_exact : public fork_test_case<TEST_GROUP_FUSION> {
    double max_nmse_err() override { return 0.0; }
    double err(const float * a, const float * b, size_t n) override {
        double e = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = std::fabs((double) a[i] - (double) b[i]);
            e = std::isnan(d) ? INFINITY : std::max(e, d);
        }
        return e;
    }
    bool run_whole_graph() override { return true; }
    const char * unsupported_reason(ggml_backend_t backend) override { return pf_fusion_unsupported(backend); }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }
};

// Two MUL_MATs on one f32 activation (q/k/v, gate/up, qkv/z) convert it to f16 once: the second one reads the first
// one's image (f16_shared_hit). Two such activations in one graph, so a reader served a stale image of the other fails.
struct test_pf_shared_f16 : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_shared_f16(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_shared_f16," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "f16_shared_hit", 2 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * out = nullptr;
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
            ggml_tensor * a = ggml_sub(ctx, ggml_mul_mat(ctx, wa, x), ggml_mul_mat(ctx, wa, ggml_cont(ctx, x)));
            ggml_tensor * b = ggml_sub(ctx, ggml_mul_mat(ctx, wb, x), ggml_mul_mat(ctx, wb, ggml_cont(ctx, x)));
            ggml_tensor * ab = ggml_concat(ctx, a, b, 1);
            out = out ? ggml_concat(ctx, out, ab, 1) : ab;
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// ADD + RMS_NORM + MUL feeding two f16-GEMM MUL_MATs writes their shared f16 input image itself (f16_norm_emit).
struct test_pf_norm_f16 : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_norm_f16(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_norm_f16," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "f16_norm_emit", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * r = ggml_add(ctx, a, b);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, r, 1e-6f), w);
        ggml_tensor * ya = ggml_mul_mat(ctx, wa, x);
        ggml_tensor * yb = ggml_mul_mat(ctx, wb, x);
        ggml_tensor * ya2 = ggml_mul_mat(ctx, wa, ggml_cont(ctx, x));
        ggml_tensor * yb2 = ggml_mul_mat(ctx, wb, ggml_cont(ctx, x));
        ggml_tensor * out = ggml_concat(ctx, ggml_sub(ctx, ya, ya2), ggml_sub(ctx, yb, yb2), 1);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q8_0 counterpart on the SoA GEMM (GB10): ADD + RMS_NORM + MUL writes the SoA X image of its output, read by two
// plain SoA GEMMs that are not adjacent (ffn = false: both read the cached image, soa_x_hit = 2) or by the SoA FFN arm
// (ffn = true, soa_ffn_x_hit). t = 2044 (actual-server's last prompt chunk) pads the image to 2048 rows; batches above one
// 2048-token slice keep the quantizer.
struct test_pf_norm_soa : public test_pf_fusion_exact {
    const int64_t n, k, t;
    const bool ffn;
    test_pf_norm_soa(int64_t n, int64_t k, int64_t t, bool ffn) : n(n), k(k), t(t), ffn(ffn) {}
    std::string vars() override { return "pf_norm_soa," + VARS_TO_STR4(n, k, t, ffn); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        return ffn ? std::pair<const char *, int64_t>{ "soa_ffn_x_hit", 1 } : std::pair<const char *, int64_t>{ "soa_x_hit", 2 };
    }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, n, k, t) == 1 ? nullptr :
            "needs the GB10 Q8_0 SoA GEMM";
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n, k);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * xi = c == 0 ? x : ggml_cont(ctx, x);
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, xi);
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            if (ffn) {
                ggml_tensor * h = ggml_swiglu_split(ctx, ya, yb);
                if (c == 1) {
                    ggml_set_output(h);
                }
                y[c] = ggml_mul_mat(ctx, wd, h);
            } else {
                y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 1);
            }
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// GB10: an MMQ MUL_MAT (ns rows: 48 takes the fallback kernel, 1024 the plain one) on an activation whose fused norm
// already wrote the int8 GEMM X image for an earlier reader reads that image instead of quantizing the activation
// (mmq_x_hit). The twin reads a copy of the activation and quantizes it with quantize_mmq_q8_1, so a zero difference
// proves the tiles built from the image. t = 2044 pads the image to 2048 rows and leaves the last tile ragged.
struct test_pf_mmq_ximage : public test_pf_fusion_exact {
    const ggml_type type;
    const int64_t n, ns, k, t;
    test_pf_mmq_ximage(ggml_type type, int64_t n, int64_t ns, int64_t k, int64_t t) : type(type), n(n), ns(ns), k(k), t(t) {}
    std::string vars() override { return "pf_mmq_ximage," + VARS_TO_STR5(type, n, ns, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_x_hit", 1 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        if (cuda_kq_route_counter(backend, "gb10") != 1 || cuda_fusion_counter(backend, "mmq_x_hit") < 0) {
            return "needs the GB10 int8 GEMM X image";
        }
        if (const char * env = getenv("GGML_CUDA_MMQ_XIMAGE"); env != nullptr && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "false") == 0)) {
            return "GGML_CUDA_MMQ_XIMAGE is off";
        }
        if (type == GGML_TYPE_Q8_0) {
            return soa_gemm_expected(backend, n, k, t) == 1 ? nullptr : "needs the GB10 Q8_0 SoA GEMM";
        }
        return q4k_path_counter(backend, "gemm") >= 0 && t >= q4k_min_ne11() ? nullptr : "needs the GB10 int8 Q4_K GEMM";
    }
    bool use_weight_context() override { return type == GGML_TYPE_Q8_0; }
    ggml_tensor * build_graph(ggml_context * ctx) override { return build_graph(ctx, nullptr); }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_context * cw = ctx_weights != nullptr ? ctx_weights : ctx;
        ggml_tensor * wa = ggml_new_tensor_2d(cw, type, k, n);
        ggml_tensor * ws = ggml_new_tensor_2d(cw, type, k, ns);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * ys = ggml_mul_mat(ctx, ws, c == 0 ? x : ggml_cont(ctx, x));
            y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), ys, 0);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// GB10: an activation read first by a Q6_K weight (fused f16 GEMM) and then by Q4_K weights (int8 Q4_K GEMM, and a 48-row
// one on MMQ): the fused norm writes the f16 image and the int8 X image, so the Q4_K GEMM reads the cached X image
// (q4k_x_hit = 1; without the second image it would quantize the activation itself). The twin reads copies.
struct test_pf_norm_f16_q4k : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_norm_f16_q4k(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_norm_f16_q4k," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "q4k_x_hit", 1 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && cuda_kq_route_counter(backend, "kqf16_on") == 1 &&
            q4k_path_counter(backend, "gemm") >= 0 && t >= q4k_min_ne11() ? nullptr : "needs the GB10 f16 and int8 Q4_K GEMMs";
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * ws = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, 48);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * ys = ggml_mul_mat(ctx, ws, c == 0 ? x : ggml_cont(ctx, x));
            y[c] = ggml_concat(ctx, ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 0), ys, 0);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q4_K counterpart on the int8 Q4_K GEMM (GB10): ADD + RMS_NORM + MUL writes the GEMM's X image with its block-sum plane,
// read by two plain int8 Q4_K GEMMs (ffn = false, q4k_x_hit = 2) or by the int8 Q4_K FFN arm (ffn = true, q4k_x_hit =
// 1). The unfused twin quantizes its own copies with quantize_row_q8_x_q4g, so a zero difference proves the emitted
// bytes. t = 2044 pads the image to 2048 rows.
struct test_pf_norm_q4k : public test_pf_fusion_exact {
    const int64_t n, k, t;
    const bool ffn;
    test_pf_norm_q4k(int64_t n, int64_t k, int64_t t, bool ffn) : n(n), k(k), t(t), ffn(ffn) {}
    std::string vars() override { return "pf_norm_q4k,q4k," + VARS_TO_STR4(n, k, t, ffn); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "q4k_x_hit", ffn ? 1 : 2 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && q4k_path_counter(backend, "gemm") >= 0 &&
            t >= q4k_min_ne11() ? nullptr : "needs the GB10 int8 Q4_K GEMM";
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n, k);
        ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f), w);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * ya = ggml_mul_mat(ctx, wa, c == 0 ? x : ggml_cont(ctx, x));
            ggml_tensor * yb = ggml_mul_mat(ctx, wb, c == 0 ? x : ggml_cont(ctx, x));
            if (ffn) {
                ggml_tensor * h = ggml_swiglu_split(ctx, ya, yb);
                if (c == 1) {
                    ggml_set_output(h);
                }
                y[c] = ggml_mul_mat(ctx, wd, h);
            } else {
                y[c] = ggml_concat(ctx, ggml_scale(ctx, ya, 1.0f), yb, 1);
            }
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// The SoA FFN arm's X cache key (GB10): another activation's image with the same shape is live in the cache (two plain
// SoA GEMMs read x1, which stays alive until the end) when the FFN arm runs on x2, which no fused producer wrote. The arm
// must quantize x2; a key that accepts any live entry of the right shape reads x1's image and the difference to the
// unfused twin is not zero.
struct test_pf_soa_foreign_entry : public test_pf_fusion_exact {
    const int64_t n, k, t;
    test_pf_soa_foreign_entry(int64_t n, int64_t k, int64_t t) : n(n), k(k), t(t) {}
    std::string vars() override { return "pf_soa_foreign_entry," + VARS_TO_STR3(n, k, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "soa_ffn_x_hit", 0 }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, n, k, t) == 1 ? nullptr :
            "needs the GB10 Q8_0 SoA GEMM";
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t);
        ggml_tensor * wa = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, k);
        ggml_tensor * wb = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, k);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, k, n);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_Q8_0, n, k);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * xc = c == 0 ? x : ggml_cont(ctx, x);
            ggml_tensor * x1 = ggml_scale(ctx, xc, 0.5f);
            // the scale keeps the two x1 readers apart, so they run as plain SoA GEMMs (publish, then hit) and not as the
            // pair arm, which quantizes into its own scratch
            ggml_tensor * m = ggml_add(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, wa, x1), 1.0f), ggml_mul_mat(ctx, wb, x1));
            ggml_tensor * x2 = ggml_scale(ctx, xc, 2.0f);
            ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, wg, x2), ggml_mul_mat(ctx, wu, x2));
            if (c == 1) {
                ggml_set_output(h);
            }
            // x1 is read again last, so its memory (and the cached image of it) stays live across the FFN block
            y[c] = ggml_add(ctx, ggml_add(ctx, m, ggml_mul_mat(ctx, wd, h)), x1);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// Q4_K gate/up + swiglu + ffn_down: one GEMM writes ffn_down's f16 input (kqf16_glu), bit-identical to the four
// unfused nodes. gate_output: gate has a reader outside the chain, so the fusion must refuse. t picks the token
// tail; n_ff with a stream-K unfused plan must also refuse (expect_fused = 0).
struct test_kqf16_ffn_exact : public test_pf_fusion_exact {
    const ggml_type type_down;
    const int64_t n_embd, n_ff, t;
    const bool gate_output;
    const int64_t expect_fused;
    test_kqf16_ffn_exact(ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t t, bool gate_output, int64_t expect_fused)
        : type_down(type_down), n_embd(n_embd), n_ff(n_ff), t(t), gate_output(gate_output), expect_fused(expect_fused) {}
    std::string vars() override {
        return "kqf16_ffn," + VARS_TO_STR4(type_down, n_embd, n_ff, t) + "," + VARS_TO_STR2(gate_output, expect_fused);
    }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "kqf16_glu", expect_fused }; }
    const char * unsupported_reason(ggml_backend_t backend) override {
        // the int8 Q4_K FFN arm takes Q4_K gate/up blocks first; test-backend-ops-cuda-pf-q4k-off covers this one
        return q4k_path_counter(backend, "ffn") >= 0 ? "int8 Q4_K GEMM enabled" : pf_fusion_unsupported(backend);
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_down, n_ff, n_embd);
        ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, x);
        if (gate_output) {
            ggml_set_output(gate);
        }
        ggml_tensor * y = ggml_mul_mat(ctx, w_down, ggml_swiglu_split(ctx, gate, ggml_mul_mat(ctx, w_up, x)));
        ggml_tensor * h2 = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, ggml_cont(ctx, x)),
                                             ggml_mul_mat(ctx, w_up, ggml_cont(ctx, x)));
        ggml_set_output(h2);
        ggml_tensor * out = ggml_sub(ctx, y, ggml_mul_mat(ctx, w_down, h2));
        ggml_set_name(out, "out");
        return out;
    }
};

// perf: the FFN block (gate, up, swiglu, ffn_down) fused (kqf16_glu on GB10) or with the swiglu output marked as an
// output so it runs unfused.
struct test_kqf16_ffn_block : public fork_test_case<TEST_GROUP_FUSION> {
    const ggml_type type_down;
    const int64_t n_embd, n_ff, t;
    const bool fused;
    test_kqf16_ffn_block(ggml_type type_down, int64_t n_embd, int64_t n_ff, int64_t t, bool fused)
        : type_down(type_down), n_embd(n_embd), n_ff(n_ff), t(t), fused(fused) {}
    std::string vars() override { return "kqf16_ffn_block," + VARS_TO_STR5(type_down, n_embd, n_ff, t, fused); }
    bool run_whole_graph() override { return true; }
    std::string op_desc(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return "MUL_MAT";
    }
    double max_nmse_err() override { return 5e-4; }
    uint64_t op_flops(ggml_tensor * tensor) override {
        GGML_UNUSED(tensor);
        return 2 * 3 * (uint64_t) n_embd * n_ff * t;
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, t);
        ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_down, n_ff, n_embd);
        ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w_gate, x), ggml_mul_mat(ctx, w_up, x));
        if (!fused) {
            ggml_set_output(h);
        }
        ggml_tensor * out = ggml_mul_mat(ctx, w_down, h);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS_NORM * w * silu(projection) with a K-quant projection on the fused f16 GEMM (rms_silu_projection).
struct test_rms_silu_projection_exact : public test_pf_fusion_exact {
    const ggml_type type_w;
    const int64_t t;
    test_rms_silu_projection_exact(ggml_type type_w, int64_t t) : type_w(type_w), t(t) {}
    std::string vars() override { return "rms_silu_projection_exact," + VARS_TO_STR2(type_w, t); }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "rms_silu_projection", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t cols = 128, heads = 4;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, heads, t);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, t);
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx, type_w, 1024, cols * heads);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, matrix, c == 0 ? input : ggml_cont(ctx, input)),
                                                 cols, heads, t);
            y[c] = ggml_mul(ctx, weighted, ggml_silu(ctx, gate));
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// General RMS_NORM * weight * sigmoid(gate) fusion, including the GDN output gate's 128-wide rows.
struct test_rms_sigmoid_gate_exact : public test_pf_fusion_exact {
    const int64_t cols;
    const int64_t tokens;
    const bool with_view;
    test_rms_sigmoid_gate_exact(int64_t cols, int64_t tokens, bool with_view = false) :
        cols(cols), tokens(tokens), with_view(with_view) {}
    std::string vars() override { return "rms_sigmoid_gate_exact," + VARS_TO_STR3(cols, tokens, with_view); }
    const char * unsupported_reason(ggml_backend_t backend) override {
        return cuda_fusion_counter(backend, "rms_sigmoid_gate") >= 0 ? nullptr : "needs CUDA";
    }
    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "rms_sigmoid_gate", 1 }; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 4, tokens);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 4, tokens);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * sigmoid = ggml_sigmoid(ctx, c == 0 ? gate : ggml_cont(ctx, gate));
            if (c == 0 && with_view) {
                sigmoid = ggml_view_3d(ctx, sigmoid, cols, 4, tokens, sigmoid->nb[1], sigmoid->nb[2], 0);
            }
            y[c] = ggml_mul(ctx, weighted, sigmoid);
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

// RMS_NORM * w * silu(projection) feeding one MUL_MAT through a RESHAPE (the GDN ssm_out input): the fused norm writes
// the reader's f16 image (Q4_K reader) or SoA X image (Q8_0 reader) and the reader skips its own conversion. The second
// chain is unfused (its norm output is a graph output), so the hit count must be exactly 1.
struct test_pf_silu_emit : public test_pf_fusion_exact {
    const ggml_type type_w;
    const int64_t t;
    test_pf_silu_emit(ggml_type type_w, int64_t t) : type_w(type_w), t(t) {}
    std::string vars() override { return "pf_silu_emit," + VARS_TO_STR2(type_w, t); }
    bool q4k = false;
    std::pair<const char *, int64_t> cuda_fusion_runs() override {
        // the int8 Q4_K image is emitted for one 2048-token slice only
        return { type_w == GGML_TYPE_Q8_0 ? "soa_x_hit" : q4k ? "q4k_x_hit" : "f16_shared_hit", q4k && t > 2048 ? 0 : 1 };
    }
    const char * unsupported_reason(ggml_backend_t backend) override {
        if (type_w == GGML_TYPE_Q8_0) {
            return cuda_kq_route_counter(backend, "gb10") == 1 && soa_gemm_expected(backend, 2048, 2048, t) == 1 ?
                nullptr : "needs the GB10 Q8_0 SoA GEMM";
        }
        q4k = q4k_path_counter(backend, "gemm") >= 0 && q4k_takes_batch(backend, t);
        return pf_fusion_unsupported(backend);
    }
    bool use_weight_context() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_UNUSED(ctx);
        GGML_ABORT("needs the weight context");
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        const int64_t cols = 128, heads = 16;
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, heads, t);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, t);
        ggml_tensor * matrix = ggml_new_tensor_2d(ctx_weights, type_w, 1024, cols * heads);
        ggml_tensor * w_out = ggml_new_tensor_2d(ctx_weights, type_w, cols * heads, 2048);
        ggml_tensor * y[2];
        for (int c = 0; c < 2; ++c) {
            ggml_tensor * weighted = ggml_mul(ctx, ggml_rms_norm(ctx, c == 0 ? x : ggml_cont(ctx, x), 1e-6f), weight);
            if (c == 1) {
                ggml_set_output(weighted);
            }
            ggml_tensor * gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, matrix, c == 0 ? input : ggml_cont(ctx, input)),
                                                 cols, heads, t);
            ggml_tensor * g = ggml_mul(ctx, weighted, ggml_silu(ctx, gate));
            y[c] = ggml_mul_mat(ctx, w_out, ggml_reshape_2d(ctx, g, cols * heads, t));
        }
        ggml_tensor * out = ggml_sub(ctx, y[0], y[1]);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_residual_rms_mul : public fork_test_case<TEST_GROUP_FUSION> {
    const int64_t cols, rows;
    const int mode;
    test_residual_rms_mul(int64_t cols, int64_t rows, int mode) : cols(cols), rows(rows), mode(mode) {}
    std::string vars() override { return "residual_rms," + VARS_TO_STR3(cols, rows, mode); }
    bool run_whole_graph() override { return true; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 1 ? 2*cols : cols, rows);
        if (mode == 1) {
            x = ggml_view_2d(ctx, x, cols, rows, x->nb[1], 0);
        }
        ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        ggml_tensor * residual = mode == 4 ? ggml_add_inplace(ctx, x, y) : ggml_add(ctx, x, y);
        ggml_tensor * norm = ggml_rms_norm(ctx, residual, 1e-5f);
        if (mode == 6) {
            ggml_set_output(norm);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 2 ? 1 : cols, mode == 5 ? rows : 1);
        ggml_tensor * weighted = ggml_mul(ctx, norm, weight);
        ggml_tensor * result = ggml_add(ctx, weighted, residual);
        return mode == 3 ? ggml_add(ctx, result, norm) : result;
    }
};

struct test_q8_mmq_pair : public fork_test_case<TEST_GROUP_FUSION> {
    const int64_t m, n, k;
    const int mode;
    test_q8_mmq_pair(int64_t m, int64_t n, int64_t k, int mode) : m(m), n(n), k(k), mode(mode) {}
    std::string vars() override { return "q8_pair," + VARS_TO_STR4(m, n, k, mode); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 2 ? 2*k : k, n);
        if (mode == 2) {
            input = ggml_view_2d(ctx, input, k, n, input->nb[1], 0);
        }
        ggml_tensor * other = mode == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n) : input;
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, mode == 3 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0, k, m);
        return ggml_add(ctx, ggml_mul_mat(ctx, w1, input), ggml_mul_mat(ctx, w2, other));
    }
};

struct test_q8_swiglu_mmq : public fork_test_case<TEST_GROUP_FUSION> {
    const int64_t m, n, k;
    const int mode;
    const ggml_type type_w;

    test_q8_swiglu_mmq(int64_t m, int64_t n, int64_t k, int mode, ggml_type type_w = GGML_TYPE_Q8_0)
        : m(m), n(n), k(k), mode(mode), type_w(type_w) {}

    std::string vars() override { return "q8_glu," + VARS_TO_STR5(m, n, k, mode, type_w); }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x;
        if (mode == 1 || mode == 2) {
            ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*k, n);
            x = ggml_glu(ctx, input, GGML_GLU_OP_SWIGLU, mode == 2);
        } else {
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mode == 4 ? 2*k : k, n);
            ggml_tensor * up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            if (mode == 4) {
                gate = ggml_view_2d(ctx, gate, k, n, gate->nb[1], 0);
            }
            x = ggml_swiglu_split(ctx, gate, up);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type_w, k, m);
        ggml_tensor * out = ggml_mul_mat(ctx, weight, x);
        if (mode == 3) {
            ggml_tensor * weight2 = ggml_new_tensor_2d(ctx, type_w, k, m);
            out = ggml_add(ctx, out, ggml_mul_mat(ctx, weight2, x));
        }
        return out;
    }
};
