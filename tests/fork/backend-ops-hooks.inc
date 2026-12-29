// what a fork test case can require of the backend, checked by fork_path_checks (backend-ops-checks.inc)

    // Computes of the whole graph on backend1, each on fresh inputs, before the compared one. With 2, the
    // backend has warmed up and captured a CUDA graph, so the compared compute replays it on new inputs.
    virtual int graph_replay_reps() { return 0; }

    // CUDA Q8_0 SoA paths (counter names of ggml_backend_cuda_soa_counter) that must run on
    // backend1 during this case. Without an enabled SoA path the case is not supported.
    virtual std::vector<std::string> soa_paths(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }

    // CUDA int8 Q4_K GEMM paths (q4k_path_counter names) that must run on backend1 during this case. Without an
    // enabled int8 Q4_K GEMM the case is not supported.
    virtual std::vector<std::string> q4k_paths(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }

    // CUDA int8 Q4_K GEMM paths and the exact number of runs each must make on backend1 during this case while the
    // GEMM is enabled (0: the path must not run). Not checked when it is disabled, unless q4k_required.
    virtual std::vector<std::pair<std::string, int64_t>> q4k_runs(ggml_backend_t backend) { GGML_UNUSED(backend); return {}; }
    // GB10 K-quant MUL_MAT route (cuda_kq_route_counter) every MUL_MAT of this case must take on backend1 while the
    // fused GEMM is enabled: "kqf16" or "mmq"; with it disabled the route must be "mmq". No route ever dequantizes the
    // weight for cuBLAS. nullptr for none; the case is not supported on other devices.
    virtual const char * cuda_kq_route() { return nullptr; }
    // per-device expectation; the default is cuda_kq_route() on every device
    virtual const char * cuda_kq_route(ggml_backend_t backend) { GGML_UNUSED(backend); return cuda_kq_route(); }
    // CUDA prefer_fp32_acc override for this case (-1 device default, 0 false / GeForce, 1 true / workstation).
    virtual int cuda_prefer_fp32_acc_override() { return -1; }
    // CUDA graph fusion (cuda_fusion_counter) and how many times it must run on backend1 during this case; nullptr for
    // none. Not checked off CUDA or with GGML_CUDA_DISABLE_FUSION set.
    virtual std::pair<const char *, int64_t> cuda_fusion_runs() { return { nullptr, 0 }; }
    // Metal decode fusion (metal_fusion_counter) and how many times it must be encoded on backend1 during this case;
    // nullptr or a negative count for none. Not checked off Metal or with GGML_METAL_FUSION_DISABLE set.
    virtual std::pair<const char *, int64_t> metal_fusion_runs(ggml_backend_t backend) {
        GGML_UNUSED(backend);
        return { nullptr, 0 };
    }
    // why backend1 cannot run this case, or nullptr when it can
    virtual const char * unsupported_reason(ggml_backend_t backend) { GGML_UNUSED(backend); return nullptr; }
    // set when unsupported_reason said no in the last eval
    bool device_gated = false;
    // Metal int8 Q8_0 paths (metal_q8i_counter) that must run on backend1 during this case; not supported
    // when one of them is disabled.
    virtual std::vector<std::string> metal_q8i_paths() { return {}; }
    // Metal tensor GEMM weight type (metal_q4kt_counter) whose path this case must (second = true) or must not
    // (false) run on backend1 when that path is on; GGML_TYPE_COUNT for none. Waived for Q8_0 while the int8 GEMM,
    // which takes precedence, is on.
    virtual std::pair<ggml_type, bool> metal_tensor_gemm() { return { GGML_TYPE_COUNT, false }; }
    // Runs after the backend comparison with the backend1 tensors (and gf) still allocated.
    virtual bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) {
        GGML_UNUSED(backend);
        GGML_UNUSED(ctx);
        GGML_UNUSED(ctx_weights);
        return true;
    }
