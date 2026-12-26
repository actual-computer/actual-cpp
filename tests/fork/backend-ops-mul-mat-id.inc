// CUDA: expert gate and up mat-muls with their GLU at a token count that few-row MMQ takes for MUL_MAT_ID on every
// device that has the kernel (above MMVQ's batch limit, at most 32). The three nodes must run as one few-row launch
// with the gate and the GLU in its write-back: unfused they are two launches, and in another fused kernel none.
struct test_mul_mat_id_few_glu : public test_mul_mat_fusion {
    int64_t expected = 0;

    test_mul_mat_id_few_glu(ggml_type type, ggml_glu_op op, int64_t n_tokens, int64_t n, int64_t k, int n_mats, int n_used, bool b)
        : test_mul_mat_fusion(type, op, n_tokens, n, k, true, n_mats, n_used, b) {}

    std::string vars() override { return "mmq_few_glu," + test_mul_mat_fusion::vars(); }

    // as test_mul_mat_few: 4-bit src1 where the kernel does not run; the GLU multiplies two such results, 3e-2 to 4e-2 measured
    double max_nmse_err(ggml_backend_t backend) override {
        if (type == GGML_TYPE_MXFP4 && expected == 0 && backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 6e-2;
        }
        return test_mul_mat_fusion::max_nmse_err();
    }

    // selected by the few-row ctests, which filter on -o MUL_MAT
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT";
    }

    const char * unsupported_reason(ggml_backend_t backend) override {
        enum { OFF = 0, ALL = 2 };
        // with every supported mat-mul routed, the device query is 1 exactly when the device has the kernel
        const int     prev       = cuda_mmq_few_set_mode(backend, ALL);
        const int64_t has_kernel = cuda_mmq_few_routed(backend, type, k, n, 4);
        cuda_mmq_few_set_mode(backend, prev);

        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        using parse_t = int (*)(const char *);
        auto parse = reg ? (parse_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_parse_mode") : nullptr;
        const bool off = parse && parse(getenv("GGML_CUDA_MMQ_FEW")) == OFF;

        expected = has_kernel == 1 && !off ? 1 : 0;
        return nullptr;
    }

    std::pair<const char *, int64_t> cuda_fusion_runs() override { return { "mmq_few", expected }; }
};
