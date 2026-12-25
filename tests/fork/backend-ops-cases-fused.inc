    // the few-row fold covers 2..16 src1 rows; 1 and 17 rows take other kernels and must not fuse
    for (ggml_type ta : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        // ggml_metal_mul_mv_mma_rows_min: Q4_K needs 3 rows
        const int64_t rows_min = ta == GGML_TYPE_Q4_K ? 3 : 2;
        for (int64_t rows : { 1, 2, 3, 4, 5, 8, 16, 17 }) {
            test_cases.emplace_back(new test_fuse_exact("mm_add", ta, 1024, 768, rows, rows >= rows_min && rows <= 16));
        }
        test_cases.emplace_back(new test_fuse_exact("mm_add", ta, 1024, 768, 5, 1, GGML_TYPE_F32, true));
    }
    // master fuses RMS_NORM + MUL + bias ADD, so the leading residual ADD stays a separate kernel
    test_cases.emplace_back(new test_fuse_exact("add_rms_mul_add", GGML_TYPE_F32, 5120, 0, 5, 0));
    for (const char * m : { "add_rms", "add_rms_mul" }) {
        for (int64_t rows : { 1, 2, 5, 16, 17 }) {
            test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 5120, 0, rows, 1));
            test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 1024, 0, rows, 1));
        }
        // rows not divisible by 4 use the scalar norm kernel and must not fuse
        test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 1022, 0, 5, 0));
        test_cases.emplace_back(new test_fuse_exact(m, GGML_TYPE_F32, 5120, 0, 5, 1, GGML_TYPE_F32, true));
    }
