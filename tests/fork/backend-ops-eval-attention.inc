    // sequences attending over streams picked by index: decode rows, short runs and prompt-sized batches, with streams
    // in and out of order, inside and outside of the K and V views
    for (int64_t hs : { 64, 128, 256 }) {
        for (int64_t nb : { 1, 4, 35 }) {
            for (int64_t kv : { 113, 512, 1024 }) {
                test_cases.emplace_back(new test_flash_attn_ext_kv_streams(hs, 4, 4, kv, nb, { 1, 3, 4, 6 }));
                test_cases.emplace_back(new test_flash_attn_ext_kv_streams(hs, 4, 1, kv, nb, { 7, 2 }));
            }
        }
    }
    // row-list decode through one shared F16 K/V cache, including the Qwen QSA shape
    for (int64_t n_slices : {1, 3, 8}) {
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 16384, 2304, 1, n_slices));
        test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 4,  5000,  512, 2, n_slices));
    }

    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4, 4096, 1, { 0, 1, 2, 3 }));
    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4, 4096, 1, { 5, 0, 7, 2, 6 }));
    test_cases.emplace_back(new test_flash_attn_ext_kv_streams(256, 4, 4,  768, 1, { 63, 0, 17, 40, 41, 3, 9, 28, 55, 54, 12, 30, 31, 62, 5, 22 }, 64));

    // q8_0 KV cases: decode and prompt batches, KV pad, permuted KV, feature flags, and long context
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // head 256 at GQA ratio 6 (Qwen3.5/3.8): prompt batches take the unpadded GQA tiles on GB10
    for (int64_t nb : { 1024, 1029, 2048 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 2048, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }
    // the same against the padded tiles bit for bit; without a mask or with KV not a multiple of 256 launch_fattn runs
    // Stream-K, so the route must decline
    for (int64_t nb : { 1024, 2048 }) {
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, true,  1, true));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, false, 1, false));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2049, nb, true,  1, false));
        test_cases.emplace_back(new test_flash_attn_ext_gqa_nopad(2048, nb, true,  2, true));
    }

    // the same shape with an indexed bias, which is added per Q head: it keeps the padded tiles, whose extra columns wrap
    // around, and does not scan the mask, so the masked chunks of a causal mask are walked
    for (int64_t nb : { 1024, 1029 }) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 6, 2048, nb, 1, 17, false, true, GGML_TYPE_F16, 0.0f, false, true));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 1, 6, 2048, nb, 2, 17));
    }

    // MLA shape: the V cache is a sub-view of the K cache, with quantized KV
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1},  113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 1024,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // more V-is-sub-view-of-K cases: other head shapes, and full views with equal head sizes
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {8, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1},  512, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(64,  64,  4, {1, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
