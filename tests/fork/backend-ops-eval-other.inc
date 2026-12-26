    // the single gated HC_POST op (ggml_dsv4_hc_post_gated), plain and with a strided gate
    test_cases.emplace_back(new test_dsv4_hc_post_gated_op(31,   17,  false, false));
    test_cases.emplace_back(new test_dsv4_hc_post_gated_op(4096, 21,  true,  false));
    test_cases.emplace_back(new test_dsv4_hc_post_gated_op(31,   17,  false, true));
    test_cases.emplace_back(new test_dsv4_hc_post_gated_op(128,  256, true,  true));

    test_cases.emplace_back(new test_get_rows_broadcast(256, 5, 4, 1, 2));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32}) {
        for (int64_t lead : {1, 3, 31, 32, 33}) {
            test_cases.emplace_back(new test_concat(type, {lead, 37, 2, 3}, 35, 0, 16));
        }
    }
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 2, 256, 256}, 5, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 5120, 1, 1}, 512, 0, 16));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 513, 2, 1}, 65, 0, 17));
