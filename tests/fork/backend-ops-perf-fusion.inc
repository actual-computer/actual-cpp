    // Qwen3.8-27B Q4_K_M FFN block, fused and unfused, alternated (GB10 kqf16_glu)
    for (int rep = 0; rep < 2; ++rep) {
        for (bool fused : {false, true}) {
            test_cases.emplace_back(new test_kqf16_ffn_block(GGML_TYPE_Q6_K, 5120, 17408, 2048, fused));
        }
    }
