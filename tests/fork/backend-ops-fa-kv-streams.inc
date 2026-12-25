// GGML_OP_FLASH_ATTN_EXT with ggml_flash_attn_ext_set_kv_streams: K and V are views over the first ns streams of a
// cache of n_streams sequences, and sequence i attends over stream streams[i], which can lie outside of the views
struct test_flash_attn_ext_kv_streams : public fork_test_case<TEST_GROUP_ATTENTION> {
    const int64_t hs;  // head size
    const int64_t nh;  // num KV heads
    const int64_t gqa; // Q heads per KV head
    const int64_t kv;  // attended cells
    const int64_t nb;  // tokens per sequence
    const std::vector<int32_t> streams;
    const int64_t n_streams; // sequences in the cache
    const int64_t kv_size;   // cells per sequence in the cache

    std::string vars() override {
        std::string s = VARS_TO_STR7(hs, nh, gqa, kv, nb, n_streams, kv_size);
        s += ",streams=";
        for (size_t i = 0; i < streams.size(); i++) {
            s += (i ? ";" : "") + std::to_string(streams[i]);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FLASH_ATTN_EXT_KV_STREAMS";
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_kv_streams(int64_t hs, int64_t nh, int64_t gqa, int64_t kv, int64_t nb, std::vector<int32_t> streams,
                                   int64_t n_streams = 8, int64_t kv_size = 0)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), nb(nb), streams(std::move(streams)), n_streams(n_streams), kv_size(kv_size ? kv_size : kv + 64) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t ns = streams.size();

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, ns);
        ggml_set_name(q, "q");

        // laid out like the KV cache of llama_kv_cache: [head size, heads, cells, streams]
        ggml_tensor * k_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, nh, kv_size, n_streams);
        ggml_set_name(k_cache, "k");
        ggml_tensor * v_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, nh, kv_size, n_streams);
        ggml_set_name(v_cache, "v");

        ggml_tensor * k = ggml_view_4d(ctx, k_cache, hs, nh, kv, ns, k_cache->nb[1], k_cache->nb[2], k_cache->nb[3], 0);
        ggml_tensor * v = ggml_view_4d(ctx, v_cache, hs, nh, kv, ns, v_cache->nb[1], v_cache->nb[2], v_cache->nb[3], 0);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * strm = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ns);
        ggml_set_name(strm, "streams");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_flash_attn_ext_set_kv_streams(out, strm);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "streams") == 0) {
                ggml_backend_tensor_set(t, streams.data(), 0, streams.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->view_src == nullptr) {
                init_tensor_uniform(t);
            }
        }
    }
};
