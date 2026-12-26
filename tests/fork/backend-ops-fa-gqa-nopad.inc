// Sets whether CUDA FLASH_ATTN_EXT may take the GB10 unpadded GQA tiles (0 no, 1 yes, -1 back to GGML_CUDA_FA_GQA_NOPAD);
// returns the previous override, or -2 when the backend has no such hook.
static int cuda_fa_gqa_nopad_set(ggml_backend_t backend, int mode) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using set_t = int (*)(int);
    auto fn = reg ? (set_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fa_gqa_nopad_set") : nullptr;
    return fn ? fn(mode) : -2;
}

// Head 256 at GQA ratio 6 on GB10: post_compute_check runs the op again with the unpadded GQA tiles allowed and with
// them off, requires byte-identical outputs, and requires the route (fattn_gqa_nopad) to be taken exactly when
// `route` says so. The route needs whole tiles for both tilings, which launch_fattn only runs with a scanned mask
// (a mask with one head and KV a multiple of 256), so the mask-less and KV = 2049 cases must decline it.
struct test_flash_attn_ext_gqa_nopad : public test_flash_attn_ext {
    const bool route;

    test_flash_attn_ext_gqa_nopad(int64_t kv, int64_t nb, bool mask, int64_t n_seq, bool route)
        : test_flash_attn_ext(256, 256, 4, {6, n_seq}, kv, nb, mask, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16),
          route(route) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",gqa_nopad_route=" + (route ? "1" : "0"); }

    bool post_compute_check(ggml_backend_t backend, ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_UNUSED(ctx_weights);
        if (cuda_fusion_counter(backend, "fattn_gqa_nopad") < 0) {
            return true;
        }
        const bool gb10 = cuda_fusion_counter(backend, "fattn_align_build") == 1;
        ggml_tensor * out = ggml_get_tensor(ctx, "out");
        std::vector<uint8_t> on(ggml_nbytes(out)), off(ggml_nbytes(out));

        const int prev = cuda_fa_gqa_nopad_set(backend, 1);
        const int64_t before = cuda_fusion_counter(backend, "fattn_gqa_nopad");
        ggml_status status = ggml_backend_graph_compute(backend, gf);
        const int64_t taken = cuda_fusion_counter(backend, "fattn_gqa_nopad") - before;
        ggml_backend_tensor_get(out, on.data(), 0, on.size());
        if (status == GGML_STATUS_SUCCESS) {
            cuda_fa_gqa_nopad_set(backend, 0);
            status = ggml_backend_graph_compute(backend, gf);
            ggml_backend_tensor_get(out, off.data(), 0, off.size());
        }
        cuda_fa_gqa_nopad_set(backend, prev);
        if (status != GGML_STATUS_SUCCESS) {
            printf("[GQA nopad twin: compute failed] ");
            return false;
        }
        const int64_t want = route && gb10 ? 1 : 0;
        if (taken != want) {
            printf("[unpadded GQA tiles taken %lld times, expected %lld] ", (long long) taken, (long long) want);
            return false;
        }
        if (memcmp(on.data(), off.data(), on.size()) != 0) {
            printf("[unpadded GQA tiles differ from the padded ones] ");
            return false;
        }
        return true;
    }
};
