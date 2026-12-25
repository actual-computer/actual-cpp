// one ggml_dsv4_hc_post_gated op instead of the scale -> sigmoid -> scale chain of test_dsv4_hc_post
struct test_dsv4_hc_post_gated_op : public test_dsv4_hc_post {
    test_dsv4_hc_post_gated_op(int64_t n_embd, int64_t n_tokens, bool identity, bool merged)
        : test_dsv4_hc_post(n_embd, n_tokens, identity, true, true, GGML_TYPE_F32, merged) {}

    std::string vars() override {
        return test_dsv4_hc_post::vars() + ",gated_op=1";
    }

    bool run_whole_graph() override { return false; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, type, n_embd, n_tokens);
        ggml_set_name(x, "x");
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, type, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");
        // merged: the last hc columns of each row of [32 + hc, n_tokens]
        ggml_tensor * post = ggml_new_tensor_2d(ctx, type, merged ? 32 + hc : hc, n_tokens);
        ggml_set_name(post, "post");
        if (merged) {
            post = ggml_view_2d(ctx, post, hc, n_tokens, post->nb[1], ggml_row_size(type, 32));
        }
        ggml_tensor * comb = nullptr;
        if (!identity) {
            comb = ggml_new_tensor_3d(ctx, type, hc, hc, n_tokens);
            ggml_set_name(comb, "comb");
        }
        out = ggml_dsv4_hc_post_gated(ctx, x, residual, post, comb, 1.0f / (float) hc, 2.0f);
        ggml_set_name(out, "out");
        return out;
    }
};

// rows has more batch dims than the table
struct test_get_rows_broadcast : public test_get_rows {
    test_get_rows_broadcast(int n, int m, int r, int be1, int be2)
        : test_get_rows(GGML_TYPE_F32, n, m, r, be1, be2) {}

    std::string vars() override {
        return test_get_rows::vars() + ",broadcast=1";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in = ggml_new_tensor_4d(ctx, type, n, m, be1, be2);
        ggml_set_name(in, "in");
        ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, r, be1 == 1 ? 2 : be1, be2 == 1 ? 3 : be2);
        ggml_set_name(rows, "rows");
        ggml_tensor * out = ggml_get_rows(ctx, in, rows);
        ggml_set_name(out, "out");
        return out;
    }
};
