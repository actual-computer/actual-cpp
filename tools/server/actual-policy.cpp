#include "actual-policy.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// GGUF metadata helpers
// ---------------------------------------------------------------------------

static bool aci_gguf_get_string_kv(gguf_context * ctx, const char * key, std::string & out) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_STRING) {
        return false;
    }
    out = gguf_get_val_str(ctx, key_id);
    return true;
}

static bool aci_gguf_get_bool_kv(gguf_context * ctx, const char * key, bool & out) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_BOOL) {
        return false;
    }
    out = gguf_get_val_bool(ctx, key_id);
    return true;
}

static bool aci_gguf_get_u32_kv(gguf_context * ctx, const std::string & key, uint32_t & out) {
    const int key_id = gguf_find_key(ctx, key.c_str());
    if (key_id < 0) {
        return false;
    }

    switch (gguf_get_kv_type(ctx, key_id)) {
        case GGUF_TYPE_UINT32:
            out = gguf_get_val_u32(ctx, key_id);
            return true;
        case GGUF_TYPE_INT32: {
            const int32_t value = gguf_get_val_i32(ctx, key_id);
            if (value < 0) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        case GGUF_TYPE_UINT64: {
            const uint64_t value = gguf_get_val_u64(ctx, key_id);
            if (value > UINT32_MAX) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        case GGUF_TYPE_INT64: {
            const int64_t value = gguf_get_val_i64(ctx, key_id);
            if (value < 0 || value > UINT32_MAX) {
                return false;
            }
            out = static_cast<uint32_t>(value);
            return true;
        }
        default:
            return false;
    }
}

static bool aci_gguf_get_array_size_kv(
        gguf_context * ctx,
        const char * key,
        enum gguf_type element_type,
        size_t & size) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx, key_id) != element_type) {
        return false;
    }
    size = gguf_get_arr_n(ctx, key_id);
    return true;
}

static bool aci_gguf_get_positive_i32_array_max_kv(
        gguf_context * ctx,
        const char * key,
        size_t & size,
        uint32_t & max_value) {
    const int key_id = gguf_find_key(ctx, key);
    if (key_id < 0 || gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx, key_id) != GGUF_TYPE_INT32) {
        return false;
    }

    size = gguf_get_arr_n(ctx, key_id);
    if (size == 0) {
        return false;
    }

    const auto * values = static_cast<const int32_t *>(gguf_get_arr_data(ctx, key_id));
    max_value = 0;
    for (size_t i = 0; i < size; ++i) {
        if (values[i] <= 0) {
            return false;
        }
        max_value = std::max(max_value, static_cast<uint32_t>(values[i]));
    }
    return true;
}

static bool aci_gguf_tensor_has_shape(
        gguf_context * ctx,
        const char * name,
        int64_t ne0,
        int64_t ne1) {
    const int tensor_id = gguf_find_tensor(ctx, name);
    if (tensor_id < 0) {
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(ctx, tensor_id);
    return ne[0] == ne0 && ne[1] == ne1 && ne[2] == 1 && ne[3] == 1;
}

static bool aci_gguf_has_tensor(gguf_context * ctx, const char * name) {
    return gguf_find_tensor(ctx, name) >= 0;
}

static bool aci_gguf_open(const std::string & path, gguf_context_ptr & out) {
    if (path.empty() || !string_ends_with(path, ".gguf")) {
        return false;
    }
    gguf_init_params params {};
    params.no_alloc = true;
    params.ctx      = nullptr;
    out.reset(gguf_init_from_file(path.c_str(), params));
    return true;
}

bool aci_has_local_cuda_device() {
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(device);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }

        const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        const char * name = reg == nullptr ? nullptr : ggml_backend_reg_name(reg);
        if (name != nullptr && std::strcmp(name, "CUDA") == 0) {
            return true;
        }
    }

    return false;
}

// ---------------------------------------------------------------------------
// DSpark / DFlash qualification
// ---------------------------------------------------------------------------

struct aci_dspark_target_metadata {
    uint32_t embedding_length = 0;
    uint32_t block_count = 0;
    bool is_inkling2 = false;
    size_t vocab_size = 0;
};

static bool aci_gguf_effective_block_count(
        gguf_context * ctx,
        const std::string & arch,
        uint32_t & block_count) {
    uint32_t phys_blocks = 0;
    if (!aci_gguf_get_u32_kv(ctx, arch + ".block_count", phys_blocks) || phys_blocks == 0) {
        return false;
    }
    if (arch != "inkling2_loop") {
        block_count = phys_blocks;
        return true;
    }
    uint32_t loop_start = 0;
    uint32_t loop_end   = 0;
    uint32_t loop_count = 0;
    bool     varying    = false;
    if (!aci_gguf_get_u32_kv(ctx, arch + ".loop.start", loop_start) ||
            !aci_gguf_get_u32_kv(ctx, arch + ".loop.end", loop_end) ||
            !aci_gguf_get_u32_kv(ctx, arch + ".loop.count", loop_count)) {
        return false;
    }
    aci_gguf_get_bool_kv(ctx, (arch + ".loop.varying").c_str(), varying);
    if (loop_count < (varying ? 1u : 2u) || loop_start == 0 || loop_start >= loop_end || loop_end > phys_blocks) {
        return false;
    }
    const uint64_t expanded = static_cast<uint64_t>(phys_blocks) +
        static_cast<uint64_t>(loop_count - 1u) * static_cast<uint64_t>(loop_end - loop_start);
    if (expanded == 0 || expanded > UINT32_MAX) {
        return false;
    }
    block_count = static_cast<uint32_t>(expanded);
    return true;
}

static bool aci_model_path_dspark_target_supported(
        const std::string & path,
        aci_dspark_target_metadata & metadata,
        std::string & status) {
    gguf_context_ptr ctx;
    if (!aci_gguf_open(path, ctx)) {
        status = "target_not_gguf";
        return false;
    }
    if (ctx == nullptr) {
        status = "target_metadata_unreadable";
        return false;
    }

    std::string arch;
    uint32_t ftype = 0;
    const bool has_arch = aci_gguf_get_string_kv(ctx.get(), "general.architecture", arch);
    const bool has_ftype = aci_gguf_get_u32_kv(ctx.get(), "general.file_type", ftype);

    const bool is_qwen3 = has_arch && arch == "qwen3";
    const bool is_inkling2 = has_arch && (arch == "inkling2" || arch == "inkling2_loop");
    if (!is_qwen3 && !is_inkling2) {
        status = "target_architecture_unsupported";
        return false;
    }
    if (is_qwen3 && (!has_ftype || (ftype != LLAMA_FTYPE_ALL_F32 &&
            ftype != LLAMA_FTYPE_MOSTLY_F16 &&
            ftype != LLAMA_FTYPE_MOSTLY_BF16))) {
        status = "target_quantization_unqualified";
        return false;
    }

    const bool has_embedding_length = aci_gguf_get_u32_kv(
        ctx.get(), arch + ".embedding_length", metadata.embedding_length);
    const bool has_block_count = aci_gguf_effective_block_count(ctx.get(), arch, metadata.block_count);
    metadata.is_inkling2 = is_inkling2;
    const bool has_vocab = aci_gguf_get_array_size_kv(
        ctx.get(), "tokenizer.ggml.tokens", GGUF_TYPE_STRING, metadata.vocab_size);
    if (!has_embedding_length || metadata.embedding_length == 0 ||
            !has_block_count || metadata.block_count == 0 ||
            !has_vocab || metadata.vocab_size == 0) {
        status = "target_metadata_incomplete";
        return false;
    }

    return true;
}

static bool aci_model_path_dspark_draft_supported(
        const std::string & path,
        const aci_dspark_target_metadata & target,
        uint32_t & block_size,
        bool & sample_from_anchor,
        std::string & status) {
    gguf_context_ptr ctx;
    if (!aci_gguf_open(path, ctx)) {
        status = "draft_not_gguf";
        return false;
    }
    if (ctx == nullptr) {
        status = "draft_metadata_unreadable";
        return false;
    }

    std::string arch;
    const bool has_arch = aci_gguf_get_string_kv(ctx.get(), "general.architecture", arch);
    const bool has_block_size = aci_gguf_get_u32_kv(ctx.get(), "dflash.block_size", block_size);
    uint32_t embedding_length = 0;
    const bool has_embedding_length = aci_gguf_get_u32_kv(
        ctx.get(), "dflash.embedding_length", embedding_length);
    size_t target_layer_count = 0;
    uint32_t max_target_layer = 0;
    const bool has_target_layers = aci_gguf_get_positive_i32_array_max_kv(
        ctx.get(), "dflash.target_layers", target_layer_count, max_target_layer);
    size_t vocab_size = 0;
    const bool has_vocab = aci_gguf_get_array_size_kv(
        ctx.get(), "tokenizer.ggml.tokens", GGUF_TYPE_STRING, vocab_size);

    sample_from_anchor = true;
    aci_gguf_get_bool_kv(ctx.get(), "dflash.sample_from_anchor", sample_from_anchor);
    bool has_confidence_head = true;
    aci_gguf_get_bool_kv(ctx.get(), "dflash.has_confidence_head", has_confidence_head);
    bool has_markov_context = false;
    aci_gguf_get_bool_kv(ctx.get(), "dflash.has_markov_context", has_markov_context);

    const int markov_w1_id = gguf_find_tensor(ctx.get(), "markov_w1.weight");
    const int64_t markov_rank = markov_w1_id < 0 ? 0 : gguf_get_tensor_ne(ctx.get(), markov_w1_id)[0];
    const int d2t_id = gguf_find_tensor(ctx.get(), "d2t");
    const int64_t draft_vocab_size = d2t_id < 0
        ? static_cast<int64_t>(vocab_size)
        : gguf_get_tensor_ne(ctx.get(), d2t_id)[0];
    const bool d2t_shape_valid = d2t_id < 0 ||
        (draft_vocab_size > 0 && aci_gguf_tensor_has_shape(ctx.get(), "d2t", draft_vocab_size, 1));
    const bool head_dimensions_representable = markov_rank > 0 &&
        markov_rank <= INT64_MAX - static_cast<int64_t>(embedding_length) &&
        vocab_size <= static_cast<size_t>(INT64_MAX) &&
        draft_vocab_size > 0 && d2t_shape_valid;
    const bool conf_proj_present = aci_gguf_has_tensor(ctx.get(), "conf_proj.weight");
    const bool conf_shape_valid = (!has_confidence_head && !conf_proj_present) ||
        aci_gguf_tensor_has_shape(ctx.get(), "conf_proj.weight", embedding_length + markov_rank, 1);
    const bool stray_markov_ctx = !has_markov_context &&
        aci_gguf_has_tensor(ctx.get(), "markov_ctx_norm.weight");
    const bool head_shapes_valid = head_dimensions_representable &&
        aci_gguf_tensor_has_shape(
            ctx.get(), "markov_w1.weight", markov_rank, static_cast<int64_t>(vocab_size)) &&
        aci_gguf_tensor_has_shape(
            ctx.get(), "markov_w2.weight", markov_rank, draft_vocab_size) &&
        conf_shape_valid && !stray_markov_ctx;

    const bool has_ctx_mix = aci_gguf_has_tensor(ctx.get(), "blk.0.ctx_mix.weight");
    const bool fc_shape_valid = embedding_length > 0 && target_layer_count > 0 && (
        has_ctx_mix
            ? (target_layer_count <= static_cast<size_t>(INT64_MAX) &&
               aci_gguf_tensor_has_shape(ctx.get(), "blk.0.ctx_mix.weight",
                   static_cast<int64_t>(target_layer_count), 1) &&
               aci_gguf_tensor_has_shape(ctx.get(), "blk.0.ctx_norm.weight",
                   static_cast<int64_t>(embedding_length), 1))
            : (target_layer_count <= static_cast<size_t>(INT64_MAX / target.embedding_length) &&
               aci_gguf_tensor_has_shape(ctx.get(), "fc.weight",
                   static_cast<int64_t>(target_layer_count * target.embedding_length), embedding_length)));
    const bool markov_ctx_shape_valid = !has_markov_context ||
        (target_layer_count > 0 && target_layer_count <= static_cast<size_t>(INT64_MAX) &&
         aci_gguf_tensor_has_shape(ctx.get(), "markov_ctx_mix.weight",
             static_cast<int64_t>(target_layer_count), 1) &&
         aci_gguf_tensor_has_shape(ctx.get(), "markov_ctx_norm.weight",
             static_cast<int64_t>(embedding_length), 1));

    if (!has_arch || arch != "dflash" || !head_shapes_valid) {
        status = "draft_not_dspark";
        return false;
    }
    const uint32_t min_block_size = sample_from_anchor ? 1u : 2u;
    if (!has_block_size || block_size < min_block_size) {
        status = "draft_block_size_invalid";
        return false;
    }
    if (!has_embedding_length || !has_target_layers || !has_vocab ||
            embedding_length != target.embedding_length || vocab_size != target.vocab_size ||
            max_target_layer > target.block_count || !fc_shape_valid || !markov_ctx_shape_valid) {
        status = "target_draft_incompatible";
        return false;
    }

    return true;
}

// Plain DFlash / DFlash2 block drafters (no DSpark Markov head) for any target architecture. The target model verifies
// every drafted token, so the target's quantization does not change outputs and is not restricted.
static bool aci_model_path_dflash_draft_supported(
        const std::string & target_path,
        const std::string & draft_path,
        uint32_t & block_size,
        std::string & status) {
    gguf_context_ptr tgt;
    if (!aci_gguf_open(target_path, tgt)) {
        status = "draft_not_gguf";
        return false;
    }
    if (tgt == nullptr) {
        status = "target_metadata_unreadable";
        return false;
    }
    std::string tgt_arch;
    uint32_t tgt_embd = 0;
    uint32_t tgt_layers = 0;
    size_t tgt_vocab = 0;
    const bool tgt_ok = aci_gguf_get_string_kv(tgt.get(), "general.architecture", tgt_arch) &&
        aci_gguf_get_u32_kv(tgt.get(), (tgt_arch + ".embedding_length").c_str(), tgt_embd) &&
        aci_gguf_effective_block_count(tgt.get(), tgt_arch, tgt_layers) &&
        aci_gguf_get_array_size_kv(tgt.get(), "tokenizer.ggml.tokens", GGUF_TYPE_STRING, tgt_vocab);
    if (!tgt_ok || tgt_embd == 0 || tgt_layers == 0 || tgt_vocab == 0) {
        status = "target_metadata_incomplete";
        return false;
    }

    gguf_context_ptr ctx;
    if (!aci_gguf_open(draft_path, ctx)) {
        status = "draft_not_gguf";
        return false;
    }
    if (ctx == nullptr) {
        status = "draft_metadata_unreadable";
        return false;
    }
    std::string arch;
    uint32_t embd = 0;
    size_t n_target_layers = 0;
    uint32_t max_target_layer = 0;
    size_t vocab = 0;
    const bool has_arch = aci_gguf_get_string_kv(ctx.get(), "general.architecture", arch);
    const bool has_block_size = aci_gguf_get_u32_kv(ctx.get(), "dflash.block_size", block_size);
    const bool meta_ok = aci_gguf_get_u32_kv(ctx.get(), "dflash.embedding_length", embd) &&
        aci_gguf_get_positive_i32_array_max_kv(ctx.get(), "dflash.target_layers", n_target_layers, max_target_layer) &&
        aci_gguf_get_array_size_kv(ctx.get(), "tokenizer.ggml.tokens", GGUF_TYPE_STRING, vocab);
    const bool fc_ok = meta_ok && n_target_layers <= static_cast<size_t>(INT64_MAX / tgt_embd) &&
        aci_gguf_tensor_has_shape(ctx.get(), "fc.weight", static_cast<int64_t>(n_target_layers * tgt_embd), embd);
    const bool dspark_head = aci_gguf_has_tensor(ctx.get(), "markov_w1.weight");

    if (!has_arch || arch != "dflash" || dspark_head) {
        status = "draft_not_dflash";
        return false;
    }
    if (!has_block_size || block_size < 2) {
        status = "draft_block_size_invalid";
        return false;
    }
    if (!meta_ok || embd != tgt_embd || vocab != tgt_vocab || max_target_layer > tgt_layers || !fc_ok) {
        status = "target_draft_incompatible";
        return false;
    }
    return true;
}

bool aci_configure_dspark(
        common_params & params,
        const std::string & draft_path,
        bool has_local_cuda_device,
        std::string & status) {
    if (draft_path.empty()) {
        status = "not_configured";
        return false;
    }
    if (params.n_gpu_layers == 0) {
        status = "gpu_offload_disabled";
        return false;
    }
    if (!params.rpc_servers.empty()) {
        status = "distributed_execution_unsupported";
        return false;
    }
    uint32_t dflash_block_size = 0;
    std::string dflash_status;
    if (aci_model_path_dflash_draft_supported(params.model.path, draft_path, dflash_block_size, dflash_status)) {
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        params.speculative.draft.mparams.path = draft_path;
        params.speculative.draft.n_max = static_cast<int32_t>(dflash_block_size - 1);
        params.speculative.draft.n_min = 0;
        status = "enabled_dflash";
        return true;
    }
    if (dflash_status != "draft_not_dflash") {
        status = dflash_status;
        return false;
    }
    if (!has_local_cuda_device) {
        status = "local_cuda_unavailable";
        return false;
    }
    aci_dspark_target_metadata target_metadata;
    if (!aci_model_path_dspark_target_supported(params.model.path, target_metadata, status)) {
        return false;
    }

    uint32_t block_size = 0;
    bool sample_from_anchor = true;
    if (!aci_model_path_dspark_draft_supported(draft_path, target_metadata, block_size, sample_from_anchor, status)) {
        return false;
    }

    // Larger Inkling verification blocks can change greedy token IDs. Limit
    // both the default and explicit requests to the verified one/two-token paths.
    const uint32_t block_limit = sample_from_anchor ? block_size : block_size - 1;
    const uint32_t max_draft = target_metadata.is_inkling2 ? std::min(block_limit, 2u) : block_limit;
    if (target_metadata.is_inkling2 && params.speculative.draft.n_max_user_set && params.speculative.draft.n_max > 2) {
        LOG_WRN("%s: limiting Inkling 2 DSpark to two draft tokens for greedy parity\n", __func__);
    }
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    params.speculative.draft.mparams.path = draft_path;
    if (!params.speculative.draft.n_max_user_set) {
        params.speculative.draft.n_max = static_cast<int32_t>(std::min(max_draft, 7u));
    } else {
        params.speculative.draft.n_max = std::min<int32_t>(
            params.speculative.draft.n_max, static_cast<int32_t>(max_draft));
    }
    params.speculative.draft.n_min = 0;
    status = "enabled";
    return true;
}

// ---------------------------------------------------------------------------
// speculative mode reporting
// ---------------------------------------------------------------------------

std::string aci_speculative_mode(const common_params & params, bool dspark_configured, const std::string & dspark_status) {
    if (dspark_configured && dspark_status == "enabled") {
        return "dspark";
    }
    if (dspark_configured && dspark_status == "enabled_dflash") {
        return "dflash";
    }
    if (std::find(params.speculative.types.begin(),
                  params.speculative.types.end(),
                  COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end()) {
        return "mtp";
    }
    return "none";
}
