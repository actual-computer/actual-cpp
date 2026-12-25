# fork: test-llama-archs sub-tests and the tests built on its synthetic models
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # DFlash layer-input extraction consistency (M1/M2) and the backend-sampling
    # multi-output guard (B1 regression); both CPU-only, no fixtures needed.
    llama_test(test-llama-archs NAME test-layer-inp-extraction
        ARGS --extract-test -s 1068021971)
    llama_test(test-llama-archs NAME test-backend-sampling-multi-output
        ARGS --backend-sampling-test -s 1068021971)
    llama_test(test-llama-archs NAME test-ssm-beta-alpha-cat-model
        ARGS --ssm-ab-test -s 1068021971)
    llama_test(test-llama-archs NAME test-multi-seq-weight-mm
        ARGS --multi-seq-mm-test -s 1068021971)
    llama_test(test-llama-archs NAME test-scattered-seq
        ARGS --scattered-seq-test -s 1068021971)

    if (GGML_METAL)
        llama_test(test-llama-archs NAME test-qwen4exp-mtp-metal
            ARGS -a qwen4exp -s 1068021971)
        set_tests_properties(test-qwen4exp-mtp-metal PROPERTIES
            ENVIRONMENT "GGML_METAL_TENSOR_DISABLE=1")
    endif()

    # fork: standalone recurrent rollback test, kept for the checkpoint buffer check (upstream folded the rest into test-llama-context)
    llama_build(test-recurrent-state-rollback.cpp)
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # byte-exact partial-accept recurrent-state rollback for every arch on the
    # RS rollback allow-list (llm_arch_supports_rs_rollback); builds its own
    # synthetic fixtures in-process via the test-llama-archs machinery
    llama_build_and_test(test-rs-rollback-exact.cpp)
    llama_build_and_test(test-rs-window-ngram.cpp)

    # byte-exact state save/load through the batched async io path and the
    # pinned host-buffer prompt-cache destinations; builds its
    # own synthetic qwen35, llama and gemma3 fixtures in-process
    llama_build_and_test(test-state-save-load-exact.cpp)

    # the parallel KQ mask fill of a unified multi-sequence KV cache gives the logits of the serial fill
    llama_build_and_test(test-kq-mask-parallel.cpp)

    # per-sequence block placement in a KV cache shared by several sequences: block purity, off switch, tail removal,
    # release and refill, capacity (CPU, forced); "auto" runs the default-on gate on the build's own devices
    llama_build_and_test(test-kv-seq-blocks.cpp)
    llama_test(test-kv-seq-blocks NAME test-kv-seq-blocks-auto ARGS auto)
endif()
