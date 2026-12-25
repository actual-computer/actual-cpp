if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # an async copy behind several seconds of queued work, within one Metal backend and between two
    llama_build_and_test(test-metal-cpy-async.cpp)
    # a failed command buffer is reported once and the backend then works again
    llama_build_and_test(test-metal-recover.cpp)
    # the block map of a partial query tile keeps the flash attention output bitwise
    llama_build_and_test(test-metal-fa-partial.cpp)
    # the two K/V read forms of the one-row flash attention kernels give the same bits
    llama_build_and_test(test-metal-fa-vec-row-list.cpp)
endif()

if (APPLE AND GGML_METAL AND NOT GGML_BACKEND_DL)
    llama_build(test-metal-mma-rows.cpp)
    llama_test(test-metal-mma-rows NAME test-metal-mma-rows-32)
    set_tests_properties(test-metal-mma-rows-32 PROPERTIES ENVIRONMENT GGML_METAL_MMA_ROWS_MAX=32)
    llama_test(test-metal-mma-rows NAME test-metal-mma-rows-64)
    set_tests_properties(test-metal-mma-rows-64 PROPERTIES ENVIRONMENT GGML_METAL_MMA_ROWS_MAX=64)
endif()
