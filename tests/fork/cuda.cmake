if (GGML_CUDA)
    llama_build_and_test(test-cuda-weight-lifecycle.cpp)
    set_tests_properties(test-cuda-weight-lifecycle PROPERTIES SKIP_RETURN_CODE 77)
    # masked-chunk skip of the mma flash attention kernel: bit-identical to GGML_CUDA_FA_SKIP_MASKED=0
    llama_build_and_test(test-cuda-fattn-skip.cpp)
    set_tests_properties(test-cuda-fattn-skip PROPERTIES SKIP_RETURN_CODE 77)
    # Stream-K block count of the mma flash attention kernel on DGX Spark: aligned launches, declined launches bit-identical
    llama_build_and_test(test-cuda-fattn-align.cpp)
    set_tests_properties(test-cuda-fattn-align PROPERTIES SKIP_RETURN_CODE 77)
endif()
