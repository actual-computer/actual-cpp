# the vocabs toks serves (src/llama-toks.cpp) keep their native path covered too
foreach (vocab falcon gemma-4 gpt-2)
    llama_test(test-tokenizer-0 NAME test-tokenizer-0-${vocab}-native ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-${vocab}.gguf)
    set_property(TEST test-tokenizer-0-${vocab}-native PROPERTY ENVIRONMENT ACI_TOKS=0)
endforeach()

# llama_tokenize against the frozen toks challenges (tests/toks-fixtures/v1 and tests/toks-fixtures/families); pinned roots
if (TARGET toks)
    llama_build(test-tokenizer-toks.cpp)

    set(TOKS_CHALLENGE      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/v1)
    set(TOKS_CHALLENGE_ROOT d3d02618f83ce31afb0a9ceb48f8ad5f9bca9d8a5619413c08efd6bbf31eb37f)

    # an extra argument is a chunk size: the same expectations with every text over it encoded in parts
    function(llama_test_toks family vocab vocab_sha256 expect)
        set(TEST_NAME test-tokenizer-toks-${family}-${expect})
        if (ARGC GREATER 4)
            set(TEST_NAME ${TEST_NAME}-chunked)
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE} -DROOT=${TOKS_CHALLENGE_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${expect} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (ARGC GREATER 4)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${ARGV4})
        endif()
    endfunction()

    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 toks)
    llama_test_toks(gemma4 ggml-vocab-gemma-4.gguf 58b1ba0b57f3b4d7c468ba4ffd91ad85190346a3d7ad7e71d1cabaae8a14bb65 toks)
    llama_test_toks(gpt2   ggml-vocab-gpt-2.gguf   cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac toks)
    llama_test_toks(falcon ggml-vocab-falcon.gguf  9f0bf8b0733680398b72e652e90f260f43782f326e75545fc0e49611a5ba35ad toks)
    # the native tokenizer misses Qwen 3.8's NFC texts: the challenge has to reject it
    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 native-fails)

    # long texts are encoded in parts at toks's certified cut points; force that path on every text over 1 KiB
    llama_test_toks(qwen38 ggml-vocab-qwen38.gguf  76ab603a179fb2851b3748fe822d3a999f862814b9790f653682806a480df667 toks 1024)
    llama_test_toks(gemma4 ggml-vocab-gemma-4.gguf 58b1ba0b57f3b4d7c468ba4ffd91ad85190346a3d7ad7e71d1cabaae8a14bb65 toks 1024)
    llama_test_toks(gpt2   ggml-vocab-gpt-2.gguf   cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac toks 1024)
    llama_test_toks(falcon ggml-vocab-falcon.gguf  9f0bf8b0733680398b72e652e90f260f43782f326e75545fc0e49611a5ba35ad toks 1024)

    # the families added after the v1 challenge was frozen (tests/toks-fixtures/families/README.md)
    set(TOKS_CHALLENGE_NEW   ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/families)
    set(TOKS_CHALLENGE_NEW_ROOT e2afc263aaac5484ecd03179b07423924a948294c3a3929d5c73e1c5c7b6892c)

    # an extra argument is a mode other than toks (native-fails) or a chunk size: the same expectations with every text
    # over it encoded in parts
    function(llama_test_toks_new family vocab vocab_sha256)
        set(TEST_NAME test-tokenizer-toks-${family})
        set(EXPECT toks)
        set(CHUNK "")
        if (ARGC GREATER 3)
            if (ARGV3 STREQUAL "native-fails")
                set(EXPECT native-fails)
                set(TEST_NAME ${TEST_NAME}-native-fails)
            else()
                set(CHUNK ${ARGV3})
                set(TEST_NAME ${TEST_NAME}-chunked)
            endif()
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_NEW} -DROOT=${TOKS_CHALLENGE_NEW_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_NEW}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (CHUNK)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${CHUNK})
        endif()
    endfunction()

    foreach (chunk "" 1024)
        llama_test_toks_new(llama3        ggml-vocab-llama-bpe.gguf       97272e430d53bc7688f52d5e0ad8ea8f163ede9f1bbd1694feaa504797d5d96e ${chunk})
        llama_test_toks_new(deepseek-llm   ggml-vocab-deepseek-llm.gguf   867f77537b54565f0d81d508c04edc41aa1d4ffc1a92745f225b4c1b02755f76 ${chunk})
        llama_test_toks_new(deepseek-coder ggml-vocab-deepseek-coder.gguf 91cb1379f2e33af1c4866b194622b7a0e12e8f0c9dba7ba2f10d55978730bec1 ${chunk})
        llama_test_toks_new(starcoder     ggml-vocab-starcoder.gguf       fedb892b4e1bd3c1f2fcdae356440b14fb458f4264d586e5c987ed93df4e174d ${chunk})
        llama_test_toks_new(refact        ggml-vocab-refact.gguf          ac3ceda902fed91ccf74312b305d9b86c37e4f8e35fa9cc6ef3ce34fca7d4678 ${chunk})
        llama_test_toks_new(mpt           ggml-vocab-mpt.gguf             59dc382612866d1fc6c11ea531318d327598f3412d9c8f8600607cdf3030898f ${chunk})
        llama_test_toks_new(command-r     ggml-vocab-command-r.gguf       a2f8cfea952ef7c391a6d92a1c309d0bd32e36384d9b9230569a7425732f27d9 ${chunk})
    endforeach()
    # both normalize to NFC, which the native tokenizer skips: the challenge has to reject native
    llama_test_toks_new(mpt           ggml-vocab-mpt.gguf             59dc382612866d1fc6c11ea531318d327598f3412d9c8f8600607cdf3030898f native-fails)
    llama_test_toks_new(command-r     ggml-vocab-command-r.gguf       a2f8cfea952ef7c391a6d92a1c309d0bd32e36384d9b9230569a7425732f27d9 native-fails)

    # the vocabs added by the families-2 challenge (tests/toks-fixtures/families-2/README.md)
    set(TOKS_CHALLENGE_NEW2      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/families-2)
    set(TOKS_CHALLENGE_NEW2_ROOT 25de18959c3fe80ece018be5b215bbed3b1303c3cdfd96292a561c3c36a00611)

    function(llama_test_toks_new2 family vocab vocab_sha256)
        set(TEST_NAME test-tokenizer-toks-${family})
        set(EXPECT toks)
        set(CHUNK "")
        if (ARGC GREATER 3)
            if (ARGV3 STREQUAL "native-fails")
                set(EXPECT native-fails)
                set(TEST_NAME ${TEST_NAME}-native-fails)
            else()
                set(CHUNK ${ARGV3})
                set(TEST_NAME ${TEST_NAME}-chunked)
            endif()
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_NEW2} -DROOT=${TOKS_CHALLENGE_NEW2_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_NEW2}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        if (CHUNK)
            set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${CHUNK})
        endif()
    endfunction()

    # no native-fails mode here: the native tokenizer now passes this challenge on all four vocabs
    foreach (mode "" 1024)
        llama_test_toks_new2(nemotron-super-vl  ggml-vocab-nemotron-3.5-super-vl.gguf  bfd46c2a175e7d997350fce01e9071fb9a3836f3c9568c978e23dc4b3a8d806d ${mode})
        llama_test_toks_new2(nemotron-lightning ggml-vocab-nemotron-3.5-lightning.gguf ac28da3756f5efb793bbedbdf3570cf65ef2bab33a6d64712553be99fdf8ce58 ${mode})
        llama_test_toks_new2(muse-glimmer       ggml-vocab-muse-glimmer.gguf           e46ff7608ef5cdc374bd1d6a3bcda28cc45371f8996e2e89997c2d48a5194f4c ${mode})
        llama_test_toks_new2(deepseek-v4        ggml-vocab-deepseek-v4-flash.gguf      dfe6c64c96fa64003876567f281960420d02447c6d8059560eb97e21ef283a3a ${mode})
    endforeach()

    # Laya (modern-bert): its native tokenizer disagrees with hf, so its canary uses golden ids (tests/toks-fixtures/laya)
    set(TOKS_CHALLENGE_LAYA ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/laya)
    foreach (expect toks chunked native-fails golden-rejects)
        set(LAYA_EXPECT ${expect})
        if (expect STREQUAL "chunked")
            set(LAYA_EXPECT toks)
        endif()
        add_test(NAME test-tokenizer-toks-laya-${expect} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_CHALLENGE_LAYA} -DROOT=22d5c6dd34dc1e0467af143e36f493253e25aeb0c9676ccfd0111131d4c0a9c6
            -DGGUF=${PROJECT_SOURCE_DIR}/models/ggml-vocab-laya-multilingual.gguf -DGGUF_SHA256=4ee171ade2cc590dfb6c8a65beec5f7c0a425a730568ac08a01e8300bdc22fab
            -DFAMILY=laya -DEXPECT=${LAYA_EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -P ${TOKS_CHALLENGE_LAYA}/check.cmake)
        set_property(TEST test-tokenizer-toks-laya-${expect} PROPERTY LABELS main)
        if (expect STREQUAL "chunked")
            set_property(TEST test-tokenizer-toks-laya-${expect} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
        endif()
    endforeach()

    # every pre-tokenizer in src/llama-toks.cpp's k_verified must be judged by one of the challenge tests above, so a
    # family cannot be switched on without CI coverage
    add_test(NAME test-tokenizer-toks-coverage COMMAND ${CMAKE_COMMAND}
        -DSRC=${PROJECT_SOURCE_DIR}/src/llama-toks.cpp
        "-DCOVERED=qwen35;gemma4;gpt-2;falcon;llama-bpe;deepseek-llm;deepseek-coder;starcoder;refact;mpt;command-r;pixtral;llama4;joyai-llm;modern-bert"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-coverage.cmake)
    set_property(TEST test-tokenizer-toks-coverage PROPERTY LABELS main)
endif()
