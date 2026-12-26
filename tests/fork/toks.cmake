# the vocabs toks serves (src/llama-toks.cpp) keep their native path covered too
foreach (vocab falcon gemma-4 gpt-2)
    llama_test(test-tokenizer-0 NAME test-tokenizer-0-${vocab}-native ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-${vocab}.gguf)
    set_property(TEST test-tokenizer-0-${vocab}-native PROPERTY ENVIRONMENT ACI_TOKS=0)
endforeach()

# llama_tokenize against the frozen toks challenges (tests/toks-fixtures/v1 and tests/toks-fixtures/families); pinned roots
if (TARGET toks)
    llama_build(test-tokenizer-toks.cpp)
    llama_build(test-tokenizer-toks-embed.cpp)

    # the speed class: a target toks has asm kernels for must bind them (cmake/toks.cmake decides what is compiled)
    llama_build(test-tokenizer-toks-tier.cpp)
    set(TOKS_TIER_ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    if (TOKS_PORTABLE STREQUAL "ON")
        list(APPEND TOKS_TIER_ARGS --portable-asked)
    endif()
    add_test(NAME test-tokenizer-toks-tier COMMAND test-tokenizer-toks-tier ${TOKS_TIER_ARGS})
    set_property(TEST test-tokenizer-toks-tier PROPERTY LABELS main)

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

    # the embedded route: vocab-only GGUFs built here that carry their model's tokenizer.json
    # (tests/toks-fixtures/embedded/README.md). Arguments after the base vocab: the expected ids to judge by, the
    # tokenizer.json to embed, the recorded canary to add (or none), the edits that make a variant (or none), the
    # expectation, and for embedded-refused the text the refusal must contain and where the vocab must fall back to.
    set(TOKS_EMBEDDED      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/embedded)
    set(TOKS_EMBEDDED_ROOT eddd2ed5cb4f28dba364e3a7868dcad7670a2055d64c47cff3e160de7a1d1aea)
    set(TOKS_VOCAB_GPT2 ggml-vocab-gpt-2.gguf    cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac)
    set(TOKS_VOCAB_BERT ggml-vocab-bert-bge.gguf fbcbe22278fb302694d5f4a41bfe48c5f90e8e3554eab1c0435387dff654a854)
    set(TOKS_VOCAB_T5   ggml-vocab-t5-small.gguf c92b375b715e6a81c16edc91295c45d73e45f22070faddec10cf5f399ef6ca7f)
    set(TOKS_VOCAB_SPM  ggml-vocab-llama-spm.gguf 16c3724582d59aa8bf84711894e833f916ee46a31d80e21312759c48bf8d0e69)

    function(llama_test_toks_embedded name vocab vocab_sha256 family tokenizer canary edits expect)
        set(TEST_NAME test-tokenizer-toks-embedded-${name})
        set(REASON "")
        set(FALLBACK native)
        if (ARGC GREATER 8)
            set(REASON ${ARGV8})
        endif()
        if (ARGC GREATER 9)
            set(FALLBACK ${ARGV9})
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED} -DROOT=${TOKS_EMBEDDED_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DTOKENIZER=${tokenizer} -DCANARY=${canary} -DEDITS=${edits}
            -DEXPECT=${expect} "-DREASON=${REASON}" -DFALLBACK=${FALLBACK}
            -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed> -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/${name}
            -P ${TOKS_EMBEDDED}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
    endfunction()

    # served from the embedded file, every id exact: byte-level BPE, WordPiece, Unigram
    llama_test_toks_embedded(gpt2     ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2              none embedded)
    llama_test_toks_embedded(bert-bge ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none embedded)
    llama_test_toks_embedded(t5-small ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none embedded)
    # the same with every text over 1 KiB encoded in parts at toks's certified cut points
    llama_test_toks_embedded(gpt2-chunked     ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2              none embedded)
    llama_test_toks_embedded(bert-bge-chunked ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none embedded)
    llama_test_toks_embedded(t5-small-chunked ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none embedded)
    set_property(TEST test-tokenizer-toks-embedded-gpt2-chunked test-tokenizer-toks-embedded-bert-bge-chunked
        test-tokenizer-toks-embedded-t5-small-chunked PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)

    # parse_special == false follows the GGUF token types, not the file's special flags, in both directions:
    # [MASK] user-defined in the GGUF and special in the file must be matched in user text (its own expected ids);
    # [MASK] control in the GGUF and non-special in the file must not be (the unedited vocab's expected ids)
    llama_test_toks_embedded(bert-bge-retyped   ${TOKS_VOCAB_BERT} bert-bge-retyped bge-small-en-v1.5 bge-small-en-v1.5 retype:103:4 embedded)
    llama_test_toks_embedded(bert-bge-unflagged ${TOKS_VOCAB_BERT} bert-bge         bge-small-en-v1.5 bge-small-en-v1.5 unspecial:103: embedded)

    # a GGUF that records no hf ids is served only if toks agrees with the native tokenizer on the probes: gpt2's
    # does, t5-small's native tokenizer differs from hf on them, and nothing says which is right
    llama_test_toks_embedded(gpt2-no-canary     ${TOKS_VOCAB_GPT2} gpt2     gpt2     none none embedded)
    llama_test_toks_embedded(t5-small-no-canary ${TOKS_VOCAB_T5}   t5-small t5-small none none embedded-refused "the native tokenizer on probe")

    # negative controls: an embedded file that does not describe the GGUF's vocab, or that fails its canary, is not
    # used. gpt2 then falls back to the rebuilt route (still exact) unless the vocab itself changed.
    llama_test_toks_embedded(gpt2-token-edited ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2 rename:1000:zzzz embedded-refused "token 1000 is" native)
    llama_test_toks_embedded(gpt2-token-retyped ${TOKS_VOCAB_GPT2} gpt2    gpt2              gpt2 retype:1000:3    embedded-refused "is not an added token" native)
    llama_test_toks_embedded(gpt2-wrong-file   ${TOKS_VOCAB_GPT2} gpt2     bge-small-en-v1.5 gpt2 none             embedded-refused "in the embedded tokenizer" family)
    llama_test_toks_embedded(gpt2-canary-wrong ${TOKS_VOCAB_GPT2} gpt2     gpt2              gpt2 canary-flip      embedded-refused "the hf ids recorded in the GGUF on probe 0" family)
    llama_test_toks_embedded(bert-bge-token-edited ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 rename:2000:zzzz embedded-refused "token 2000 is" native)
    # another vocab type's file on a sentencepiece vocab
    llama_test_toks_embedded(spm-wrong-file ${TOKS_VOCAB_SPM} gpt2 gpt2 none none embedded-refused "is beyond the GGUF's 32000 tokens" native)
    # ACI_TOKS=0 keeps an embedding GGUF native, and the native tokenizers miss the challenge, so it tells them apart
    llama_test_toks_embedded(bert-bge-aci-toks-0   ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none native)
    llama_test_toks_embedded(bert-bge-native-fails ${TOKS_VOCAB_BERT} bert-bge bge-small-en-v1.5 bge-small-en-v1.5 none native-fails)
    llama_test_toks_embedded(t5-small-native-fails ${TOKS_VOCAB_T5}   t5-small t5-small          t5-small          none native-fails)

    # the embedded route for sentencepiece BPE vocabs (tests/toks-fixtures/embedded-spm/README.md): the same harness
    # on its own frozen challenge
    set(TOKS_EMBEDDED_SPM      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/embedded-spm)
    set(TOKS_EMBEDDED_SPM_ROOT 0712c9c8a414e7e3d2d9425e0529972176a19b73e39fd74562b62e8497d8fcfe)
    set(TOKS_VOCAB_PHI3    ggml-vocab-phi-3.gguf      967d7190d11c4842eab697079d98d56c2116e10eb617be355a2733bfc132e326)
    set(TOKS_VOCAB_MISTRAL ggml-vocab-mistral-7b.gguf b9bdca3e10f378355480c12212259141e1ee364e11ded6ae82d5e72e44cbbde8)

    function(llama_test_toks_embedded_spm name vocab vocab_sha256 family tokenizer canary edits expect)
        set(TEST_NAME test-tokenizer-toks-embedded-spm-${name})
        set(REASON "")
        set(FALLBACK native)
        if (ARGC GREATER 8)
            set(REASON ${ARGV8})
        endif()
        if (ARGC GREATER 9)
            set(FALLBACK ${ARGV9})
        endif()
        add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED_SPM} -DROOT=${TOKS_EMBEDDED_SPM_ROOT}
            -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab} -DGGUF_SHA256=${vocab_sha256}
            -DFAMILY=${family} -DTOKENIZER=${tokenizer} -DCANARY=${canary} -DEDITS=${edits}
            -DEXPECT=${expect} "-DREASON=${REASON}" -DFALLBACK=${FALLBACK}
            -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed> -DBIN=$<TARGET_FILE:test-tokenizer-toks>
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded-spm/${name}
            -P ${TOKS_EMBEDDED}/check.cmake)
        set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
    endfunction()

    # served from the embedded file, every id exact: the Prepend + Replace pipeline with stripping added tokens
    # (Phi-3), the same pipeline as Llama 2 derivatives carry it, and the Metaspace pipeline (Mistral)
    llama_test_toks_embedded_spm(phi-3      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct phi-3-mini-4k-instruct none embedded)
    llama_test_toks_embedded_spm(llama-spm  ${TOKS_VOCAB_SPM}     llama-spm  elyza-japanese-llama-2-7b    elyza-japanese-llama-2-7b    none embedded)
    llama_test_toks_embedded_spm(mistral-7b ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        mistral-7b-v0.1        none embedded)
    llama_test_toks_embedded_spm(phi-3-chunked      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct phi-3-mini-4k-instruct none embedded)
    llama_test_toks_embedded_spm(llama-spm-chunked  ${TOKS_VOCAB_SPM}     llama-spm  elyza-japanese-llama-2-7b    elyza-japanese-llama-2-7b    none embedded)
    llama_test_toks_embedded_spm(mistral-7b-chunked ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        mistral-7b-v0.1        none embedded)
    set_property(TEST test-tokenizer-toks-embedded-spm-phi-3-chunked test-tokenizer-toks-embedded-spm-llama-spm-chunked
        test-tokenizer-toks-embedded-spm-mistral-7b-chunked PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
    # parse_special == false follows the GGUF token types: <unk> user-defined in the GGUF is matched in user text
    llama_test_toks_embedded_spm(llama-spm-retyped ${TOKS_VOCAB_SPM} llama-spm-retyped elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b retype:0:4 embedded)
    # no recorded hf ids: served only if toks agrees with the native tokenizer on the probes
    llama_test_toks_embedded_spm(mistral-7b-no-canary ${TOKS_VOCAB_MISTRAL} mistral-7b mistral-7b-v0.1        none none embedded)
    llama_test_toks_embedded_spm(phi-3-no-canary      ${TOKS_VOCAB_PHI3}    phi-3      phi-3-mini-4k-instruct none none embedded-refused "the native tokenizer on probe")
    # negative controls, each of which must log the refusal and leave the vocab native
    llama_test_toks_embedded_spm(phi-3-token-edited ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct rename:1000:zzzz embedded-refused "token 1000 is")
    llama_test_toks_embedded_spm(phi-3-token-retyped ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct retype:1000:3 embedded-refused "is not an added token")
    llama_test_toks_embedded_spm(phi-3-wrong-file   ${TOKS_VOCAB_PHI3} phi-3 mistral-7b-v0.1        phi-3-mini-4k-instruct none             embedded-refused "in the embedded tokenizer")
    llama_test_toks_embedded_spm(phi-3-canary-wrong ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct canary-flip      embedded-refused "the hf ids recorded in the GGUF on probe 0")
    # Llama 2's own tokenizer.json never matches <s> and </s> inside text (they are normalized added tokens): a file
    # that would turn a chat template's control tokens into pieces is not served, whatever its recorded ids say
    llama_test_toks_embedded_spm(llama-2-file-loses-control-tokens ${TOKS_VOCAB_SPM} llama-2-file llama-2-7b llama-2-7b none embedded-refused "does not find control token")
    # a file may spell a byte token as the byte itself (Gemma's has a tab where the GGUF has <0x09>): the same token,
    # the same ids. Any other spelling of it is another token.
    llama_test_toks_embedded_spm(llama-spm-byte-spelled-raw   ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b "tab-token=\\t" embedded)
    llama_test_toks_embedded_spm(llama-spm-byte-spelled-wrong ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b "tab-token=\\u000b" embedded-refused "token 12 is")
    # a GGUF whose own sentencepiece settings contradict its embedded file keeps the tokenization it had
    llama_test_toks_embedded_spm(llama-spm-other-settings ${TOKS_VOCAB_SPM} llama-spm elyza-japanese-llama-2-7b elyza-japanese-llama-2-7b no-space-prefix embedded-refused "disagree on plain text")
    # ACI_TOKS=0 keeps the GGUF native, and the native tokenizer misses the Phi-3 challenge, so it tells them apart
    llama_test_toks_embedded_spm(phi-3-aci-toks-0   ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct none native)
    llama_test_toks_embedded_spm(phi-3-native-fails ${TOKS_VOCAB_PHI3} phi-3 phi-3-mini-4k-instruct phi-3-mini-4k-instruct none native-fails)

    # a text toks does not encode takes the native path: counted and reported (tests/test-tokenizer-toks-fallback.cpp).
    # The test reads the counter through src/llama-toks.h, which a Windows DLL does not export.
    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        llama_build(test-tokenizer-toks-fallback.cpp)
        add_test(NAME test-tokenizer-toks-fallback-bpe COMMAND test-tokenizer-toks-fallback
            ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf same)
        add_test(NAME test-tokenizer-toks-fallback-wordpiece COMMAND ${CMAKE_COMMAND}
            -DDIR=${TOKS_EMBEDDED} -DGGUF=${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf
            -DTOKENIZER=bge-small-en-v1.5 -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed>
            -DBIN=$<TARGET_FILE:test-tokenizer-toks-fallback> -DEXPECT=differs
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/fallback-wordpiece
            -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-fallback.cmake)
        set_property(TEST test-tokenizer-toks-fallback-bpe test-tokenizer-toks-fallback-wordpiece
            PROPERTY ENVIRONMENT ACI_TOKS_FALLBACK_OVER_BYTES=96)
        set_property(TEST test-tokenizer-toks-fallback-bpe test-tokenizer-toks-fallback-wordpiece PROPERTY LABELS main)
    endif()

    # challenges written by tests/toks-fixtures/tools/toks_family.py. Each has a families.cmake that lists its families
    # with toks_challenge_family(); the root is pinned here. A family whose vocab is in models/ always runs. A family
    # whose vocab is not in the tree (10-15 MB each) runs when ACI_TOKS_VOCAB_DIR names a directory holding the vocab
    # with the pinned sha256, and is reported as skipped otherwise.
    set(ACI_TOKS_VOCAB_DIR "" CACHE PATH "aci: directory with the vocab GGUFs of the toks challenge families that are not in models/")
    set(TOKS_COVERED qwen35 gemma4 gpt-2 falcon llama-bpe deepseek-llm deepseek-coder starcoder refact mpt command-r pixtral llama4 joyai-llm modern-bert)
    set(TOKS_COVERED_EXTERNAL "")

    function(toks_challenge_family family pre vocab vocab_sha256 where native)
        if (pre STREQUAL "")
            set(pre no-pre)
        endif()
        if (where STREQUAL "models")
            set(gguf ${PROJECT_SOURCE_DIR}/models/${vocab})
            set(TOKS_COVERED ${TOKS_COVERED} ${pre} PARENT_SCOPE)
        else()
            set(gguf ${ACI_TOKS_VOCAB_DIR}/${vocab})
            set(TOKS_COVERED_EXTERNAL ${TOKS_COVERED_EXTERNAL} ${pre} PARENT_SCOPE)
        endif()
        set(modes toks chunked)
        if (native STREQUAL "native-fails")
            list(APPEND modes native-fails)
        endif()
        foreach (mode IN LISTS modes)
            set(TEST_NAME test-tokenizer-toks-${family})
            set(EXPECT toks)
            if (NOT mode STREQUAL "toks")
                set(TEST_NAME ${TEST_NAME}-${mode})
            endif()
            if (mode STREQUAL "native-fails")
                set(EXPECT native-fails)
            endif()
            if (where STREQUAL "external" AND NOT ACI_TOKS_VOCAB_DIR)
                add_test(NAME ${TEST_NAME} COMMAND test-tokenizer-toks --skip
                    "${vocab} is not in the tree; configure with -DACI_TOKS_VOCAB_DIR=<dir> to run this test")
                set_property(TEST ${TEST_NAME} PROPERTY SKIP_RETURN_CODE 77)
            else()
                add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_COMMAND}
                    -DDIR=${TOKS_CHALLENGE_GENERATED} -DROOT=${TOKS_CHALLENGE_GENERATED_ROOT}
                    -DGGUF=${gguf} -DGGUF_SHA256=${vocab_sha256}
                    -DFAMILY=${family} -DEXPECT=${EXPECT} -DBIN=$<TARGET_FILE:test-tokenizer-toks>
                    -P ${TOKS_CHALLENGE_GENERATED}/check.cmake)
                if (mode STREQUAL "chunked")
                    set_property(TEST ${TEST_NAME} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=1024)
                endif()
            endif()
            set_property(TEST ${TEST_NAME} PROPERTY LABELS main)
        endforeach()
    endfunction()

    macro(toks_generated_challenge name root)
        set(TOKS_CHALLENGE_GENERATED      ${CMAKE_CURRENT_SOURCE_DIR}/toks-fixtures/${name})
        set(TOKS_CHALLENGE_GENERATED_ROOT ${root})
        include(${TOKS_CHALLENGE_GENERATED}/families.cmake)
    endmacro()

    toks_generated_challenge(families-3 cefc112b365d8d3f6a040c2f6f985db21341876cd981dd4fdeda329540d8daeb)
    toks_generated_challenge(families-4 5c3581d7e1b4411791d3ed64aaa7beeb3d06841db7c7b35ad4f4e0ef8e2dc4c0)
    toks_generated_challenge(families-special-tokens f92f649617d73f1dd4dc2ed8532fb97c298b5ae51985a5d360b3f4fe50dd2348)
    toks_generated_challenge(families-5 db64444fd585b6edc87dfc868ce2a331ecf6da4a6145232eb97212097b889d68)
    toks_generated_challenge(families-6 e46d653f60687db60e5c2a815029ea0cc5198efa1d061ef96db65b56b4399ced)

    # every pre-tokenizer in src/llama-toks.cpp's k_verified must be judged by one of the challenge tests above, so a
    # family cannot be switched on without a test. The test also says which pre-tokenizers were not judged in this
    # build because their vocab is outside the tree.
    add_test(NAME test-tokenizer-toks-coverage COMMAND ${CMAKE_COMMAND}
        -DSRC=${PROJECT_SOURCE_DIR}/src/llama-toks.cpp
        "-DCOVERED=${TOKS_COVERED}" "-DCOVERED_EXTERNAL=${TOKS_COVERED_EXTERNAL}" "-DVOCAB_DIR=${ACI_TOKS_VOCAB_DIR}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-coverage.cmake)
    set_property(TEST test-tokenizer-toks-coverage PROPERTY LABELS main)

    if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
        # toks's internal headers are C17 (_Static_assert); cl compiles C as C89 plus extensions unless told
        if (MSVC)
            set_source_files_properties(toks-scr-inspect.c PROPERTIES COMPILE_OPTIONS "/std:c17")
        endif()
        # the benchmark reads clocks and resident memory through POSIX and Mach interfaces: not built on Windows
        if (NOT WIN32)
            llama_build(test-tokenizer-toks-bench.cpp toks-scr-inspect.c)
            target_include_directories(test-tokenizer-toks-bench PRIVATE
                ${PROJECT_SOURCE_DIR}/src
                ${PROJECT_SOURCE_DIR}/vendor/toks/include
                ${PROJECT_SOURCE_DIR}/vendor/toks/src/core
                ${PROJECT_SOURCE_DIR}/vendor/toks/src/platform)
            if (TARGET cpp-httplib)
                target_link_libraries(test-tokenizer-toks-bench PRIVATE cpp-httplib)
                target_compile_definitions(test-tokenizer-toks-bench PRIVATE LLAMA_TOKS_BENCH_HTTPLIB=1)
            endif()
        endif()

        llama_build(test-tokenizer-toks-warm.cpp toks-scr-inspect.c)
        target_include_directories(test-tokenizer-toks-warm PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR}/vendor/toks/include
            ${PROJECT_SOURCE_DIR}/vendor/toks/src/core
            ${PROJECT_SOURCE_DIR}/vendor/toks/src/platform)
        llama_test(test-tokenizer-toks-warm NAME test-tokenizer-toks-warm-qwen38 LABEL main
            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen38.gguf)
        llama_test(test-tokenizer-toks-warm NAME test-tokenizer-toks-warm-llama3 LABEL main
            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)

        # long texts are encoded in parts and on a thread pool: the ids must be those of one toks call over the whole
        # text (tests/test-tokenizer-toks-chunk.cpp). Run at the part size in use and at small ones, where a text
        # crosses many cuts, for each kind of tokenizer toks serves.
        llama_build(test-tokenizer-toks-chunk.cpp)
        target_include_directories(test-tokenizer-toks-chunk PRIVATE ${PROJECT_SOURCE_DIR}/vendor/toks/include)
        function(llama_test_toks_chunk name vocab chunk_bytes)
            llama_test(test-tokenizer-toks-chunk NAME test-tokenizer-toks-chunk-${name} LABEL main
                ARGS ${PROJECT_SOURCE_DIR}/models/${vocab})
            if (chunk_bytes)
                set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${chunk_bytes})
            endif()
        endfunction()
        function(llama_test_toks_chunk_embedded name dir vocab tokenizer chunk_bytes)
            add_test(NAME test-tokenizer-toks-chunk-${name} COMMAND ${CMAKE_COMMAND}
                -DDIR=${dir} -DGGUF=${PROJECT_SOURCE_DIR}/models/${vocab}
                -DTOKENIZER=${tokenizer} -DEMBED=$<TARGET_FILE:test-tokenizer-toks-embed>
                -DBIN=$<TARGET_FILE:test-tokenizer-toks-chunk> -DEXPECT=check
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toks-embedded/chunk-${name}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/toks-fallback.cmake)
            set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY LABELS main)
            if (chunk_bytes)
                set_property(TEST test-tokenizer-toks-chunk-${name} PROPERTY ENVIRONMENT ACI_TOKS_CHUNK_BYTES=${chunk_bytes})
            endif()
        endfunction()
        llama_test_toks_chunk(qwen38         ggml-vocab-qwen38.gguf            "")
        llama_test_toks_chunk(qwen38-4k      ggml-vocab-qwen38.gguf            4096)
        llama_test_toks_chunk(qwen38-20k     ggml-vocab-qwen38.gguf            20000)
        llama_test_toks_chunk(gemma4-4k      ggml-vocab-gemma-4.gguf           4096)
        llama_test_toks_chunk(dsv4-flash     ggml-vocab-deepseek-v4-flash.gguf "")
        llama_test_toks_chunk(dsv4-flash-4k  ggml-vocab-deepseek-v4-flash.gguf 4096)
        llama_test_toks_chunk(llama-bpe-4k   ggml-vocab-llama-bpe.gguf         4096)
        llama_test_toks_chunk_embedded(wordpiece        ${TOKS_EMBEDDED}     ggml-vocab-bert-bge.gguf bge-small-en-v1.5      "")
        llama_test_toks_chunk_embedded(wordpiece-4k     ${TOKS_EMBEDDED}     ggml-vocab-bert-bge.gguf bge-small-en-v1.5      4096)
        llama_test_toks_chunk_embedded(unigram          ${TOKS_EMBEDDED}     ggml-vocab-t5-small.gguf t5-small               "")
        llama_test_toks_chunk_embedded(unigram-4k       ${TOKS_EMBEDDED}     ggml-vocab-t5-small.gguf t5-small               4096)
        llama_test_toks_chunk_embedded(sentencepiece    ${TOKS_EMBEDDED_SPM} ggml-vocab-phi-3.gguf    phi-3-mini-4k-instruct "")
        llama_test_toks_chunk_embedded(sentencepiece-4k ${TOKS_EMBEDDED_SPM} ggml-vocab-phi-3.gguf    phi-3-mini-4k-instruct 4096)
        llama_test_toks_chunk_embedded(mistral-4k       ${TOKS_EMBEDDED_SPM} ggml-vocab-mistral-7b.gguf mistral-7b-v0.1      4096)
    endif()
endif()
