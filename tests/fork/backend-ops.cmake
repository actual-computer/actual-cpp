# the K-quant MUL_MAT cases again with the fused Q4_K/Q6_K -> f16 GEMM forced on (the default on sm_120 and GB10)
# and forced off (GB10's MMQ route, sm_120's dequant + f16 cuBLAS route); the env is read once per process, hence separate tests. The kernel only
# runs on sm_120 and GB10; elsewhere both repeat the default route.
if (GGML_CUDA)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-kqf16
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-cuda-kqf16 PROPERTIES ENVIRONMENT "GGML_CUDA_Q4K_F16_FUSED=1;GGML_CUDA_Q4K_SOA=0")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-kqf16-off
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-cuda-kqf16-off PROPERTIES ENVIRONMENT "GGML_CUDA_Q4K_F16_FUSED=0;GGML_CUDA_Q4K_SOA=0")
    # the int8 Q4_K GEMM cases (plain, ragged, sliced, FFN arms, views) at the default environment, its default route
    # on GB10 and sm_120; the two kqf16 tests above force it off so kqf16 and MMQ stay covered there.
    # GGML_TEST_Q4K_REQUIRED turns a disabled GEMM on GB10 or sm_120 into a failure instead of "not supported". On
    # sm_120 the cases assert the slice cap both ways: batches of whole 2048-token slices must run the GEMM, every
    # other batch (512, 2044, 2100, 3000 tokens) must not.
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k|one_hot")
    set_tests_properties(test-backend-ops-cuda-q4ksoa PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:;GGML_TEST_Q4K_REQUIRED=set:1")
    # the same GEMM cases with sm_120's slice cap lifted (GGML_CUDA_Q4K_SOA_MIN_SLICE=0), so the GEMM's sub-2048 and
    # ragged launches stay covered there; and with a value that is not a decimal integer, which must keep the cap
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa-uncapped
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k_(gemm|ffn)")
    set_tests_properties(test-backend-ops-cuda-q4ksoa-uncapped PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=set:0;GGML_TEST_Q4K_REQUIRED=set:1")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q4ksoa-min-slice-text
               ARGS test -b CUDA0 -o MUL_MAT -p "q4k_gemm,n=2048,k=5120")
    set_tests_properties(test-backend-ops-cuda-q4ksoa-min-slice-text PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=set:off;GGML_TEST_Q4K_REQUIRED=set:1")
    # the Q6_K MUL_MAT cases at the default environment: on GB10 the fused f16 GEMM takes Q6_K from 256 tokens (1536 for
    # weights under 2048 rows), and the route cases fail if a Q6_K op below 2048 tokens lands on the wrong kernel
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q6k
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q6_K")
    set_tests_properties(test-backend-ops-cuda-q6k PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_KQF16_Q6K_MIN_NE11=unset:;GGML_CUDA_Q4K_F16_FUSED=unset:")
    # the GB10 prefill activation-format fusion cases (shared images, norm emission, fused gate/up GEMMs, cache keys) at
    # the default environment and with the int8 Q4_K GEMM off, where the fused Q4_K f16 GEMM takes the Q4_K blocks
    llama_test(test-backend-ops NAME test-backend-ops-cuda-pf
               ARGS test -b CUDA0 -o MUL_MAT -p "pf_|kqf16_ffn,|rms_silu_projection")
    set_tests_properties(test-backend-ops-cuda-pf PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-pf-q4k-off
               ARGS test -b CUDA0 -o MUL_MAT -p "pf_|kqf16_ffn,|rms_silu_projection")
    set_tests_properties(test-backend-ops-cuda-pf-q4k-off PROPERTIES ENVIRONMENT GGML_CUDA_Q4K_SOA=0)
    # the few-row MMQ cases (ggml-cuda/mmq-few.cu) at the default environment (the measured routes of the device, none
    # off GB10; the plain test-backend-ops ctest is excluded on GB10), with every mat-mul the kernel supports routed to
    # it, so each type and column-group count stays covered on devices whose routes skip it, with upstream's ranges
    # (GGML_CUDA_MMQ_FEW=upstream), and the quantized MUL_MAT cases with the
    # kernel off (the weight types it reads), where it must never launch and MMVQ / MMQ keep their coverage
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few PROPERTIES ENVIRONMENT_MODIFICATION "GGML_CUDA_MMQ_FEW=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-all
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-all PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=all)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-upstream
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-upstream PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=upstream)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-mmq-few-off
               ARGS test -b CUDA0 -o MUL_MAT -p "mmq_few|type_a=(q8_0|q3_K|q4_K|q5_K|q6_K|iq3_s|iq4_nl|iq4_xs|mxfp4),|^type_w=.*,t=(4|13|21)$")
    set_tests_properties(test-backend-ops-cuda-mmq-few-off PROPERTIES ENVIRONMENT GGML_CUDA_MMQ_FEW=0)
    # the Q8_0 MUL_MAT cases with the Q8_0 SoA layout forced off, so the GGUF-layout MMQ/MMVQ readers stay covered
    # on sm_120 and GB10, where the layout is the default
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa-off
               ARGS test -b CUDA0 -o MUL_MAT -p "type_a=q8_0")
    set_tests_properties(test-backend-ops-cuda-q8soa-off PROPERTIES ENVIRONMENT GGML_CUDA_Q8_0_SOA=0)
    # the Q8_0 MUL_MAT and SoA cases (padded GEMM, shared X cache, fusion arms, GET_ROWS) at the default
    # environment, the SoA layout's default route on sm_120 and GB10 (the plain test-backend-ops ctest is excluded on GB10)
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa
               ARGS test -b CUDA0 -o MUL_MAT,GET_ROWS -p "type_a=q8_0|^(n=|n_embd=)")
    set_tests_properties(test-backend-ops-cuda-q8soa PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_Q8_0_SOA=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11=unset:")
    # the GB10 mbarrier-ring GEMM cases (Q8_0 SoA plain and FFN arms, int8 Q4_K plain, view and FFN arms) with the ring
    # kernels' debug stall: one warp per CTA sleeps before issuing each refill and after each stage's full wait, so a
    # full barrier that passes readers before every copy landed, or a slot released before its last fragment load, is
    # caught on every run instead of at rare timings. On sm_120 the cases the GEMMs take there run the same way; elsewhere
    # they repeat the default route (gemm_ring reports "needs GB10, or sm_120 ...").
    llama_test(test-backend-ops NAME test-backend-ops-cuda-gemm-ring-stall
               ARGS test -b CUDA0 -o MUL_MAT -p "gemm_ring|q4k_(gemm|ffn|view)|soa_ffn_exact|^n_embd=2048,n_ff=4096,t=(2044|2048|3072|4096)")
    set_tests_properties(test-backend-ops-cuda-gemm-ring-stall PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_RING_DEBUG_STALL=set:1;GGML_CUDA_GEMM_RING=unset:;GGML_CUDA_Q4K_SOA=unset:;GGML_CUDA_Q4K_SOA_MIN_NE11=unset:;GGML_CUDA_Q4K_SOA_MIN_SLICE=unset:;GGML_CUDA_Q8_0_SOA=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=unset:;GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11=unset:;GGML_TEST_Q4K_REQUIRED=set:1")
    # a GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11 override below one token tile still keeps a 64-token batch off the GEMM
    llama_test(test-backend-ops NAME test-backend-ops-cuda-q8soa-min-ne11
               ARGS test -b CUDA0 -o MUL_MAT -p "^n=5120,k=5120,t=(64|300)$")
    set_tests_properties(test-backend-ops-cuda-q8soa-min-ne11 PROPERTIES ENVIRONMENT GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11=1)
    # the GDN and conv-state cases; the plain test-backend-ops ctest is excluded on GB10
    llama_test(test-backend-ops NAME test-backend-ops-cuda-gdn
               ARGS test -b CUDA0 -o GATED_DELTA_NET,SSM_CONV_STATE,CONV_CHAIN_EXACT,SSM_CONV)
    set_tests_properties(test-backend-ops-cuda-gdn PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_DISABLE_FUSION=unset:")
    llama_test(test-backend-ops NAME test-backend-ops-cuda-rms-silu
               ARGS test -b CUDA0 -o MUL,ADD -p "^rms_silu_projection,")
    set_tests_properties(test-backend-ops-cuda-rms-silu PROPERTIES ENVIRONMENT_MODIFICATION
        "GGML_CUDA_DISABLE_FUSION=unset:")
endif()

# the K-quant MUL_MAT cases with the Metal Q4_K/Q6_K tensor GEMM explicitly enabled (env read once per process).
# The kq_exact/kq_paths cases read the path's encode counter and fail when the device has the tensor API but the
# path did not run (a failed self-test included). Without the tensor API they repeat the default route.
if (GGML_METAL)
    llama_test(test-backend-ops NAME test-backend-ops-metal-q4kt
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q[46]_K")
    set_tests_properties(test-backend-ops-metal-q4kt PROPERTIES ENVIRONMENT GGML_METAL_Q4K_TENSOR=1)
    # the same for the Q8_0 variant (GGML_METAL_Q8_0_TENSOR)
    llama_test(test-backend-ops NAME test-backend-ops-metal-q8t
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q8_0")
    set_tests_properties(test-backend-ops-metal-q8t PROPERTIES ENVIRONMENT GGML_METAL_Q8_0_TENSOR=1)
    # the tensor GEMM is on by default; keep kernel_mul_mm covered for these types on tensor-API devices
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-off
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-off PROPERTIES ENVIRONMENT "GGML_METAL_Q4K_TENSOR=0;GGML_METAL_Q8_0_TENSOR=0")
    # the tensor GEMM's bitwise mode (every row the half operand cannot hold exactly takes the f32 operand)
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-exact
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-exact PROPERTIES ENVIRONMENT GGML_METAL_Q4KT_EXACT=1)
    # ops of 17..63 tokens take the tensor GEMM by default; keep kernel_mul_mm covered for them on tensor-API devices
    llama_test(test-backend-ops NAME test-backend-ops-metal-kq-min64
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q(4_K|6_K|8_0)")
    set_tests_properties(test-backend-ops-metal-kq-min64 PROPERTIES ENVIRONMENT GGML_METAL_Q4KT_MIN_NE11=64)
    # the int8 Q8_0 GEMM and its fused FFN are opt-in (GGML_METAL_Q8_0_INT8); on a GPU without the tensor API the
    # cases that require them report "not supported"
    llama_test(test-backend-ops NAME test-backend-ops-metal-q8i
               ARGS test -b MTL0 -o MUL_MAT -p "type_a=q8_0|q8_ffn")
    set_tests_properties(test-backend-ops-metal-q8i PROPERTIES ENVIRONMENT GGML_METAL_Q8_0_INT8=1)
    # prefill flash attention runs on the tensor API by default; keep the simdgroup kernel covered for f16 K/V
    # (GGML_METAL_TENSOR_DISABLE turns every tensor-API kernel off, there is no switch for flash attention alone)
    llama_test(test-backend-ops NAME test-backend-ops-metal-fa-off
               ARGS test -b MTL0 -o FLASH_ATTN_EXT -p "type_K=f16")
    set_tests_properties(test-backend-ops-metal-fa-off PROPERTIES ENVIRONMENT GGML_METAL_TENSOR_DISABLE=1)
endif()

# the tensor API kernels come from a separate metallib - check they produce correct results
# ref: https://github.com/ggml-org/llama.cpp/issues/27473
if (GGML_METAL AND NOT GGML_METAL_EMBED_LIBRARY)
    llama_test(test-backend-ops NAME test-backend-ops-metallib-tensor
               ARGS test -b MTL0 -o MUL_MAT,FLASH_ATTN_EXT -p "type_a=q6_K|type_K=f16")
    # the tensor GEMM's lazily compiled sources (METALLIB_KERNEL_SOURCES_LAZY) are not next to the build tree's binaries
    set_tests_properties(test-backend-ops-metallib-tensor PROPERTIES ENVIRONMENT
        "GGML_METAL_TENSOR_ENABLE=1;GGML_METAL_PATH_RESOURCES=${CMAKE_SOURCE_DIR}/ggml/src/ggml-metal")
endif()
