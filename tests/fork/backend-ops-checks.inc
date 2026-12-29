// Runs around the backend comparison of a case (test_case::eval) and checks the paths that the case requires
// (backend-ops-hooks.inc): their run counters are read before the comparison and compared after it.
struct fork_path_checks {
    test_case &    tc;
    ggml_backend_t backend1;
    printer *      output_printer;

    fork_path_checks(test_case & tc, ggml_backend_t backend1, printer * output_printer)
        : tc(tc), backend1(backend1), output_printer(output_printer) {}

    int prefer_fp32_acc_prev = -2;

    ~fork_path_checks() {
        if (prefer_fp32_acc_prev >= -1) {
            cuda_prefer_fp32_acc_set(backend1, prefer_fp32_acc_prev);
        }
    }

    std::vector<std::string> required_soa_paths;
    std::vector<int64_t>     soa_before;
    std::vector<std::string> required_q4k_paths;
    std::vector<int64_t>     q4k_before;
    std::vector<std::pair<std::string, int64_t>> exact_q4k_runs;
    std::vector<int64_t>     q4k_runs_before;

    static constexpr const char * kq_route_names[] = { "mmq", "kqf16", "dequant" };
    const char * kq_route            = nullptr;
    int64_t      kq_route_before[3]  = {};
    bool         kq_route_kqf16_only = false;

    std::pair<const char *, int64_t> fusion_runs  = { nullptr, 0 };
    int64_t                          fusion_before = -1;
    std::pair<const char *, int64_t> mfusion_runs = { nullptr, 0 };
    int64_t                          mfusion_before = -1;

    std::vector<std::string>   required_q8i_paths;
    std::vector<int64_t>       q8i_before;
    std::pair<ggml_type, bool> tensor_gemm        = { GGML_TYPE_COUNT, false };
    int64_t                    tensor_gemm_before = -1;

    // OK when the case can run; otherwise the result is already printed
    test_status_t before() {
        const int pref_ov = tc.cuda_prefer_fp32_acc_override();
        if (pref_ov >= 0) {
            prefer_fp32_acc_prev = cuda_prefer_fp32_acc_set(backend1, pref_ov);
        }
        if (const char * reason = tc.unsupported_reason(backend1)) {
            test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false, reason);
            print_test_result_locked(output_printer, result);
            tc.device_gated = true;
            return test_status_t::NOT_SUPPORTED;
        }
        required_soa_paths = tc.soa_paths(backend1);
        for (const std::string & path : required_soa_paths) {
            const int64_t count = soa_path_counter(backend1, path.c_str());
            if (count < 0 && soa_path_counter(backend1, "repack") < 0 &&
                    cuda_default_on_expected(backend1, "GGML_CUDA_Q8_0_SOA", "q8soa_build")) {
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false,
                                   "Q8_0 SoA path disabled although it is the default on this device");
                print_test_result_locked(output_printer, result);
                return test_status_t::FAIL;
            }
            if (count < 0) {
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false,
                                   "Q8_0 SoA path disabled (needs one CUDA sm_120 or GB10 device and GGML_CUDA_Q8_0_SOA not 0) or shape not taken here");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            soa_before.push_back(count);
        }
        required_q4k_paths = tc.q4k_paths(backend1);
        for (const std::string & path : required_q4k_paths) {
            const int64_t count = q4k_path_counter(backend1, path.c_str());
            if (count < 0) {
                // supported = required: a required path that is off prints and counts as FAIL, not "not supported"
                const bool required = q4k_required(backend1);
                if (required) {
                    printf("[int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED] ");
                }
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", required, false,
                                   required ? "int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED"
                                            : "int8 Q4_K GEMM disabled (needs CUDA GB10 or sm_120 without GGML_CUDA_Q4K_SOA=0)");
                print_test_result_locked(output_printer, result);
                return required ? test_status_t::FAIL : test_status_t::NOT_SUPPORTED;
            }
            q4k_before.push_back(count);
        }
        exact_q4k_runs = tc.q4k_runs(backend1);
        for (const auto & run : exact_q4k_runs) {
            const int64_t count = q4k_path_counter(backend1, run.first.c_str());
            if (count < 0 && q4k_required(backend1)) {
                printf("[int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED] ");
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", true, false,
                                   "int8 Q4_K GEMM disabled on GB10/sm_120 under GGML_TEST_Q4K_REQUIRED");
                print_test_result_locked(output_printer, result);
                return test_status_t::FAIL;
            }
            q4k_runs_before.push_back(count);
        }
        kq_route = tc.cuda_kq_route(backend1);
        // sm_120 checks only the fused kernel's counter: ops it declines leave for dequant + cuBLAS or MMQ
        if (kq_route != nullptr) {
            const bool is_sm120 = cuda_kq_route_counter(backend1, "sm120") == 1;
            kq_route_kqf16_only = is_sm120 && cuda_kq_route_counter(backend1, "prefer_fp32_acc") == 1;
            if (cuda_kq_route_counter(backend1, "gb10") != 1 && !is_sm120) {
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false,
                                   "K-quant route check: needs CUDA on GB10 or sm_120");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            if (cuda_kq_route_counter(backend1, "kqf16_on") != 1) {
                if (cuda_default_on_expected(backend1, "GGML_CUDA_Q4K_F16_FUSED", "kqf16_build")) {
                    test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false,
                                       "fused Q4_K/Q6_K GEMM disabled although it is the default on this device");
                    print_test_result_locked(output_printer, result);
                    return test_status_t::FAIL;
                }
                kq_route = "mmq";
            }
            for (int r = 0; r < 3; ++r) {
                kq_route_before[r] = cuda_kq_route_counter(backend1, kq_route_names[r]);
            }
        }
        fusion_runs = tc.cuda_fusion_runs();
        if (fusion_runs.first != nullptr && getenv("GGML_CUDA_DISABLE_FUSION") == nullptr) {
            fusion_before = cuda_fusion_counter(backend1, fusion_runs.first);
        }
        mfusion_runs = tc.metal_fusion_runs(backend1);
        mfusion_before = mfusion_runs.first && mfusion_runs.second >= 0 ?
            metal_fusion_counter(backend1, mfusion_runs.first) : -1;
        required_q8i_paths = tc.metal_q8i_paths();
        for (const std::string & path : required_q8i_paths) {
            const int64_t count = metal_q8i_counter(backend1, path.c_str());
            if (count < 0) {
                test_result result(ggml_backend_name(backend1), tc.current_op_name, tc.vars(), "test", false, false,
                                   "Metal int8 path '" + path + "' disabled: needs GGML_METAL_Q8_0_INT8 on a tensor-API device");
                print_test_result_locked(output_printer, result);
                return test_status_t::NOT_SUPPORTED;
            }
            q8i_before.push_back(count);
        }
        tensor_gemm = tc.metal_tensor_gemm();
        if (tensor_gemm.first != GGML_TYPE_COUNT &&
                (tensor_gemm.first != GGML_TYPE_Q8_0 || metal_q8i_counter(backend1, "gemm") < 0)) {
            tensor_gemm_before = metal_q4kt_counter(backend1, tensor_gemm.first);
        }

        return test_status_t::OK;
    }

    // true when every required path ran and no forbidden one did
    bool after() const {
        bool ok = true;
        for (size_t i = 0; i < required_soa_paths.size(); ++i) {
            if (soa_path_counter(backend1, required_soa_paths[i].c_str()) <= soa_before[i]) {
                printf("[Q8_0 SoA path '%s' did not run] ", required_soa_paths[i].c_str());
                ok = false;
            }
        }
        for (size_t i = 0; i < required_q4k_paths.size(); ++i) {
            if (q4k_path_counter(backend1, required_q4k_paths[i].c_str()) <= q4k_before[i]) {
                printf("[int8 Q4_K path '%s' did not run] ", required_q4k_paths[i].c_str());
                ok = false;
            }
        }
        for (size_t i = 0; i < exact_q4k_runs.size(); ++i) {
            if (q4k_runs_before[i] < 0) {
                continue;
            }
            const int64_t runs = q4k_path_counter(backend1, exact_q4k_runs[i].first.c_str()) - q4k_runs_before[i];
            if (runs != exact_q4k_runs[i].second) {
                printf("[int8 Q4_K path '%s' ran %lld times, expected %lld] ", exact_q4k_runs[i].first.c_str(),
                       (long long) runs, (long long) exact_q4k_runs[i].second);
                ok = false;
            }
        }
        for (size_t i = 0; i < required_q8i_paths.size(); ++i) {
            if (metal_q8i_counter(backend1, required_q8i_paths[i].c_str()) <= q8i_before[i]) {
                printf("[Metal int8 path '%s' did not run] ", required_q8i_paths[i].c_str());
                ok = false;
            }
        }
        if (kq_route != nullptr) {
            for (int r = 0; r < 3; ++r) {
                if (kq_route_kqf16_only && strcmp(kq_route_names[r], "kqf16") != 0) {
                    continue;
                }
                const bool ran = cuda_kq_route_counter(backend1, kq_route_names[r]) > kq_route_before[r];
                if (ran != (strcmp(kq_route, kq_route_names[r]) == 0)) {
                    printf("[K-quant route '%s' %s] ", kq_route_names[r], ran ? "ran" : "did not run");
                    ok = false;
                }
            }
        }
        if (mfusion_before >= 0) {
            const int64_t runs = metal_fusion_counter(backend1, mfusion_runs.first) - mfusion_before;
            if (runs != mfusion_runs.second) {
                printf("[Metal fusion '%s' ran %lld times, expected %lld] ", mfusion_runs.first, (long long) runs,
                       (long long) mfusion_runs.second);
                ok = false;
            }
        }
        if (fusion_before >= 0) {
            const int64_t runs = cuda_fusion_counter(backend1, fusion_runs.first) - fusion_before;
            if (runs != fusion_runs.second) {
                printf("[CUDA fusion '%s' ran %lld times, expected %lld] ", fusion_runs.first, (long long) runs,
                       (long long) fusion_runs.second);
                ok = false;
            }
        }
        if (tensor_gemm_before >= 0 &&
                (metal_q4kt_counter(backend1, tensor_gemm.first) > tensor_gemm_before) != tensor_gemm.second) {
            printf("[Metal %s tensor GEMM %s] ", ggml_type_name(tensor_gemm.first),
                   tensor_gemm.second ? "did not run" : "ran where master does not take kernel_mul_mm");
            ok = false;
        }

        return ok;
    }
};
