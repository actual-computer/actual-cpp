# CPU end-to-end draft -> verify -> accept loop for the DFlash1 / DSpark block
# drafters on tiny synthetic models (greedy losslessness vs plain decoding,
# both DSpark anchor formats, backend sampling on and off)
llama_build_and_test(test-dflash-e2e.cpp)
llama_build_and_test(test-actual-reasoning-effort-clamp.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-occupancy.cpp)
llama_build_and_test(test-common-state-alloc.cpp)
add_executable(test-server-task test-server-task.cpp)
target_include_directories(test-server-task PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(test-server-task PRIVATE server-context cpp-httplib)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-server-task RUNTIME)
endif()
llama_test(test-server-task)

add_executable(test-server-prefill-budget test-server-prefill-budget.cpp)
target_include_directories(test-server-prefill-budget PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_test(test-server-prefill-budget)

add_executable(test-server-spec-policy test-server-spec-policy.cpp)
target_include_directories(test-server-spec-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_test(test-server-spec-policy)

add_executable(test-server-mem-guard test-server-mem-guard.cpp)
target_include_directories(test-server-mem-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR})
target_link_libraries(test-server-mem-guard PRIVATE ggml)
llama_test(test-server-mem-guard)
