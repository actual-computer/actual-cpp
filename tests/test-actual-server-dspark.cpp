// Actual fork: model-backed parity test for --dspark-draft through the real
// actual-server HTTP surface: the server is spawned as the Actual client spawns
// it, capabilities are read from /props, and greedy outputs must match the
// no-drafter baseline.
//
// usage: test-actual-server-dspark ACTUAL_SERVER TARGET_GGUF DSPARK_GGUF

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::ordered_json;

static const std::string request_body =
    "{\"messages\":[{\"role\":\"user\",\"content\":\"Name the four seasons in one sentence.\"}],"
    "\"max_tokens\":48,\"seed\":1234,\"temperature\":0.0,\"top_k\":1,\"stream\":false}";

static const std::string stream_request_body =
    "{\"messages\":[{\"role\":\"user\",\"content\":\"Name the four seasons in one sentence.\"}],"
    "\"max_tokens\":48,\"seed\":1234,\"temperature\":0.0,\"top_k\":1,\"stream\":true}";

struct server_process {
    std::string url;
    pid_t pid = -1;

    ~server_process() {
        stop();
    }

    void stop() {
        if (pid > 0) {
            kill(pid, SIGTERM);
            int status = 0;
            waitpid(pid, &status, 0);
            pid = -1;
        }
    }
};

static bool wait_healthy(const std::string & url, int timeout_s) {
    const auto begin = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - begin < std::chrono::seconds(timeout_s)) {
        httplib::Client client(url);
        client.set_connection_timeout(2, 0);
        client.set_read_timeout(2, 0);
        const auto res = client.Get("/health");
        if (res && res->status == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
}

static bool spawn(server_process & server, const std::vector<std::string> & args) {
    int port = 18000 + (getpid() % 20000);
    server.url = "127.0.0.1:" + std::to_string(port);

    // pick a free port first
    // (bind a listener, close it, and hope the race window stays small)
    {
        int sock = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        bind(sock, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
        socklen_t len = sizeof(addr);
        getsockname(sock, reinterpret_cast<sockaddr *>(&addr), &len);
        port = ntohs(addr.sin_port);
        close(sock);
        server.url = "127.0.0.1:" + std::to_string(port);
    }

    std::vector<char *> argv;
    argv.push_back(const_cast<char *>(args[0].c_str()));
    argv.push_back(const_cast<char *>("--host"));
    argv.push_back(const_cast<char *>("127.0.0.1"));
    argv.push_back(const_cast<char *>("--port"));
    argv.push_back(const_cast<char *>(std::to_string(port).c_str()));
    for (size_t i = 1; i < args.size(); ++i) {
        argv.push_back(const_cast<char *>(args[i].c_str()));
    }
    argv.push_back(nullptr);

    server.pid = fork();
    if (server.pid < 0) {
        return false;
    }
    if (server.pid == 0) {
        execv(argv[0], argv.data());
        std::fprintf(stderr, "execv failed: %s\n", strerror(errno));
        _exit(127);
    }
    return wait_healthy(server.url, 600);
}

static bool get_json(const std::string & url, const char * path, int & status, json & out) {
    httplib::Client client(url);
    client.set_read_timeout(300, 0);
    const auto res = client.Get(path);
    if (!res) {
        return false;
    }
    status = res->status;
    out = json::parse(res->body, nullptr, false);
    return !out.is_discarded();
}

static bool post_json(const std::string & url, const char * path, const std::string & body, int & status, json & out) {
    httplib::Client client(url);
    client.set_read_timeout(300, 0);
    const auto res = client.Post(path, body, "application/json");
    if (!res) {
        return false;
    }
    status = res->status;
    out = json::parse(res->body, nullptr, false);
    return !out.is_discarded();
}

// Compare raw IDs before chat formatting can hide a divergent reasoning prefix.
static bool generate_tokens(const std::string & url, const std::string & prompt, size_t count,
                            bool require_draft, std::vector<int> & tokens) {
    const json request = {
        {"prompt", prompt},
        {"n_predict", count}, {"temperature", 0.0}, {"seed", 1234},
        {"return_tokens", true}, {"cache_prompt", false}, {"ignore_eos", true},
    };
    int status = 0;
    json response;
    if (!post_json(url, "/completion", request.dump(), status, response) || status != 200 ||
            response.value("truncated", false) || !response["tokens"].is_array() || response["tokens"].size() != count) {
        std::fprintf(stderr, "expected %zu generated token IDs (status %d)\n", count, status);
        return false;
    }
    const int drafted = response.at("timings").value("draft_n", 0);
    std::fprintf(stderr, "greedy: %zu tokens, %d drafted\n", count, drafted);
    if ((drafted > 0) != require_draft) {
        std::fprintf(stderr, "unexpected draft activity\n");
        return false;
    }
    tokens = response.at("tokens").get<std::vector<int>>();
    return true;
}

static bool generate(const std::string & url, json & choice) {
    int status = 0;
    json response;
    if (!post_json(url, "/v1/chat/completions", request_body, status, response) || status != 200 ||
            !response.contains("choices") || !response["choices"].is_array() || response["choices"].empty()) {
        std::fprintf(stderr, "invalid completion (status %d): %s\n", status,
                     response.is_discarded() ? "<unparseable>" : response.dump().c_str());
        return false;
    }
    choice = response["choices"][0];
    return true;
}

static bool generate_stream(const std::string & url) {
    httplib::Client client(url);
    client.set_read_timeout(300, 0);

    size_t events = 0;
    bool valid = true;
    const auto res = client.Post("/v1/chat/completions", stream_request_body.size(),
        [&](size_t /*offset*/, size_t /*length*/, httplib::DataSink & sink) {
            sink.write(stream_request_body.data(), stream_request_body.size());
            return true;
        },
        "application/json",
        [&](const char * data, size_t len) {
            const std::string chunk(data, len);
            size_t cursor = 0;
            while (cursor < chunk.size()) {
                const auto end = chunk.find("\n\n", cursor);
                const std::string block = chunk.substr(cursor, end == std::string::npos ? std::string::npos : end - cursor);
                cursor = end == std::string::npos ? chunk.size() : end + 2;
                if (block.rfind("data: ", 0) == 0) {
                    const std::string payload = block.substr(6);
                    if (payload == "[DONE]") {
                        continue;
                    }
                    const json event = json::parse(payload, nullptr, false);
                    valid = valid && !event.is_discarded();
                    ++events;
                }
            }
            return true;
        });
    if (!res || res->status != 200 || !valid || events == 0) {
        std::fprintf(stderr, "invalid streaming completion (status %d, %zu events)\n", res ? res->status : 0, events);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s ACTUAL_SERVER TARGET_GGUF DSPARK_GGUF\n", argv[0]);
        return 2;
    }
    const std::string aci_server = argv[1];
    const std::string target = argv[2];
    const std::string draft = argv[3];

    // Exercise both the short prompt and a context with multiple KV reduction tiles.
    std::string records = "The following is a sequence of log entries.\n";
    for (int i = 0; i < 85; ++i) {
        records += "Record " + std::to_string(i) + ": station " + std::to_string(i % 7) +
                   " received " + std::to_string(i * 19 % 101) + " messages.\n";
    }
    records += "Summarize the last ten records as JSON.\n";
    struct parity_case {
        std::string prompt;
        size_t count;
        std::vector<int> baseline;
    };
    parity_case cases[] = {
        {"Write a short story about a lighthouse keeper.", 256, {}},
        {records, 64, {}},
    };

    json baseline_choice;
    json dspark_choice;

    // ---- baseline server --------------------------------------------------
    {
        server_process baseline;
        if (!spawn(baseline, { aci_server, "-m", target, "--spec-auto", "off", "-c", "8192", "-np", "4" })) {
            std::fprintf(stderr, "baseline actual-server did not become healthy\n");
            return 1;
        }

        int status = 0;
        json props;
        if (!get_json(baseline.url, "/props", status, props) || status != 200) {
            std::fprintf(stderr, "baseline /props failed\n");
            return 1;
        }
        const std::string mode = props.at(json::json_pointer("/aci/speculative_mode")).get<std::string>();
        const std::string dspark_status = props.at(json::json_pointer("/aci/dspark_status")).get<std::string>();
        std::fprintf(stderr, "baseline speculative_mode=%s dspark_status=%s\n", mode.c_str(), dspark_status.c_str());
        if (mode != "none") {
            std::fprintf(stderr, "unexpected baseline speculative mode\n");
            return 1;
        }

        for (auto & c : cases) {
            if (!generate_tokens(baseline.url, c.prompt, c.count, false, c.baseline)) {
                return 1;
            }
        }

        std::fprintf(stderr, "running baseline greedy generation\n");
        if (!generate(baseline.url, baseline_choice)) {
            return 1;
        }

        std::fprintf(stderr, "running four parallel baseline generations\n");
        bool baseline_batch_invariant = true;
        {
            std::vector<json> parallel(4);
            std::vector<std::thread> threads;
            for (size_t i = 0; i < parallel.size(); ++i) {
                threads.emplace_back([&, i]() { generate(baseline.url, parallel[i]); });
            }
            for (auto & thread : threads) {
                thread.join();
            }
            for (const json & choice : parallel) {
                baseline_batch_invariant = baseline_batch_invariant && choice == baseline_choice;
            }
        }
        std::fprintf(stderr, "baseline batch-invariant under four-way parallel: %s\n",
                     baseline_batch_invariant ? "yes" : "no");
    }

    // ---- DSpark / DFlash server -------------------------------------------
    server_process dspark;
    if (!spawn(dspark, { aci_server, "-m", target, "--dspark-draft", draft, "-c", "8192", "-np", "4" })) {
        std::fprintf(stderr, "dspark actual-server did not become healthy\n");
        return 1;
    }

    {
        int status = 0;
        json props;
        if (!get_json(dspark.url, "/props", status, props) || status != 200) {
            std::fprintf(stderr, "dspark /props failed\n");
            return 1;
        }
        const std::string mode = props.at(json::json_pointer("/aci/speculative_mode")).get<std::string>();
        const std::string dspark_status = props.at(json::json_pointer("/aci/dspark_status")).get<std::string>();
        std::fprintf(stderr, "dspark speculative_mode=%s dspark_status=%s\n", mode.c_str(), dspark_status.c_str());
        const bool activation_valid = (mode == "dspark" && dspark_status == "enabled") ||
            (mode == "dflash" && dspark_status == "enabled_dflash");
        if (!activation_valid) {
            std::fprintf(stderr, "unexpected DSpark activation state\n");
            return 1;
        }
    }

    for (const auto & c : cases) {
        std::vector<int> tokens;
        if (!generate_tokens(dspark.url, c.prompt, c.count, true, tokens)) {
            return 1;
        }
        for (size_t i = 0; i < c.count; ++i) {
            if (c.baseline[i] != tokens[i]) {
                std::fprintf(stderr, "greedy mismatch for %.32s at token %zu: baseline=%d DSpark=%d\n",
                        c.prompt.c_str(), i + 1, c.baseline[i], tokens[i]);
                return 1;
            }
        }
    }

    std::fprintf(stderr, "running DSpark greedy generation\n");
    if (!generate(dspark.url, dspark_choice)) {
        return 1;
    }
    if (baseline_choice != dspark_choice) {
        std::fprintf(stderr, "greedy output mismatch\nbaseline: %s\nDSpark: %s\n",
                baseline_choice.dump().c_str(), dspark_choice.dump().c_str());
        return 1;
    }

    std::fprintf(stderr, "running DSpark streaming generation\n");
    if (!generate_stream(dspark.url)) {
        return 1;
    }

    std::fprintf(stderr, "running four parallel DSpark generations\n");
    {
        std::vector<json> parallel(4);
        std::vector<int> ok(4, 0);
        std::vector<std::thread> threads;
        for (size_t i = 0; i < parallel.size(); ++i) {
            threads.emplace_back([&, i]() { ok[i] = generate(dspark.url, parallel[i]); });
        }
        for (auto & thread : threads) {
            thread.join();
        }
        for (size_t i = 0; i < parallel.size(); ++i) {
            if (!ok[i] || parallel[i] != baseline_choice) {
                std::fprintf(stderr, "parallel greedy output %zu did not match baseline\n", i);
                return 1;
            }
        }
    }

    dspark.stop();
    std::fprintf(stderr, "DSpark active with greedy parity, streaming, and four-way parallel generation\n");
    return 0;
}
