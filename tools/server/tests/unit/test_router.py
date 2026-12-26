from __future__ import annotations

import threading
import pytest
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def test_router_props():
    global server
    server.models_max = 2
    server.no_models_autoload = True
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["role"] == "router"
    assert res.body["max_instances"] == 2
    assert res.body["models_autoload"] is False
    assert res.body["build_info"].startswith("b")


@pytest.mark.parametrize(
    "model,success",
    [
        ("ggml-org-dev/tinygemma3-GGUF:Q8_0", True),
        ("non-existent/model", False),
    ]
)
def test_router_chat_completion_stream(model: str, success: bool):
    global server
    server.start()
    content = ""
    ex: ServerError | None = None
    try:
        res = server.make_stream_request("POST", "/chat/completions", data={
            "model": model,
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "hello"},
            ],
            "stream": True,
        })
        for data in res:
            if data["choices"]:
                choice = data["choices"][0]
                if choice["finish_reason"] in ["stop", "length"]:
                    assert "content" not in choice["delta"]
                else:
                    assert choice["finish_reason"] is None
                    content += choice["delta"]["content"] or ''
    except ServerError as e:
        ex = e

    if success:
        assert ex is None
        assert len(content) > 0
    else:
        assert ex is not None
        assert content == ""


def _get_model_ids(is_reload: bool) -> set[str]:
    res = server.make_request("GET", "/models" + ("?reload=1" if is_reload else ""))
    assert res.status_code == 200
    return {item["id"] for item in res.body.get("data", [])}


def _get_model_status(model_id: str, headers: dict | None = None) -> str:
    res = server.make_request("GET", "/models", headers=headers)
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id or item.get("model") == model_id:
            return item["status"]["value"]
    raise AssertionError(f"Model {model_id} not found in /models response")


def _wait_for_model_status(model_id: str, desired: set[str], timeout: int = 60, headers: dict | None = None) -> str:
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        last_status = _get_model_status(model_id, headers=headers)
        if last_status in desired:
            return last_status
        time.sleep(1)
    raise AssertionError(
        f"Timed out waiting for {model_id} to reach {desired}, last status: {last_status}"
    )


def _load_model_and_wait(
    model_id: str, timeout: int = 60, headers: dict | None = None
) -> None:
    load_res = server.make_request(
        "POST", "/models/load", data={"model": model_id}, headers=headers
    )
    assert load_res.status_code == 200
    assert isinstance(load_res.body, dict)
    assert load_res.body.get("success") is True
    _wait_for_model_status(model_id, {"loaded"}, timeout=timeout, headers=headers)


def test_router_unload_model():
    global server
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    _load_model_and_wait(model_id)

    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})


def _get_model_entry(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    return next(item for item in res.body["data"] if item["id"] == model_id)


def test_router_models_context_length():
    """context_length is the per-request usable window: with --ctx-size and --parallel on the router CLI it is the per-slot value while unloaded, the slot n_ctx once loaded, and the same value again after unload - never the total ctx size or the trained maximum."""
    global server
    server.n_slots = 2
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    n_ctx_slot = server.n_ctx // server.n_slots

    # not loaded yet: the per-slot value the model will run with, not the total or n_ctx_train
    entry = _get_model_entry(model_id)
    assert entry["status"]["value"] == "unloaded"
    assert entry["context_length"] == n_ctx_slot

    _load_model_and_wait(model_id)

    entry = _get_model_entry(model_id)
    # precondition: this model trains on more context than the router allocates
    assert entry["meta"]["n_ctx_train"] > server.n_ctx
    assert entry["meta"]["n_ctx"] == n_ctx_slot
    assert entry["context_length"] == entry["meta"]["n_ctx"]

    # after unload the value must not flip back to the total ctx size or the trained maximum
    unload_res = server.make_request("POST", "/models/unload", data={"model": model_id})
    assert unload_res.status_code == 200
    assert unload_res.body.get("success") is True
    _wait_for_model_status(model_id, {"unloaded"})
    entry = _get_model_entry(model_id)
    assert entry["context_length"] == n_ctx_slot


def test_router_models_context_length_preset():
    """Per-model preset values resolve context_length: a preset parallel gives the same per-slot value before load, while loaded and after unload, an explicit 0 resolves to the trained maximum, --kv-unified-per-slot caps the slot, and an invalid value leaves the field out instead of wrapping or partially parsing."""
    global server
    # no --ctx-size or --parallel on the router CLI: the router applies its explicit CLI args on top of every model preset, so the per-model preset values only reach the resolver when the router does not set them
    server.n_ctx = 0
    server.n_slots = None

    preset_path = os.path.join(TMP_DIR, "test_ctx_preset.ini")
    with open(preset_path, "w") as f:
        f.write(
            "[model-ctx-preset]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512\n"
            "\n"
            "[model-ctx-zero]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 0\n"
            "\n"
            "[model-ctx-negative]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = -1\n"
            "\n"
            "[model-ctx-junk]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 512junk\n"
            "\n"
            "[model-ctx-per-slot]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "kv-unified-per-slot = 256\n"
            "\n"
            "[model-ctx-parallel]\n"
            "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
            "ctx-size = 1024\n"
            "parallel = 2\n"
        )

    server.models_preset = preset_path
    server.start()

    try:
        entry = _get_model_entry("model-ctx-preset")
        assert entry["context_length"] == 512

        entry = _get_model_entry("model-ctx-per-slot")
        assert entry["context_length"] == 256

        # preset parallel = 2 (the router passes no -np here): the per-slot value before load, while loaded and after unload
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["status"]["value"] == "unloaded"
        assert entry["context_length"] == 512

        _load_model_and_wait("model-ctx-parallel")
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["meta"]["n_ctx"] == 512
        assert entry["context_length"] == entry["meta"]["n_ctx"]
        n_ctx_train = entry["meta"]["n_ctx_train"]

        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-parallel"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-parallel", {"unloaded"})
        entry = _get_model_entry("model-ctx-parallel")
        assert entry["context_length"] == 512

        # an explicit 0 allocates the trained maximum, it does not fall back to another value
        entry = _get_model_entry("model-ctx-zero")
        assert entry["context_length"] == n_ctx_train

        # invalid values are not guessed: no wraparound to 4294967295, no silent partial parse
        assert "context_length" not in _get_model_entry("model-ctx-negative")
        assert "context_length" not in _get_model_entry("model-ctx-junk")
    finally:
        os.remove(preset_path)


@pytest.mark.parametrize("source", ["env", "global-section"])
def test_router_models_context_length_preset_precedence(source: str):
    """An explicit preset ctx-size = 0 resolves to the trained maximum even when the router has a non-zero ctx size from an env var or from the global [*] preset section; a model without a preset ctx-size takes that value, which shows the source is in effect."""
    global server
    # no --ctx-size on the router CLI: an explicit router --ctx-size is applied on top of every preset and would hide the preset 0 from the resolver
    server.n_ctx = 0

    preset_path = os.path.join(TMP_DIR, f"test_ctx_precedence_{source}.ini")
    preset = (
        "[model-ctx-control]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "\n"
        "[model-ctx-zero]\n"
        "hf-repo = ggml-org-dev/tinygemma3-GGUF:Q8_0\n"
        "ctx-size = 0\n"
    )
    if source == "global-section":
        preset = "[*]\nctx-size = 2048\n\n" + preset
    with open(preset_path, "w") as f:
        f.write(preset)

    env_key = "LLAMA_ARG_CTX_SIZE"
    env_saved = os.environ.get(env_key)
    try:
        if source == "env":
            # must be set before the router process starts
            os.environ[env_key] = "2048"
        else:
            # keep a ctx size inherited from the outer environment from masking the global section
            os.environ.pop(env_key, None)
        server.models_preset = preset_path
        server.start()

        # control: no preset ctx-size, so it takes the non-zero value from the source under test
        control = _get_model_entry("model-ctx-control")
        assert control["status"]["value"] == "unloaded"
        assert control["context_length"] == 2048

        # the trained maximum must exceed the source value, otherwise the next assertion cannot tell the two outcomes apart
        # (an unloaded preset entry carries no meta, so calibrate it from a loaded instance of the control model)
        _load_model_and_wait("model-ctx-control")
        n_ctx_train = _get_model_entry("model-ctx-control")["meta"]["n_ctx_train"]
        assert n_ctx_train > 2048
        unload_res = server.make_request("POST", "/models/unload", data={"model": "model-ctx-control"})
        assert unload_res.status_code == 200
        _wait_for_model_status("model-ctx-control", {"unloaded"})

        # an explicit 0 resolves to the trained maximum and does not fall back to the non-zero router value
        zero = _get_model_entry("model-ctx-zero")
        assert zero["status"]["value"] == "unloaded"
        assert zero["context_length"] == n_ctx_train
    finally:
        if env_saved is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = env_saved
        os.remove(preset_path)


def test_router_no_models_autoload():
    global server
    server.no_models_autoload = True
    server.start()
    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 400
    assert "error" in res.body

    _load_model_and_wait(model_id)

    success_res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert success_res.status_code == 200
    assert "error" not in success_res.body


def test_router_api_key_required():
    global server
    server.api_key = "sk-router-secret"
    server.start()

    model_id = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    auth_headers = {"Authorization": f"Bearer {server.api_key}"}

    res = server.make_request(
        "POST",
        "/v1/chat/completions",
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert res.status_code == 401
    assert res.body.get("error", {}).get("type") == "authentication_error"

    _load_model_and_wait(model_id, headers=auth_headers)

    authed = server.make_request(
        "POST",
        "/v1/chat/completions",
        headers=auth_headers,
        data={
            "model": model_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        },
    )
    assert authed.status_code == 200
    assert "error" not in authed.body


MODEL_DOWNLOAD_ID = "ggml-org-dev/test-model-router-download:F16"
MODEL_DOWNLOAD_TIMEOUT = 30


def _listen_sse(
    server: ServerProcess, collected: list, stop: threading.Event, ready: threading.Event | None = None
):
    """Collect /models/sse events into `collected` until `stop` is set.

    When `ready` is provided, it is set once the streaming response is open,
    i.e. the server has accepted the connection and registered us as a
    subscriber. Callers that trigger one-shot events (e.g. download_finished)
    must wait on `ready` before acting, otherwise the event can be broadcast
    before this client is subscribed and be lost.
    """
    url = f"http://{server.server_host}:{server.server_port}/models/sse"
    try:
        with requests.get(url, stream=True, timeout=MODEL_DOWNLOAD_TIMEOUT) as resp:
            if ready is not None:
                ready.set()
            for line_bytes in resp.iter_lines():
                if stop.is_set():
                    break
                line = line_bytes.decode("utf-8")
                if line.startswith("data: "):
                    collected.append(json.loads(line[6:]))
    except Exception:
        pass


def _wait_for_sse_event(collected: list, event_type: str, model: str, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(e.get("event") == event_type and e.get("model") == model for e in collected):
            return True
        time.sleep(0.5)
    return False


def test_router_download_model():
    """Case 1: download a model, verify SSE events and GET /models."""
    global server
    server.start()

    # Ensure the model is not present before we start
    server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")

    sse_events: list = []
    stop = threading.Event()
    sse_ready = threading.Event()
    sse_thread = threading.Thread(
        target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
    )
    sse_thread.start()

    # wait for the SSE client to be subscribed before triggering the download,
    # otherwise the one-shot download_finished event can be broadcast before
    # this client is registered and be lost
    assert sse_ready.wait(10), "SSE client failed to connect"

    # Trigger the download
    res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
    assert res.status_code == 200
    assert res.body.get("success") is True

    # Wait for download_finished SSE event
    finished = _wait_for_sse_event(
        sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
    )
    stop.set()

    assert finished, "Never received download_finished SSE event"
    assert any(
        e.get("event") == "download_progress" and e.get("model") == MODEL_DOWNLOAD_ID
        for e in sse_events
    ), "No download_progress events received"

    # Model should now appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID in ids, f"{MODEL_DOWNLOAD_ID} not found in /models after download"


def test_router_delete_model():
    """Case 2: delete the downloaded model, verify it disappears from GET /models."""
    global server
    server.start()

    # Ensure the model exists (download it if needed)
    if MODEL_DOWNLOAD_ID not in _get_model_ids(is_reload=False):
        sse_events: list = []
        stop = threading.Event()
        sse_ready = threading.Event()
        threading.Thread(
            target=_listen_sse, args=(server, sse_events, stop, sse_ready), daemon=True
        ).start()
        # subscribe before triggering the download so the one-shot
        # download_finished event is not lost (see test_router_download_model)
        assert sse_ready.wait(10), "SSE client failed to connect"
        res = server.make_request("POST", "/models", data={"model": MODEL_DOWNLOAD_ID})
        assert res.status_code == 200
        finished = _wait_for_sse_event(
            sse_events, "download_finished", MODEL_DOWNLOAD_ID, MODEL_DOWNLOAD_TIMEOUT
        )
        stop.set()
        assert finished, "Model did not finish downloading before delete test"

    # Delete the model
    del_res = server.make_request("DELETE", f"/models?model={MODEL_DOWNLOAD_ID}")
    assert del_res.status_code == 200
    assert del_res.body.get("success") is True

    # Model should no longer appear in GET /models
    ids = _get_model_ids(is_reload=False)
    assert MODEL_DOWNLOAD_ID not in ids, f"{MODEL_DOWNLOAD_ID} still present after deletion"
