// SPDX-License-Identifier: MIT
#pragma once

#include "chat_prompt.h"
#include "httplib.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "nlohmann/json.hpp"
#include "session.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

extern "C" bool qwen_native_faulted();

namespace qwen_api {

using Json = nlohmann::json;

inline int current_process_id() noexcept {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

inline std::string safe_json_dump(const Json & value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// Return the longest prefix ending on a complete UTF-8 codepoint boundary so
// streamed SSE deltas never split a multi-byte sequence across JSON chunks.
inline std::size_t valid_utf8_prefix_len(const std::string & text) noexcept {
    const std::size_t n = text.size();
    if (n == 0) return 0;
    const std::size_t scan_from = n > 3 ? (n - 3) : 0;
    for (std::size_t idx = n; idx > scan_from; --idx) {
        const unsigned char b = static_cast<unsigned char>(text[idx - 1]);
        if ((b & 0xC0u) == 0x80u) continue;
        const std::size_t k = idx - 1;
        const std::size_t rem = n - k;
        std::size_t expected = 1;
        if ((b & 0x80u) == 0x00u) expected = 1;
        else if ((b & 0xE0u) == 0xC0u) expected = 2;
        else if ((b & 0xF0u) == 0xE0u) expected = 3;
        else if ((b & 0xF8u) == 0xF0u) expected = 4;
        else return n;
        return rem < expected ? k : n;
    }
    return n;
}

struct ApiRequest {
    std::string id;
    bool is_chat = true;
    std::string model;
    std::string rendered_prompt;
    std::string rendered_prefix;
    std::uint32_t max_tokens = 128;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stop;
    std::int64_t created = 0;
};

struct ApiJob {
    ApiRequest req;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> disconnected{false};
    bool done = false;
    bool ok = false;
    int http_status = 200;
    std::string error_message;
    std::string error_type = "server_error";
    std::string error_code;
    std::string output_text;
    std::string finish_reason = "stop";
    qwen_app::Metrics metrics;
    std::deque<std::string> sse_chunks;
};

using ExecuteFn = std::function<void(
    const std::shared_ptr<ApiJob> & job,
    const std::function<void(const std::string &)> & on_piece)>;

inline void add_cors(httplib::Response & res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Cache-Control", "no-store");
}

inline void send_openai_error(httplib::Response & res, int status, const std::string & message,
                              const std::string & type = "invalid_request_error",
                              const std::string & code = "") {
    add_cors(res);
    res.status = status;
    Json err = {{"message", message}, {"type", type}, {"param", nullptr},
                {"code", code.empty() ? Json(nullptr) : Json(code)}};
    res.set_content(safe_json_dump(Json({{"error", err}})), "application/json; charset=utf-8");
}

inline void serve_static_web_asset(httplib::Response & res, const char * asset_name, const char * content_type) {
    static constexpr const char * kWebRoots[] = {
        "/app0/qwen4-runtime/web/",
        "/app0/qwen-runtime/web/"
    };
    constexpr std::size_t kMaxAssetBytes = 256u << 10;
    for (const char * root : kWebRoots) {
        std::ifstream f(std::string(root) + asset_name, std::ios::binary);
        if (!f) continue;
        std::string body(kMaxAssetBytes + 1u, '\0');
        f.read(&body[0], static_cast<std::streamsize>(body.size()));
        const auto got = static_cast<std::size_t>(f.gcount());
        if (got > kMaxAssetBytes) {
            send_openai_error(res, 500, "Web UI asset exceeds bounded limit", "server_error", "asset_too_large");
            return;
        }
        body.resize(got);
        add_cors(res);
        res.status = 200;
        res.set_content(body, content_type);
        return;
    }
    send_openai_error(res, 404, std::string("Web UI asset not found: ") + asset_name, "not_found_error", "not_found");
}

inline Json normalize_messages(const Json & raw) {
    if (!raw.is_array() || raw.empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }
    Json out = Json::array();
    for (const auto & item : raw) {
        if (!item.is_object() || !item.contains("role") || !item["role"].is_string()) {
            throw std::invalid_argument("Each message must have a string role");
        }
        std::string role = item["role"].get<std::string>();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("Unsupported message role: " + role);
        }
        std::string content;
        if (item.contains("content")) {
            const auto & c = item["content"];
            if (c.is_string()) {
                content = c.get<std::string>();
            } else if (c.is_null()) {
                content = "";
            } else if (c.is_array()) {
                for (const auto & part : c) {
                    if (part.is_object() && part.value("type", "") == "text" &&
                        part.contains("text") && part["text"].is_string()) {
                        if (!content.empty()) content += "\n";
                        content += part["text"].get<std::string>();
                    }
                }
            } else {
                throw std::invalid_argument("Message content must be a string, null, or array of text parts");
            }
        }
        Json msg_obj = {{"role", role}, {"content", content}};
        if (role == "tool") {
            if (item.contains("tool_call_id") && item["tool_call_id"].is_string()) {
                msg_obj["tool_call_id"] = item["tool_call_id"];
            }
            if (item.contains("name") && item["name"].is_string()) {
                msg_obj["name"] = item["name"];
            }
        } else if (role == "assistant" && item.contains("tool_calls") && item["tool_calls"].is_array()) {
            Json norm_tcs = Json::array();
            for (auto tc : item["tool_calls"]) {
                if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                    auto & fn = tc["function"];
                    if (fn.contains("arguments") && fn["arguments"].is_string()) {
                        try {
                            auto parsed_args = Json::parse(fn["arguments"].get<std::string>());
                            if (parsed_args.is_object()) fn["arguments"] = std::move(parsed_args);
                        } catch (...) {}
                    }
                }
                norm_tcs.push_back(std::move(tc));
            }
            msg_obj["tool_calls"] = std::move(norm_tcs);
        }
        out.push_back(std::move(msg_obj));
    }
    return out;
}

inline std::vector<std::string> parse_stop(const Json & body) {
    std::vector<std::string> stops;
    if (!body.contains("stop") || body["stop"].is_null()) return stops;
    const auto & s = body["stop"];
    if (s.is_string()) {
        const auto v = s.get<std::string>();
        if (!v.empty()) stops.push_back(v);
    } else if (s.is_array()) {
        for (const auto & it : s) {
            if (!it.is_string()) {
                throw std::invalid_argument("stop array elements must be strings");
            }
            const auto v = it.get<std::string>();
            if (!v.empty()) stops.push_back(v);
            if (stops.size() >= 8) break;
        }
    } else {
        throw std::invalid_argument("stop must be a string, array of strings, or null");
    }
    return stops;
}

inline std::uint32_t parse_max_tokens_field(const Json & body, const char * key, std::uint32_t cap) {
    const auto & val = body.at(key);
    if (val.is_boolean() || !val.is_number_integer()) {
        throw std::invalid_argument(std::string(key) + " must be an integer");
    }
    if (val.is_number_unsigned()) {
        const auto u = val.get<std::uint64_t>();
        if (u < 1u) return 1u;
        return u > cap ? cap : static_cast<std::uint32_t>(u);
    }
    const auto s = val.get<std::int64_t>();
    if (s < 1) return 1u;
    return s > static_cast<std::int64_t>(cap) ? cap : static_cast<std::uint32_t>(s);
}

inline std::string make_sse_chunk(const ApiRequest & req, const Json & delta, const Json & finish_reason,
                                  const Json * usage = nullptr) {
    Json chunk = {
        {"id", req.id},
        {"object", req.is_chat ? "chat.completion.chunk" : "text_completion"},
        {"created", req.created},
        {"model", req.model},
    };
    if (delta.is_null() && finish_reason.is_null() && usage != nullptr) {
        chunk["choices"] = Json::array();
    } else if (req.is_chat) {
        chunk["choices"] = Json::array({{
            {"index", 0},
            {"delta", delta},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason}
        }});
    } else {
        std::string text = delta.is_object() ? delta.value("content", "") : "";
        chunk["choices"] = Json::array({{
            {"index", 0},
            {"text", text},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason}
        }});
    }
    if (usage != nullptr) chunk["usage"] = *usage;
    return "data: " + safe_json_dump(chunk) + "\n\n";
}

inline Json make_usage(const qwen_app::Metrics & m) {
    return {
        {"prompt_tokens", m.prompt_tokens},
        {"completion_tokens", m.generated_tokens},
        {"total_tokens", m.prompt_tokens + m.generated_tokens}
    };
}

inline Json make_timings(const qwen_app::Metrics & m) {
    return {
        {"tokenize_ms", m.tokenize_ms},
        {"prefill_ms", m.prefill_ms},
        {"ttft_ms", m.ttft_ms ? Json(*m.ttft_ms) : Json(nullptr)},
        {"decode_ms", m.decode_ms},
        {"decode_tokens_per_second", m.decode_tokens_per_second ? Json(*m.decode_tokens_per_second) : Json(nullptr)},
        {"total_ms", m.total_ms}
    };
}

inline void serve_openai_api(
    const std::string & bind_address,
    int port,
    const std::string & model_id,
    const std::string & chat_template,
    std::uint32_t n_ctx,
    const ExecuteFn & execute,
    const std::function<void(const Json &)> & on_ready,
    const std::function<void(const char *)> & on_stage,
    const std::function<Json()> & status_extra,
    const std::function<bool()> & is_faulted = {},
    std::atomic<bool> * stop_requested = nullptr,
    const std::function<void()> & on_idle = {}) {

    const auto check_faulted = [&]() -> bool {
        return is_faulted ? is_faulted() : false;
    };

    jinja::lexer lexer;
    const auto chat_program = jinja::parse_from_tokens(lexer.tokenize(chat_template));

    httplib::Server server;
    server.new_task_queue = [] { return new httplib::ThreadPool(4, 4, 16); };
    server.set_payload_max_length(8u << 20);
    server.set_read_timeout(120);
    server.set_write_timeout(900);

    std::mutex q_mutex;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<ApiJob>> queue;
    std::shared_ptr<ApiJob> active_job;
    std::chrono::steady_clock::time_point active_started_steady{};
    Json last_request_snapshot = Json::object();
    bool shutting_down = false;
    std::atomic<std::uint64_t> req_seq{0};
    std::atomic<std::uint64_t> completed_requests{0};
    std::atomic<std::uint64_t> failed_requests{0};
    const auto started_steady = std::chrono::steady_clock::now();
    const std::int64_t model_created = static_cast<std::int64_t>(std::time(nullptr));

    auto make_model_obj = [&]() -> Json {
        return {
            {"id", model_id},
            {"object", "model"},
            {"created", model_created},
            {"owned_by", "ps5-qwen"},
            {"max_model_len", n_ctx}
        };
    };

    server.Options(".*", [](const auto &, httplib::Response & res) {
        add_cors(res);
        res.status = 204;
    });

    server.Get("/", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "index.html", "text/html; charset=utf-8");
    });
    server.Get("/index.html", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "index.html", "text/html; charset=utf-8");
    });
    server.Get("/app.js", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "app.js", "application/javascript; charset=utf-8");
    });
    server.Get("/style.css", [](const auto &, httplib::Response & res) {
        serve_static_web_asset(res, "style.css", "text/css; charset=utf-8");
    });

    server.Get("/health", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool busy = false;
        std::size_t queued = 0;
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            busy = bool(active_job);
            queued = queue.size();
        }
        const bool faulted = check_faulted();
        const auto uptime_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started_steady).count();
        Json payload = {
            {"status", faulted ? "error" : "ok"},
            {"ready", !faulted},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"busy", busy},
            {"queued", queued},
            {"requests_completed", completed_requests.load()},
            {"requests_failed", failed_requests.load()},
            {"uptime_s", uptime_s},
            {"pid", current_process_id()}
        };
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get("/api/status", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool busy = false;
        std::size_t queued = 0;
        Json req_snap = Json::object();
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            busy = bool(active_job);
            queued = queue.size();
            req_snap = last_request_snapshot;
            if (busy) {
                req_snap["elapsed_ms"] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - active_started_steady).count();
            }
        }
        const bool faulted = check_faulted();
        const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        Json payload = {
            {"status", faulted ? "failed" : (busy ? "generating" : "idle")},
            {"ready", !faulted},
            {"busy", busy},
            {"queued", queued},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"server_epoch_ms", epoch_ms},
            {"requests_completed", completed_requests.load()},
            {"requests_failed", failed_requests.load()},
            {"pid", current_process_id()},
            {"request", std::move(req_snap)}
        };
        if (status_extra) {
            try { payload["runtime"] = status_extra(); } catch (...) {}
        }
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get("/v1/models", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        Json payload = {{"object", "list"}, {"data", Json::array({make_model_obj()})}};
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    });

    server.Get(R"(/v1/models/(.+))", [&](const httplib::Request & req, httplib::Response & res) {
        if (req.matches.size() <= 1 || req.matches[1].str() != model_id) {
            send_openai_error(res, 404, "The model does not exist", "not_found_error", "model_not_found");
            return;
        }
        add_cors(res);
        res.set_content(safe_json_dump(make_model_obj()), "application/json; charset=utf-8");
    });

    server.Post("/api/cancel", [&](const auto &, httplib::Response & res) {
        add_cors(res);
        bool hit = false;
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            if (active_job) { active_job->cancelled.store(true); hit = true; }
        }
        res.set_content(safe_json_dump(Json({{"cancelled", hit}})), "application/json; charset=utf-8");
    });

    auto handle_generation = [&](const httplib::Request & http_req, httplib::Response & res, bool is_chat) {
        if (check_faulted()) {
            send_openai_error(res, 503, "Inference engine is faulted", "server_error", "engine_faulted");
            return;
        }
        Json body;
        try {
            body = Json::parse(http_req.body);
        } catch (const std::exception & e) {
            send_openai_error(res, 400, std::string("Invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            send_openai_error(res, 400, "Request body must be a JSON object");
            return;
        }

        auto job = std::make_shared<ApiJob>();
        const auto seq = ++req_seq;
        job->req.is_chat = is_chat;
        job->req.id = (is_chat ? "chatcmpl-ps5-" : "cmpl-ps5-") + std::to_string(seq);
        job->req.created = static_cast<std::int64_t>(std::time(nullptr));

        try {
            if (body.contains("model") && !body["model"].is_null()) {
                if (!body["model"].is_string()) {
                    throw std::invalid_argument("model must be a string");
                }
                job->req.model = body["model"].get<std::string>();
            }
            if (job->req.model.empty()) job->req.model = model_id;

            if (body.contains("stream") && !body["stream"].is_null()) {
                if (!body["stream"].is_boolean()) {
                    throw std::invalid_argument("stream must be a boolean");
                }
                job->req.stream = body["stream"].get<bool>();
            }
            if (body.contains("stream_options") && !body["stream_options"].is_null()) {
                if (!body["stream_options"].is_object()) {
                    throw std::invalid_argument("stream_options must be an object");
                }
                const auto & so = body["stream_options"];
                if (so.contains("include_usage") && !so["include_usage"].is_null()) {
                    if (!so["include_usage"].is_boolean()) {
                        throw std::invalid_argument("stream_options.include_usage must be a boolean");
                    }
                    job->req.include_usage = so["include_usage"].get<bool>();
                }
            }
            if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
                job->req.max_tokens = parse_max_tokens_field(body, "max_completion_tokens", n_ctx);
            } else if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
                job->req.max_tokens = parse_max_tokens_field(body, "max_tokens", n_ctx);
            } else {
                job->req.max_tokens = std::min<std::uint32_t>(128u, n_ctx);
            }
            job->req.stop = parse_stop(body);

            if (is_chat) {
                if (!body.contains("messages")) {
                    send_openai_error(res, 400, "Missing required field: messages");
                    return;
                }
                bool enable_thinking = false;
                if (body.contains("enable_thinking") && !body["enable_thinking"].is_null()) {
                    if (!body["enable_thinking"].is_boolean()) {
                        throw std::invalid_argument("enable_thinking must be a boolean");
                    }
                    enable_thinking = body["enable_thinking"].get<bool>();
                }
                if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
                    if (!body["chat_template_kwargs"].is_object()) {
                        throw std::invalid_argument("chat_template_kwargs must be an object");
                    }
                    const auto & kw = body["chat_template_kwargs"];
                    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null()) {
                        if (!kw["enable_thinking"].is_boolean()) {
                            throw std::invalid_argument("chat_template_kwargs.enable_thinking must be a boolean");
                        }
                        enable_thinking = kw["enable_thinking"].get<bool>();
                    }
                }
                const auto msgs = normalize_messages(body.at("messages"));
                job->req.rendered_prompt = qwen_app::render_chat_prompt(chat_template, chat_program, msgs, enable_thinking);
                if (msgs.size() >= 2) {
                    try {
                        Json probe_msgs = msgs;
                        auto & last_m = probe_msgs.back();
                        const std::string last_role = last_m.is_object() ? last_m.value("role", "") : "";
                        if (last_m.is_object() && (last_role == "user" || last_role == "tool")) {
                            const std::string orig_c = last_m.value("content", "");
                            last_m["content"] = (!orig_c.empty() && orig_c[0] == 'A') ? "B" : "A";
                            const std::string cand = qwen_app::render_chat_prompt(chat_template, chat_program, probe_msgs, enable_thinking);
                            std::size_t lcp = 0;
                            const std::size_t max_lcp = std::min(cand.size(), job->req.rendered_prompt.size());
                            while (lcp < max_lcp && cand[lcp] == job->req.rendered_prompt[lcp]) ++lcp;
                            const std::string marker = "<|im_end|>\n";
                            if (lcp >= marker.size()) {
                                const auto last_end = job->req.rendered_prompt.rfind(marker, lcp - marker.size());
                                if (last_end != std::string::npos && last_end + marker.size() <= lcp) {
                                    job->req.rendered_prefix = job->req.rendered_prompt.substr(0, last_end + marker.size());
                                }
                            }
                        }
                    } catch (...) {
                        job->req.rendered_prefix.clear();
                    }
                }
            } else {
                if (!body.contains("prompt")) {
                    send_openai_error(res, 400, "Missing required field: prompt");
                    return;
                }
                const auto & p = body.at("prompt");
                if (p.is_string()) {
                    job->req.rendered_prompt = p.get<std::string>();
                } else if (p.is_array() && !p.empty() && p[0].is_string()) {
                    job->req.rendered_prompt = p[0].get<std::string>();
                } else {
                    send_openai_error(res, 400, "prompt must be a string or non-empty array of strings");
                    return;
                }
            }
        } catch (const std::exception & e) {
            send_openai_error(res, 400, e.what());
            return;
        }

        if (job->req.rendered_prompt.empty()) {
            send_openai_error(res, 400, "Rendered prompt is empty");
            return;
        }

        {
            std::lock_guard<std::mutex> lk(q_mutex);
            if (shutting_down || (stop_requested && stop_requested->load(std::memory_order_relaxed))) {
                send_openai_error(res, 503, "Server is shutting down", "server_error", "server_shutting_down");
                return;
            }
            if (queue.size() >= 8) {
                send_openai_error(res, 429, "Server queue is full; retry shortly", "rate_limit_error", "queue_full");
                return;
            }
            queue.push_back(job);
        }
        q_cv.notify_one();

        if (job->req.stream) {
            add_cors(res);
            res.set_header("Connection", "close");
            res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                [job](std::size_t, httplib::DataSink & sink) {
                    std::unique_lock<std::mutex> lk(job->mutex);
                    job->cv.wait_for(lk, std::chrono::seconds(2), [&] {
                        return job->done || !job->sse_chunks.empty();
                    });
                    if (job->sse_chunks.empty()) {
                        if (job->done) {
                            sink.done();
                            return true;
                        }
                        lk.unlock();
                        if (!sink.write(": keepalive\n\n", 13)) {
                            job->disconnected.store(true);
                            job->cancelled.store(true);
                            return false;
                        }
                        return true;
                    }
                    std::string chunk = std::move(job->sse_chunks.front());
                    job->sse_chunks.pop_front();
                    const bool finish_now = job->done && job->sse_chunks.empty();
                    lk.unlock();
                    if (!sink.write(chunk.data(), chunk.size())) {
                        job->disconnected.store(true);
                        job->cancelled.store(true);
                        return false;
                    }
                    if (finish_now) sink.done();
                    return true;
                },
                [job](bool) {
                    job->disconnected.store(true);
                    job->cancelled.store(true);
                });
            return;
        }

        {
            std::unique_lock<std::mutex> lk(job->mutex);
            job->cv.wait(lk, [&] { return job->done; });
        }

        if (!job->ok) {
            send_openai_error(res, job->http_status, job->error_message, job->error_type, job->error_code);
            return;
        }

        add_cors(res);
        Json payload;
        if (is_chat) {
            payload = {
                {"id", job->req.id},
                {"object", "chat.completion"},
                {"created", job->req.created},
                {"model", job->req.model},
                {"choices", Json::array({{
                    {"index", 0},
                    {"message", {{"role", "assistant"}, {"content", job->output_text}}},
                    {"logprobs", nullptr},
                    {"finish_reason", job->finish_reason}
                }})},
                {"usage", make_usage(job->metrics)},
                {"timings", make_timings(job->metrics)}
            };
        } else {
            payload = {
                {"id", job->req.id},
                {"object", "text_completion"},
                {"created", job->req.created},
                {"model", job->req.model},
                {"choices", Json::array({{
                    {"index", 0},
                    {"text", job->output_text},
                    {"logprobs", nullptr},
                    {"finish_reason", job->finish_reason}
                }})},
                {"usage", make_usage(job->metrics)},
                {"timings", make_timings(job->metrics)}
            };
        }
        res.set_content(safe_json_dump(payload), "application/json; charset=utf-8");
    };

    server.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        handle_generation(req, res, true);
    });
    server.Post("/v1/completions", [&](const httplib::Request & req, httplib::Response & res) {
        handle_generation(req, res, false);
    });

    if (!server.bind_to_port(bind_address, port)) {
        throw std::runtime_error("Failed to bind OpenAI HTTP server to " + bind_address + ":" + std::to_string(port));
    }

    struct HttpThreadGuard {
        httplib::Server & srv;
        std::thread thr;
        explicit HttpThreadGuard(httplib::Server & s) : srv(s), thr([&s] { s.listen_after_bind(); }) {}
        ~HttpThreadGuard() {
            srv.stop();
            if (thr.joinable()) thr.join();
        }
    } http_guard(server);

    if (on_ready) {
        on_ready({
            {"schema", "ps5-qwen-openai-api-ready-v1"},
            {"pid", current_process_id()},
            {"bind_address", bind_address},
            {"port", port},
            {"model", model_id},
            {"n_ctx", n_ctx},
            {"endpoints", {"/", "/health", "/api/status", "/v1/models", "/v1/chat/completions", "/v1/completions", "/api/cancel"}}
        });
    }
    if (on_stage) on_stage("openai_api_http_listening");

    // Single-owner producer loop: all Vulkan/model work stays strictly on this thread.
    for (;;) {
        std::shared_ptr<ApiJob> job;
        bool run_idle = false;
        {
            std::unique_lock<std::mutex> lk(q_mutex);
            q_cv.wait_for(lk, std::chrono::milliseconds(100), [&] {
                return !queue.empty() || (stop_requested && stop_requested->load(std::memory_order_relaxed));
            });
            if (queue.empty()) {
                if (stop_requested && stop_requested->load(std::memory_order_relaxed)) {
                    shutting_down = true;
                    break;
                }
                run_idle = true;
            } else {
                job = std::move(queue.front());
                queue.pop_front();
                active_job = job;
                active_started_steady = std::chrono::steady_clock::now();
                last_request_snapshot = {{"id", job->req.id}, {"state", "Generating"}};
            }
        }
        if (run_idle) {
            if (on_idle) {
                try { on_idle(); } catch (...) {}
            }
            continue;
        }

        auto push_sse = [&](const std::string & s) {
            std::lock_guard<std::mutex> lk(job->mutex);
            job->sse_chunks.push_back(s);
            job->cv.notify_all();
        };

        std::size_t max_stop_len = 0;
        for (const auto & st : job->req.stop) max_stop_len = std::max(max_stop_len, st.size());
        std::string pending;
        std::string utf8_carry;
        bool stop_hit = false;

        if (job->req.stream && job->req.is_chat) {
            push_sse(make_sse_chunk(job->req, Json({{"role", "assistant"}, {"content", ""}}), nullptr));
        }

        auto flush_utf8 = [&](const std::string & raw_bytes, bool final_flush) {
            utf8_carry += raw_bytes;
            if (utf8_carry.empty()) return;
            const std::size_t ready_len = final_flush ? utf8_carry.size() : valid_utf8_prefix_len(utf8_carry);
            if (ready_len == 0) return;
            const std::string ready = utf8_carry.substr(0, ready_len);
            utf8_carry.erase(0, ready_len);
            job->output_text += ready;
            if (job->req.stream) {
                push_sse(make_sse_chunk(job->req, Json({{"content", ready}}), nullptr));
            }
        };

        auto emit_piece = [&](const std::string & piece) {
            if (piece.empty() || stop_hit) return;
            if (max_stop_len == 0) {
                flush_utf8(piece, false);
                return;
            }
            pending += piece;
            std::size_t earliest = std::string::npos;
            for (const auto & st : job->req.stop) {
                const auto pos = pending.find(st);
                if (pos != std::string::npos && pos < earliest) earliest = pos;
            }
            if (earliest != std::string::npos) {
                const std::string emit = pending.substr(0, earliest);
                pending.clear();
                stop_hit = true;
                job->cancelled.store(true);
                flush_utf8(emit, true);
                return;
            }
            const std::size_t keep = max_stop_len > 1 ? max_stop_len - 1 : 0;
            if (pending.size() > keep) {
                const std::string emit = pending.substr(0, pending.size() - keep);
                pending.erase(0, emit.size());
                flush_utf8(emit, false);
            }
        };

        try {
            execute(job, emit_piece);
            if (!stop_hit && !pending.empty()) {
                flush_utf8(pending, true);
                pending.clear();
            } else if (!utf8_carry.empty()) {
                flush_utf8("", true);
            }
            if (stop_hit) job->finish_reason = "stop";
            if (job->ok) {
                ++completed_requests;
                if (job->req.stream) {
                    push_sse(make_sse_chunk(job->req, Json::object(), job->finish_reason));
                    if (job->req.include_usage) {
                        const auto usage = make_usage(job->metrics);
                        push_sse(make_sse_chunk(job->req, nullptr, nullptr, &usage));
                    }
                    push_sse("data: [DONE]\n\n");
                }
            } else {
                ++failed_requests;
                if (job->req.stream) {
                    Json err = {{"error", {{"message", job->error_message}, {"type", job->error_type}}}};
                    push_sse("data: " + safe_json_dump(err) + "\n\n");
                    push_sse("data: [DONE]\n\n");
                }
            }
        } catch (const std::exception & e) {
            ++failed_requests;
            job->ok = false;
            job->http_status = 500;
            job->error_message = e.what();
            job->error_type = "server_error";
            if (job->req.stream) {
                Json err = {{"error", {{"message", job->error_message}, {"type", "server_error"}}}};
                push_sse("data: " + safe_json_dump(err) + "\n\n");
                push_sse("data: [DONE]\n\n");
            }
        }

        {
            std::lock_guard<std::mutex> lk(job->mutex);
            job->done = true;
            job->cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(q_mutex);
            if (job->ok) {
                Json m_snap = make_timings(job->metrics);
                m_snap["prompt_tokens"] = job->metrics.prompt_tokens;
                m_snap["generated_tokens"] = job->metrics.generated_tokens;
                last_request_snapshot = {
                    {"id", job->req.id},
                    {"state", "Idle"},
                    {"elapsed_ms", job->metrics.total_ms},
                    {"metrics", std::move(m_snap)}
                };
            }
            active_job.reset();
        }
    }
}

} // namespace qwen_api
