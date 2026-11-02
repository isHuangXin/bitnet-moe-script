#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static int positive_int(const char * value) {
    size_t used = 0;
    const std::string text(value);
    const int result = std::stoi(text, &used);
    require(used == text.size() && result > 0, "expected a positive integer: " + text);
    return result;
}

static std::string metadata(const llama_model * model, const char * key) {
    char value[128];
    const int n = llama_model_meta_val_str(model, key, value, sizeof(value));
    require(n < int(sizeof(value)), std::string("metadata too long: ") + key);
    return n < 0 ? "" : std::string(value, n);
}

static context_ptr make_context(llama_model * model, int n_tokens, int n_ubatch, int threads) {
    auto p = llama_context_default_params();
    p.n_ctx = (uint32_t(n_tokens) + 255u) / 256u * 256u;
    p.n_batch = n_tokens;
    p.n_ubatch = n_ubatch;
    p.n_seq_max = 1;
    p.n_outputs_max = 1;
    p.n_threads = p.n_threads_batch = threads;
    p.type_k = p.type_v = GGML_TYPE_F16;
    p.offload_kqv = false;
    p.op_offload = false;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    p.swa_full = false;
    p.no_perf = true;
    context_ptr ctx(llama_init_from_model(model, p), llama_free);
    require(bool(ctx), "context creation failed");
    require(llama_get_memory(ctx.get()) != nullptr, "model has no sequence memory");
    return ctx;
}

static void clear(llama_context * ctx) {
    llama_synchronize(ctx);
    // Keep the old tensor bytes so a stale-cache read is not hidden by zeroing.
    llama_memory_clear(llama_get_memory(ctx), false);
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1, "clear left a sequence behind");
}

static std::vector<llama_token> token_pool(const llama_vocab * vocab) {
    const std::string text =
        "The red fox crossed seven quiet fields. A blue boat waited by the river. "
        "Shared keys retain earlier words, while local attention has a finite window. "
        "Numbers 1 4 9 16 25 and different punctuation: alpha, beta; gamma!\n";
    const int need = llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, false, false);
    require(need < 0 && need != std::numeric_limits<int32_t>::min(), "tokenizer sizing failed");
    std::vector<llama_token> pool(-need);
    const int got = llama_tokenize(vocab, text.data(), int(text.size()), pool.data(), int(pool.size()), false, false);
    require(got > 1, "test needs a nontrivial token pool");
    pool.resize(got);
    require(std::any_of(pool.begin(), pool.end(), [&](llama_token t) { return t != pool.front(); }),
            "test needs at least two distinct tokens");
    return pool;
}

static std::vector<float> evaluate(llama_context * ctx, const std::vector<llama_token> & tokens,
                                   int begin, int end, const std::vector<int> & chunks, int n_vocab) {
    require(begin >= 0 && begin < end && end <= int(tokens.size()) && !chunks.empty(), "invalid decode range");
    struct batch_guard {
        llama_batch value;
        ~batch_guard() { llama_batch_free(value); }
    } batch { llama_batch_init(end - begin, 0, 1) };

    size_t step = 0;
    for (int pos = begin; pos < end;) {
        const int count = std::min(chunks[step++ % chunks.size()], end - pos);
        require(count > 0, "empty decode is forbidden");
        batch.value.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            batch.value.token[i] = tokens[pos + i];
            batch.value.pos[i] = pos + i;
            batch.value.n_seq_id[i] = 1;
            batch.value.seq_id[i][0] = 0;
            batch.value.logits[i] = (pos + i == end - 1);
        }
        const int rc = llama_decode(ctx, batch.value);
        require(rc == 0, "llama_decode failed at position " + std::to_string(pos) + ": " + std::to_string(rc));
        pos += count;
    }

    const float * data = llama_get_logits_ith(ctx, -1);
    require(data != nullptr, "decode returned no logits");
    std::vector<float> result(data, data + n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        require(std::isfinite(result[i]), "nonfinite logit at vocabulary index " + std::to_string(i));
    }
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == end - 1, "wrong final sequence position");
    return result;
}

static void compare(const char * name, const std::vector<float> & ref, const std::vector<float> & got) {
    require(ref.size() == got.size() && !ref.empty(), "logit size mismatch");
    double max_abs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double error = std::abs(double(got[i]) - ref[i]);
        max_abs = std::max(max_abs, error);
        require(error <= 1e-4 + 1e-4 * std::abs(double(ref[i])),
                std::string(name) + ": logits differ at " + std::to_string(i) +
                " reference=" + std::to_string(ref[i]) + " actual=" + std::to_string(got[i]));
    }
    const auto greedy_ref = std::max_element(ref.begin(), ref.end()) - ref.begin();
    const auto greedy_got = std::max_element(got.begin(), got.end()) - got.begin();
    require(greedy_ref == greedy_got, std::string(name) + ": greedy token differs");
    std::printf("PASS %s max_abs=%.9g greedy=%lld\n", name, max_abs, static_cast<long long>(greedy_got));
}

static void run_case(llama_model * model, const std::vector<llama_token> & pool, int n_tokens, int threads, int window) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(n_vocab > 1, "invalid vocabulary size");
    std::vector<llama_token> tokens(n_tokens), dirty(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        tokens[i] = pool[(size_t(i) * 17 + i / 7) % pool.size()];
        dirty[i] = pool[(size_t(i) * 13 + 11) % pool.size()];
    }
    require(tokens != dirty, "dirty prompt must differ from reference");
    const int suffix = std::min(23, n_tokens / 3);
    const int prefix = n_tokens - suffix;
    const int micro = std::min(37, std::max(2, n_tokens / 4));
    const std::vector<int> irregular { 1, 7, 53, 19, 113, 5, 67 };
    std::printf("case tokens=%d prefix=%d suffix=%d window=%d micro=%d crosses_window=%s\n",
                n_tokens, prefix, suffix, window, micro, n_tokens > window ? "yes" : "no");

    auto ctx = make_context(model, n_tokens, n_tokens, threads);
    const auto reference = evaluate(ctx.get(), tokens, 0, n_tokens, { n_tokens }, n_vocab);
    clear(ctx.get());
    compare("irregular logical chunks", reference, evaluate(ctx.get(), tokens, 0, n_tokens, irregular, n_vocab));
    ctx.reset();

    ctx = make_context(model, n_tokens, micro, threads);
    compare("single logical batch / micro chunks", reference,
            evaluate(ctx.get(), tokens, 0, n_tokens, { n_tokens }, n_vocab));
    clear(ctx.get());
    compare("irregular logical + micro chunks", reference,
            evaluate(ctx.get(), tokens, 0, n_tokens, irregular, n_vocab));
    clear(ctx.get());

    evaluate(ctx.get(), tokens, 0, prefix, { 29, 3, 101, 11 }, n_vocab);
    const size_t bytes = llama_state_seq_get_size_ext(ctx.get(), 0, 0);
    const size_t partial = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    require(bytes > partial && partial > 0, "full state must include both shared KV and self-window KV");
    std::vector<uint8_t> state(bytes);
    require(llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, 0) == bytes,
            "complete sequence state export failed");
    std::printf("state full_bytes=%zu swa_only_bytes=%zu flags=0\n", bytes, partial);
    compare("prefix + suffix", reference,
            evaluate(ctx.get(), tokens, prefix, n_tokens, { suffix }, n_vocab));

    clear(ctx.get());
    evaluate(ctx.get(), dirty, 0, n_tokens, { 43, 2, 89, 17 }, n_vocab);
    clear(ctx.get());
    if (llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size(), 0, 0) != bytes) {
        clear(ctx.get());
        throw std::runtime_error("complete sequence state restore failed");
    }
    require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == prefix - 1,
            "restored sequence has the wrong position");
    compare("dirty context / restore + suffix", reference,
            evaluate(ctx.get(), tokens, prefix, n_tokens, { 1, 3, 7, 2 }, n_vocab));
}

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "usage: %s MODEL [TOKENS=577] [THREADS=4]\n"
                             "Opt-in real inference: tests 31 tokens and TOKENS; use TOKENS > window + 23 for a cross-window snapshot.\n",
                     argv[0]);
        return 2;
    }
    try {
        const int n_tokens = argc > 2 ? positive_int(argv[2]) : 577;
        const int threads = argc > 3 ? positive_int(argv[3]) : 4;
        require(n_tokens >= 4, "TOKENS must be at least 4 (nonempty prefix and suffix)");
        struct backend_guard {
            backend_guard() { llama_backend_init(); }
            ~backend_guard() { llama_backend_free(); }
        } backend;
        auto p = llama_model_default_params();
        p.n_gpu_layers = 0;
        model_ptr model(llama_model_load_from_file(argv[1], p), llama_model_free);
        require(bool(model), "model load failed");
        require(metadata(model.get(), "general.architecture") == "bitnet", "test requires a bitnet YOCO model");
        const auto iters = metadata(model.get(), "bitnet.yoco_u_iters");
        require(iters.empty() || positive_int(iters.c_str()) == 1, "YOCO-U is not supported by this test");
        const auto swa = metadata(model.get(), "bitnet.attention.sliding_window");
        require(!swa.empty(), "missing YOCO self-window metadata");
        const int window = positive_int(swa.c_str());
        const auto pool = token_pool(llama_model_get_vocab(model.get()));
        std::printf("CPU-only n_gpu_layers=0 offload_kqv=false op_offload=false KV=f16 FA=enabled atol=1e-4 rtol=1e-4\n");
        if (n_tokens > 31) {
            run_case(model.get(), pool, 31, threads, window);
        }
        run_case(model.get(), pool, n_tokens, threads, window);
        std::printf("PASS all requested YOCO state checks (cross-window snapshot coverage=%s)\n",
                    n_tokens - std::min(23, n_tokens / 3) > window ? "yes" : "no");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
