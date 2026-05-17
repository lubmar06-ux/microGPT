#include "microgpt/train.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace microgpt {

namespace {

// Invisible structure tokens used by the normalized dataset format.
// They are intentionally single bytes because this project uses a char-level
// tokenizer, not a BPE tokenizer with true multi-character special tokens.
//
// Human-readable dataset text:
//   <PROMPT>moon</PROMPT>
//   <RESPONSE>
//   text
//   </RESPONSE>
//
// Internal training text:
//   \x02 moon \x03 \n \x04 \n text \x05
//
// These bytes give the model boundaries without teaching it that literal
// strings such as "<RESPONSE>" are normal answer text.
constexpr unsigned char PROMPT_START  = 0x02;
constexpr unsigned char PROMPT_END    = 0x03;
constexpr unsigned char RESPONSE_START = 0x04;
constexpr unsigned char RESPONSE_END   = 0x05;

struct ExampleRange {
    int begin = 0;                  // first token in one prompt/response example
    int end = 0;                    // one-past-last token in the example
    int response_start = -1;        // position of RESPONSE_START
    int response_body_begin = -1;   // first token after RESPONSE_START
    int response_end = -1;          // position of RESPONSE_END
};

struct WindowSpec {
    int example_begin = 0;
    int example_end = 0;
    int source_start = 0;           // source token position for row 0; may be < example_begin, causing PAD
};

std::string one_control(unsigned char c) {
    return std::string(1, static_cast<char>(c));
}

void replace_all(std::string& text, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    std::size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool tokenizer_has_control_format(const CharTokenizer& tokenizer) {
    return tokenizer.contains_byte(PROMPT_START)
        && tokenizer.contains_byte(PROMPT_END)
        && tokenizer.contains_byte(RESPONSE_START)
        && tokenizer.contains_byte(RESPONSE_END);
}

int control_id(const CharTokenizer& tokenizer, unsigned char c) {
    return tokenizer.encode_byte(c);
}

std::vector<ExampleRange> parse_prompt_response_examples(
    const std::vector<int>& tokens,
    const CharTokenizer& tokenizer
) {
    std::vector<ExampleRange> examples;

    if (!tokenizer_has_control_format(tokenizer)) {
        if (tokens.size() > 1) examples.push_back({0, static_cast<int>(tokens.size()), -1, 1, static_cast<int>(tokens.size()) - 1});
        return examples;
    }

    const int prompt_start_id = control_id(tokenizer, PROMPT_START);
    const int response_start_id = control_id(tokenizer, RESPONSE_START);
    const int response_end_id = control_id(tokenizer, RESPONSE_END);

    int i = 0;
    while (i < static_cast<int>(tokens.size())) {
        while (i < static_cast<int>(tokens.size()) && tokens[static_cast<std::size_t>(i)] != prompt_start_id) ++i;
        if (i >= static_cast<int>(tokens.size())) break;

        ExampleRange ex;
        ex.begin = i;

        while (i < static_cast<int>(tokens.size()) && tokens[static_cast<std::size_t>(i)] != response_start_id) ++i;
        if (i >= static_cast<int>(tokens.size())) break;
        ex.response_start = i;
        ex.response_body_begin = i + 1;

        while (i < static_cast<int>(tokens.size()) && tokens[static_cast<std::size_t>(i)] != response_end_id) ++i;
        if (i >= static_cast<int>(tokens.size())) break;
        ex.response_end = i;
        ex.end = i + 1;

        if (ex.end - ex.begin >= 2 && ex.response_body_begin < ex.end) {
            examples.push_back(ex);
        }
        ++i;
    }

    return examples;
}

std::vector<float> build_target_weights(
    const std::vector<int>& tokens,
    const CharTokenizer& tokenizer,
    const TrainConfig& train_cfg,
    const std::vector<ExampleRange>& examples
) {
    std::vector<float> weights(tokens.size(), 0.0f);

    if (!tokenizer_has_control_format(tokenizer)) {
        // Raw text fallback: every next-token position after the first can be supervised.
        for (int i = 1; i < static_cast<int>(tokens.size()); ++i) weights[static_cast<std::size_t>(i)] = 1.0f;
        return weights;
    }

    const int response_end_id = control_id(tokenizer, RESPONSE_END);
    const int boost_tokens = std::max(0, train_cfg.response_start_boost_tokens);
    const float boost = std::max(1.0f, train_cfg.response_start_boost);

    for (const ExampleRange& ex : examples) {
        int response_offset = 0;
        for (int pos = ex.response_body_begin; pos < ex.end; ++pos) {
            const int tok = tokens[static_cast<std::size_t>(pos)];

            // Train the model to end the response, but do not overboost the stop token.
            if (tok == response_end_id) {
                weights[static_cast<std::size_t>(pos)] = 1.0f;
                continue;
            }

            // The first part of every answer is the most important section for
            // prompt-conditioned generation. Without this boost, the model can
            // become good at continuing teacher-forced text but bad at starting.
            weights[static_cast<std::size_t>(pos)] = (response_offset < boost_tokens) ? boost : 1.0f;
            ++response_offset;
        }
    }

    return weights;
}

std::vector<WindowSpec> build_training_windows(
    const std::vector<float>& target_weights,
    const std::vector<ExampleRange>& examples,
    int context_length
) {
    std::vector<WindowSpec> windows;

    // Build one potential training window per supervised target position.
    //
    // Critical detail:
    //   source_start = target_pos - context_length
    //
    // This means row context_length-1 predicts target_pos, matching inference,
    // where a short prompt is left-padded and the final row predicts the next
    // character. Earlier sequence trainer versions used only full corpus spans,
    // so training almost never saw the left-padded prompt-start state used by
    // generation. That mismatch caused terrible first characters and then
    // autoregressive snowballing.
    for (const ExampleRange& ex : examples) {
        for (int target_pos = ex.begin + 1; target_pos < ex.end; ++target_pos) {
            if (target_weights[static_cast<std::size_t>(target_pos)] <= 0.0f) continue;
            WindowSpec w;
            w.example_begin = ex.begin;
            w.example_end = ex.end;
            w.source_start = target_pos - context_length;
            windows.push_back(w);
        }
    }

    return windows;
}

std::vector<int> make_context_window_from_spec(
    const std::vector<int>& tokens,
    const WindowSpec& spec,
    int context_length,
    int pad_id
) {
    std::vector<int> ctx(static_cast<std::size_t>(context_length), pad_id);
    for (int r = 0; r < context_length; ++r) {
        const int src = spec.source_start + r;
        if (src >= spec.example_begin && src < spec.example_end) {
            ctx[static_cast<std::size_t>(r)] = tokens[static_cast<std::size_t>(src)];
        }
    }
    return ctx;
}

void build_window_targets(
    const std::vector<int>& tokens,
    const std::vector<float>& target_weights,
    const WindowSpec& spec,
    int context_length,
    std::vector<int>& targets,
    std::vector<float>& row_weights
) {
    targets.assign(static_cast<std::size_t>(context_length), 0);
    row_weights.assign(static_cast<std::size_t>(context_length), 0.0f);

    for (int r = 0; r < context_length; ++r) {
        const int src = spec.source_start + r;
        const int target_pos = src + 1;
        if (target_pos < spec.example_begin || target_pos >= spec.example_end) continue;
        const float w = target_weights[static_cast<std::size_t>(target_pos)];
        if (w <= 0.0f) continue;

        targets[static_cast<std::size_t>(r)] = tokens[static_cast<std::size_t>(target_pos)];
        row_weights[static_cast<std::size_t>(r)] = w;
    }
}

float sequence_cross_entropy_loss_and_grad(
    const Tensor2D& logits,
    const std::vector<int>& targets,
    const std::vector<float>& row_weights,
    Tensor2D& grad_logits,
    int& supervised_count,
    float& total_weight
) {
    if (logits.rows != static_cast<int>(targets.size()) || logits.rows != static_cast<int>(row_weights.size())) {
        throw std::runtime_error("sequence_cross_entropy_loss_and_grad row mismatch");
    }

    grad_logits.resize(logits.rows, logits.cols, 0.0f);
    supervised_count = 0;
    total_weight = 0.0f;
    float weighted_loss = 0.0f;

    for (int r = 0; r < logits.rows; ++r) {
        const float row_w = row_weights[static_cast<std::size_t>(r)];
        if (row_w <= 0.0f) continue;

        const int target = targets[static_cast<std::size_t>(r)];
        if (target < 0 || target >= logits.cols) {
            throw std::runtime_error("sequence_cross_entropy_loss_and_grad target out of range");
        }

        std::vector<float> row_logits(static_cast<std::size_t>(logits.cols));
        for (int v = 0; v < logits.cols; ++v) row_logits[static_cast<std::size_t>(v)] = logits(r, v);

        std::vector<float> probs = softmax_logits(row_logits);
        const float p = std::max(probs[static_cast<std::size_t>(target)], 1.0e-12f);
        weighted_loss += row_w * -std::log(p);
        total_weight += row_w;
        ++supervised_count;

        for (int v = 0; v < logits.cols; ++v) {
            grad_logits(r, v) = row_w * probs[static_cast<std::size_t>(v)];
        }
        grad_logits(r, target) -= row_w;
    }

    if (supervised_count == 0 || total_weight <= 0.0f) return 0.0f;

    const float inv_weight = 1.0f / total_weight;
    for (float& g : grad_logits.data) g *= inv_weight;
    return weighted_loss * inv_weight;
}

bool contains_control_token(const std::string& text, unsigned char c) {
    return text.find(static_cast<char>(c)) != std::string::npos;
}

void ban_token(std::vector<float>& logits, int token_id) {
    if (token_id >= 0 && token_id < static_cast<int>(logits.size())) {
        logits[static_cast<std::size_t>(token_id)] = -1.0e9f;
    }
}

int recent_repeat_run(const std::string& s) {
    if (s.empty()) return 0;
    const char c = s.back();
    int n = 0;
    for (auto it = s.rbegin(); it != s.rend() && *it == c; ++it) ++n;
    return n;
}

} // namespace

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string normalize_prompt_response_corpus(const std::string& corpus) {
    std::string out = corpus;

    replace_all(out, "<PROMPT>", one_control(PROMPT_START));
    replace_all(out, "</PROMPT>", one_control(PROMPT_END));
    replace_all(out, "<RESPONSE>", one_control(RESPONSE_START));
    replace_all(out, "</RESPONSE>", one_control(RESPONSE_END));

    return out;
}

std::vector<int> make_context_window(
    const std::vector<int>& tokens,
    int target_position,
    int context_length,
    int pad_id
) {
    std::vector<int> ctx(static_cast<std::size_t>(context_length), pad_id);
    const int start = target_position - context_length;
    for (int i = 0; i < context_length; ++i) {
        const int src = start + i;
        if (src >= 0 && src < target_position) ctx[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(src)];
    }
    return ctx;
}

void train_from_tokens(
    MicroGPT& model,
    const std::vector<int>& tokens,
    const CharTokenizer& tokenizer,
    const TrainConfig& train_cfg
) {
    if (tokens.size() < 2) throw std::runtime_error("Training corpus is too short");

    std::mt19937 rng(train_cfg.seed);

    const std::vector<ExampleRange> examples = parse_prompt_response_examples(tokens, tokenizer);
    if (examples.empty()) {
        throw std::runtime_error("No trainable examples found. Use <PROMPT>/<RESPONSE> pairs or provide raw text with at least two tokens.");
    }

    const std::vector<float> target_weights = build_target_weights(tokens, tokenizer, train_cfg, examples);
    const std::vector<WindowSpec> windows = build_training_windows(
        target_weights,
        examples,
        model.config.context_length
    );

    if (windows.empty()) {
        throw std::runtime_error("No supervised training windows found. Check dataset tags or reduce context_length.");
    }

    int supervised_positions = 0;
    double total_target_weight = 0.0;
    for (float w : target_weights) {
        if (w > 0.0f) {
            ++supervised_positions;
            total_target_weight += w;
        }
    }

    std::uniform_int_distribution<int> window_dist(0, static_cast<int>(windows.size()) - 1);

    std::vector<Parameter*> params = model.parameters();
    AdamWOptions opt;
    opt.learning_rate = train_cfg.learning_rate;
    opt.beta1 = train_cfg.beta1;
    opt.beta2 = train_cfg.beta2;
    opt.epsilon = train_cfg.epsilon;
    opt.weight_decay = train_cfg.weight_decay;

    std::cout << "Training MicroGPT Transformer\n"
              << "  trainer: bounded sequence-window multi-target\n"
              << "  tokens: " << tokens.size() << "\n"
              << "  examples: " << examples.size() << "\n"
              << "  vocab: " << tokenizer.vocab_size() << "\n"
              << "  context: " << model.config.context_length << "\n"
              << "  embedding: " << model.config.embedding_size << "\n"
              << "  heads: " << model.config.num_heads << "\n"
              << "  layers: " << model.config.num_layers << "\n"
              << "  ff: " << model.config.feedforward_size << "\n"
              << "  epochs: " << train_cfg.epochs << "\n"
              << "  windows/epoch: " << train_cfg.steps_per_epoch << "\n"
              << "  usable windows: " << windows.size() << "\n"
              << "  supervised targets: " << supervised_positions << "\n"
              << "  target weight sum: " << std::fixed << std::setprecision(1) << total_target_weight << "\n"
              << std::defaultfloat
              << "  target mode: " << (tokenizer_has_control_format(tokenizer) ? "response-only + response-start boost" : "raw next-token") << "\n"
              << "  response_start_boost: " << train_cfg.response_start_boost << "\n"
              << "  response_start_boost_tokens: " << train_cfg.response_start_boost_tokens << "\n"
              << "  lr: " << train_cfg.learning_rate << "\n"
              << "  weight_decay: " << train_cfg.weight_decay << "\n"
              << "  grad_clip: " << train_cfg.grad_clip_norm << "\n";

    int optimizer_step = 0;
    const int print_every = train_cfg.log_every_epochs > 0
        ? train_cfg.log_every_epochs
        : std::max(1, train_cfg.epochs / 20);

    for (int epoch = 1; epoch <= train_cfg.epochs; ++epoch) {
        const auto epoch_start = std::chrono::steady_clock::now();
        double total_loss = 0.0;
        long long total_supervised_rows = 0;
        double total_seen_weight = 0.0;

        for (int step = 0; step < train_cfg.steps_per_epoch; ++step) {
            const WindowSpec& spec = windows[static_cast<std::size_t>(window_dist(rng))];
            std::vector<int> ctx = make_context_window_from_spec(tokens, spec, model.config.context_length, tokenizer.pad_id());

            std::vector<int> targets;
            std::vector<float> row_weights;
            build_window_targets(tokens, target_weights, spec, model.config.context_length, targets, row_weights);

            model.zero_grad();
            ForwardSequenceResult out = model.forward_sequence(ctx);

            Tensor2D grad_logits;
            int supervised_count = 0;
            float window_weight = 0.0f;
            const float loss = sequence_cross_entropy_loss_and_grad(
                out.logits,
                targets,
                row_weights,
                grad_logits,
                supervised_count,
                window_weight
            );

            if (supervised_count <= 0 || window_weight <= 0.0f) continue;

            model.backward_from_sequence_logits(grad_logits);

            clip_global_grad_norm(params, train_cfg.grad_clip_norm);
            ++optimizer_step;
            for (Parameter* p : params) adamw_update(*p, opt, optimizer_step);

            total_loss += loss;
            total_supervised_rows += supervised_count;
            total_seen_weight += window_weight;
        }

        if (epoch == 1 || epoch == train_cfg.epochs || epoch % print_every == 0) {
            const auto epoch_end = std::chrono::steady_clock::now();
            const double epoch_seconds = std::chrono::duration<double>(epoch_end - epoch_start).count();
            const double avg = total_loss / static_cast<double>(std::max(1, train_cfg.steps_per_epoch));
            const double avg_targets = static_cast<double>(total_supervised_rows) / static_cast<double>(std::max(1, train_cfg.steps_per_epoch));
            const double avg_weight = total_seen_weight / static_cast<double>(std::max(1, train_cfg.steps_per_epoch));
            std::cout << "  epoch " << std::setw(4) << epoch
                      << " | avg loss " << std::fixed << std::setprecision(4) << avg
                      << " | avg targets/window " << std::setprecision(1) << avg_targets
                      << " | avg weight/window " << std::setprecision(1) << avg_weight
                      << " | " << std::setprecision(3) << epoch_seconds << " s\n";
        }
    }
}

int sample_next_token(
    const std::vector<float>& logits,
    float temperature,
    int top_k,
    int pad_id,
    std::mt19937& rng
) {
    if (logits.empty()) return 0;

    temperature = std::max(temperature, 0.05f);
    top_k = std::max(1, std::min(top_k, static_cast<int>(logits.size())));

    std::vector<float> adjusted = logits;
    if (pad_id >= 0 && pad_id < static_cast<int>(adjusted.size())) {
        adjusted[static_cast<std::size_t>(pad_id)] = -1.0e9f;
    }
    for (float& x : adjusted) x /= temperature;

    std::vector<int> order(adjusted.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return adjusted[static_cast<std::size_t>(a)] > adjusted[static_cast<std::size_t>(b)];
    });
    order.resize(static_cast<std::size_t>(top_k));

    std::vector<float> top_logits;
    top_logits.reserve(order.size());
    for (int id : order) top_logits.push_back(adjusted[static_cast<std::size_t>(id)]);
    std::vector<float> probs = softmax(top_logits);

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    for (std::size_t i = 0; i < probs.size(); ++i) {
        r -= probs[i];
        if (r <= 0.0f) return order[i];
    }
    return order.back();
}

static std::string clean_response(const std::string& raw) {
    std::string out = raw;

    // New control-token format.
    const std::size_t control_end = out.find(static_cast<char>(RESPONSE_END));
    if (control_end != std::string::npos) out = out.substr(0, control_end);

    const std::size_t control_prompt = out.find(static_cast<char>(PROMPT_START));
    if (control_prompt != std::string::npos) out = out.substr(0, control_prompt);

    const std::size_t control_response = out.find(static_cast<char>(RESPONSE_START));
    if (control_response != std::string::npos) out = out.substr(0, control_response);

    // Legacy visible-tag format, for old saved models.
    const std::size_t end = out.find("</RESPONSE>");
    if (end != std::string::npos) out = out.substr(0, end);

    const std::size_t prompt_loop = out.find("<PROMPT>");
    if (prompt_loop != std::string::npos) out = out.substr(0, prompt_loop);

    const std::size_t response_loop = out.find("<RESPONSE>");
    if (response_loop != std::string::npos) out = out.substr(0, response_loop);

    for (const char* marker : {"PROMPT>", "RESPONSE>", "/PROMPT>", "/RESPONSE>"}) {
        const std::size_t pos = out.find(marker);
        if (pos != std::string::npos) out = out.substr(0, pos);
    }

    // Remove any remaining invisible structure bytes from display.
    out.erase(std::remove_if(out.begin(), out.end(), [](unsigned char c) {
        return c == PROMPT_START || c == PROMPT_END || c == RESPONSE_START || c == RESPONSE_END;
    }), out.end());

    while (!out.empty() && (out.front() == '\n' || out.front() == '\r' || out.front() == ' ' || out.front() == '\t')) {
        out.erase(out.begin());
    }
    return out;
}

std::string generate_response(
    MicroGPT& model,
    const CharTokenizer& tokenizer,
    const std::string& prompt,
    const GenerateConfig& gen_cfg
) {
    std::mt19937 rng(gen_cfg.seed);

    // New models use invisible control bytes as structure markers. Old saved
    // models do not have those bytes in their tokenizer, so generation falls
    // back to the legacy visible tags for compatibility.
    const bool control_format = tokenizer_has_control_format(tokenizer);
    std::string seed;
    if (control_format) {
        seed = one_control(PROMPT_START)
            + prompt
            + one_control(PROMPT_END)
            + "\n"
            + one_control(RESPONSE_START)
            + "\n";
    } else {
        seed = "<PROMPT>" + prompt + "</PROMPT>\n<RESPONSE>\n";
    }

    std::vector<int> ids = tokenizer.encode(seed);
    std::string generated;

    for (int step = 0; step < gen_cfg.max_new_tokens; ++step) {
        const int target_pos = static_cast<int>(ids.size());
        std::vector<int> ctx = make_context_window(ids, target_pos, model.config.context_length, tokenizer.pad_id());
        ForwardResult out = model.forward(ctx);

        // Generation-time safety: structure tokens are useful inside training
        // context, but except for RESPONSE_END they should not appear as answer
        // text. Unknown-token banning also prevents out-of-vocabulary prompts
        // from turning into visible '?' storms.
        std::vector<float> logits = out.logits;
        ban_token(logits, tokenizer.pad_id());
        if (gen_cfg.ban_unknown_token) ban_token(logits, tokenizer.unknown_id());
        if (control_format) {
            ban_token(logits, control_id(tokenizer, PROMPT_START));
            ban_token(logits, control_id(tokenizer, PROMPT_END));
            ban_token(logits, control_id(tokenizer, RESPONSE_START));
            if (step < gen_cfg.min_new_tokens) ban_token(logits, control_id(tokenizer, RESPONSE_END));
        }

        if (gen_cfg.max_repeat_run > 0 && recent_repeat_run(generated) >= gen_cfg.max_repeat_run) {
            const unsigned char repeated = static_cast<unsigned char>(generated.back());
            ban_token(logits, tokenizer.encode_byte(repeated));
        }

        const int next = sample_next_token(logits, gen_cfg.temperature, gen_cfg.top_k, tokenizer.pad_id(), rng);
        ids.push_back(next);

        std::vector<int> one{next};
        generated += tokenizer.decode(one);

        if (step + 1 >= gen_cfg.min_new_tokens && contains_control_token(generated, RESPONSE_END)) break;
        if (step + 1 >= gen_cfg.min_new_tokens && generated.find("</RESPONSE>") != std::string::npos) break;

        // Stop early when a model begins to output dataset structure instead of
        // answer text. For old malformed models this can trigger on fragments.
        if (generated.find("<PROMPT>") != std::string::npos) break;
        if (generated.find("<RESPONSE>") != std::string::npos) break;
        if (generated.find("PROMPT>") != std::string::npos) break;
        if (generated.find("RESPONSE>") != std::string::npos) break;
    }

    return clean_response(generated);
}

} // namespace microgpt
